from __future__ import annotations

import argparse
import concurrent.futures
import importlib
import json
import logging
import re
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from pickle import UnpicklingError
from time import perf_counter

import torch

from gllm import ParseError, RelationalGraphPredictor, parse_stack_trace
from gllm.bpe import ByteBPE
from gllm.logic_graph import logic_choice_options
from gllm.profiling import write_profile
from gllm.tool_call import ToolReply, parse_tool_call
from gllm.text_answer_graph import parse_fork_request
from gllm.workspace_tools import run_workspace_tool
from train import (
    ANSWER_END,
    ANSWER_HISTORY_WIDTH,
    ANSWER_MEMORY_RELATION,
    ANSWER_MEMORY_SLOTS,
    ANSWER_TOKEN_PREFIX,
    answer_memory_candidate,
    CODE_SUFFIXES,
    MASK_LABEL,
    ROTARY_RELATIONS,
    TEXT_COMPLETION_WINDOW,
    TRAINING_FORMAT,
    ContextEntry,
    _decode_qa,
    _move_graph,
    _parse_qa_record,
    _qa_jsonl_record,
    _tensorize_graphs,
    _text_answer_graph,
    _validate_answer,
)

# Default generation budget for one answer; a checkpoint may override it
# through its max_generated_tokens configuration.
MAX_GENERATED_TOKENS = 8192
MAX_TOOL_ROUNDS = 6
MAX_FORKS = 4
MAX_FORK_DEPTH = 4
MAX_FORK_QUESTIONS = 32
_FORK_BLOCK = re.compile(r"<fork>(.*?)</fork>", re.DOTALL)
_FORK_TAG = re.compile(r"</?fork>|<join>")

# Tools whose successful reply already is the answer to the question. The CLI
# returns that reply instead of asking the model to restate it, because a second
# model pass can only retype the value and tends to corrupt digits.
TERMINAL_TOOLS = frozenset({"calculate"})

# Commands the user approved, stored as a JSON array of program names. Commands
# the user refused are stored in the denylist as argument vectors and are never
# run. The denylist is checked before the whitelist, so these stay denied even
# if the program itself was approved earlier.
TOOL_WHITELIST_PATH = Path(__file__).resolve().parent / "whitelist.json"
TOOL_DENYLIST_PATH = Path(__file__).resolve().parent / "denylist.json"
DENIED_COMMANDS: tuple[tuple[str, ...], ...] = (("git", "restore"), ("rm", "-rf"))

_TOOL_BLOCK = re.compile(r"<tool>.*?</tool>", re.DOTALL)
_TRACE = logging.getLogger("gllm.cli.trace")


@dataclass
class _Beam:
    generated: list[int]
    history: list[int]
    memory: list[tuple[int, float]]
    chunk_memory: list[tuple[int, float]]
    utf8_tail: bytes
    log_probability: float
    finished: bool = False


def _trace(event: str, **data: object) -> None:
    if _TRACE.isEnabledFor(logging.INFO):
        _TRACE.info("%s", json.dumps({"event": event, **data}))


def _load_whitelist(path: Path) -> set[str]:
    try:
        with path.open(encoding="utf-8") as stream:
            names = json.load(stream)
    except FileNotFoundError:
        return set()
    except (OSError, ValueError) as exc:
        print(f"Ignoring invalid tool whitelist {path}: {exc}", file=sys.stderr)
        return set()
    if not isinstance(names, list) or any(not isinstance(name, str) for name in names):
        print(f"Ignoring tool whitelist {path}: expected an array of program names", file=sys.stderr)
        return set()
    return {name for name in names if name}


def _save_whitelist(path: Path, names: set[str]) -> None:
    try:
        path.write_text(json.dumps(sorted(names), indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        print(f"Could not save tool whitelist {path}: {exc}", file=sys.stderr)


def _load_denylist(path: Path) -> set[tuple[str, ...]]:
    """Read denied argument vectors, each one starting with the program name."""
    try:
        with path.open(encoding="utf-8") as stream:
            vectors = json.load(stream)
    except FileNotFoundError:
        return set()
    except (OSError, ValueError) as exc:
        print(f"Ignoring invalid tool denylist {path}: {exc}", file=sys.stderr)
        return set()
    if not isinstance(vectors, list) or any(
        not isinstance(vector, list)
        or not vector
        or any(not isinstance(argument, str) or not argument for argument in vector)
        for vector in vectors
    ):
        print(
            f"Ignoring tool denylist {path}: expected an array of argument arrays",
            file=sys.stderr,
        )
        return set()
    return {tuple(vector) for vector in vectors}


def _save_denylist(path: Path, vectors: set[tuple[str, ...]]) -> None:
    try:
        contents = [list(vector) for vector in sorted(vectors)]
        path.write_text(json.dumps(contents, indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        print(f"Could not save tool denylist {path}: {exc}", file=sys.stderr)


def _requested_argv(name: str, arguments: dict) -> tuple[str, ...]:
    args = arguments.get("args")
    if isinstance(args, list) and all(isinstance(argument, str) for argument in args):
        return (name, *args)
    return (name,)


def _is_denied(argv: tuple[str, ...], denylist: set[tuple[str, ...]]) -> bool:
    return any(argv[: len(vector)] == vector for vector in denylist)


def _request_permission(name: str, arguments: dict) -> bool | None:
    """Ask whether the model may run a program that is not whitelisted.

    Returns None when there is no terminal to ask on, which is different from a
    refusal: only an actual refusal is remembered in the denylist.
    """
    if not sys.stdin.isatty():
        return None
    request = (
        " ".join([name, *(str(argument) for argument in arguments["args"])])
        if isinstance(arguments.get("args"), list)
        else f"{name} {json.dumps(arguments, sort_keys=True)}"
    )
    try:
        answer = input(f"Model requests: {request}\nAllow this command? [y/N] ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    return answer in {"y", "yes"}


class ToolPolicy:
    """Decide which model-requested tools the CLI may actually run."""

    def __init__(
        self, *, execute: bool = True,
        whitelist_path: Path | None = None,
        denylist_path: Path | None = None,
        denied: tuple[tuple[str, ...], ...] = DENIED_COMMANDS,
        calculator_only: bool = False,
        prompt=_request_permission,
    ) -> None:
        self.execute = execute
        self.whitelist_path = whitelist_path or TOOL_WHITELIST_PATH
        self.denylist_path = denylist_path or TOOL_DENYLIST_PATH
        self.whitelist = _load_whitelist(self.whitelist_path)
        self.denylist = _load_denylist(self.denylist_path)
        self.denied = set(denied)
        self.calculator_only = calculator_only
        self._prompt = prompt
        self._lock = threading.Lock()

    def authorize(self, name: str, arguments: dict) -> bool:
        with self._lock:
            if not self.execute:
                return False
            if name in {"calculate", "wikipedia", "local_database"}:
                return True
            if self.calculator_only:
                return False
            argv = _requested_argv(name, arguments)
            if _is_denied(argv, self.denylist | self.denied):
                return False
            if name in self.whitelist:
                return True
            approved = self._prompt(name, arguments)
            if approved is None:
                return False
            if not approved:
                self.denylist.add(argv)
                _save_denylist(self.denylist_path, self.denylist)
                return False
            self.whitelist.add(name)
            _save_whitelist(self.whitelist_path, self.whitelist)
            return True


def _workspace_request(name: str, arguments: dict, workspace: Path) -> ToolReply:
    _trace("tool.sent", name=name, arguments=arguments)
    try:
        result = run_workspace_tool(name, arguments, workspace)
    except ValueError as exc:
        _trace("tool.received", name=name, error=str(exc))
        raise
    _trace("tool.received", name=name, reply=result.envelope())
    return result


def _terminal_answer(name: str, reply: ToolReply) -> str | None:
    """Return the tool reply text that is the final answer, or None."""
    if name not in TERMINAL_TOOLS or reply.return_code != 0:
        return None
    return reply.stdout.strip()


def _generated_tool_block(answer: str) -> str | None:
    if "<tool>" not in answer and "</tool>" not in answer:
        return None
    blocks = _TOOL_BLOCK.findall(answer)
    if len(blocks) != 1 or answer.count("<tool>") != 1 or answer.count("</tool>") != 1:
        raise ValueError("expected one complete tool call in the model answer")
    return blocks[0]




def _fork_questions(answer: str) -> list[tuple[list[ContextEntry], str, str]]:
    if not _FORK_TAG.search(answer):
        return []
    plan, join, trailing = answer.strip().partition("<join>")
    parent_tool = None
    if not join:
        parent_tool = _generated_tool_block(plan)
        if parent_tool and plan.endswith(parent_tool):
            plan = plan.removesuffix(parent_tool)
        else:
            parent_tool = None
    blocks = list(_FORK_BLOCK.finditer(plan))
    questions = [block[1].strip() for block in blocks]
    if (
        (not join and not parent_tool) or trailing.strip()
        or not 1 <= len(questions) <= MAX_FORKS
        or (parent_tool is not None and len(questions) != 1)
        or _FORK_BLOCK.sub("", plan).strip(" .\t\r\n")
        or any(not question or _FORK_TAG.search(question) for question in questions)
        or "<tool>" in plan or "</tool>" in plan
    ):
        raise ValueError(f"expected 1 to {MAX_FORKS} fork blocks followed by <join>, or one fork followed by a tool call")
    requests = []
    for payload in questions:
        record = parse_fork_request(payload)
        requests.append((record["context"], record["question"], record["output_type"]))
    return requests


def _select_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device not in {"cpu", "cuda"}:
        raise ValueError(f"unsupported device: {device}")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but is not available")
    return torch.device(device)


def _format_device(device: torch.device) -> str:
    if device.type == "cuda":
        return f"{device} ({torch.cuda.get_device_name(device)})"
    return str(device)


def device_label(device: str = "auto") -> str:
    return _format_device(_select_device(device))


def _update_answer_memory(
    memory: list[tuple[int, float]], token: int, score: float, slots: int,
    tokenizer: ByteBPE,
) -> list[tuple[int, float]]:
    if slots <= 0 or not answer_memory_candidate(token, tokenizer):
        return memory
    memory = [entry for entry in memory if entry[0] != token]
    memory.append((token, score))
    if len(memory) > slots:
        ranked = sorted(
            range(len(memory)), key=lambda index: (memory[index][1], index), reverse=True,
        )[:slots]
        memory = [memory[index] for index in sorted(ranked)]
    return memory


class NextWordPredictor:
    answer_history_width = ANSWER_HISTORY_WIDTH
    answer_memory_slots = ANSWER_MEMORY_SLOTS
    pause_tokens = 0
    max_generated_tokens = MAX_GENERATED_TOKENS
    # Uninitialized test/dry-run instances stay on the single-answer path;
    # loaded checkpoints replace these with their explicit configuration.
    num_alternatives = 1
    beam_width = 1

    def __init__(
        self, checkpoint_path: Path, *, device: str = "auto",
        progress: Callable[[str], None] | None = None,
    ) -> None:
        progress = progress or (lambda _message: None)
        self._progress = progress
        self.device = _select_device(device)
        self.checkpoint_path = str(checkpoint_path)
        progress("2/6 loading checkpoint")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint.get("training_format") != TRAINING_FORMAT:
            raise ValueError("checkpoint uses an older graph format; retrain with the current trainer")
        self.tokenizer = ByteBPE(checkpoint["bpe_merges"])
        self.vocabulary = checkpoint["vocabulary"]
        self.relations = checkpoint["relations"]
        config = checkpoint["config"]
        self.answer_history_width = config["answer_history_width"]
        self.answer_memory_slots = config["answer_memory_slots"]
        self.pause_tokens = config["pause_tokens"]
        self.max_generated_tokens = config["max_generated_tokens"]
        self.num_alternatives = config["num_alternatives"]
        self.beam_width = config["beam_width"]
        progress(f"3/6 initializing model on {_format_device(self.device)}")
        self.model = RelationalGraphPredictor(
            vocab_size=len(self.vocabulary),
            hidden_dim=config["hidden_dim"],
            num_relations=len(self.relations),
            num_layers=config["layers"],
            dropout=config["dropout"],
            qa_enabled=bool(config["candidate_loss_weight"]),
            rotary_relation_ids=[
                self.relations[name]
                for name in (*ROTARY_RELATIONS, *(
                    (ANSWER_MEMORY_RELATION,) if self.answer_memory_slots else ()
                ))
                if name in self.relations
            ],
            relation_bases=config["relation_bases"],
            ffn_multiplier=config["ffn_multiplier"],
            layer_loop=(
                tuple(config["layer_loop"]) if config.get("layer_loop") is not None else None
            ),
            layer_gates=bool(config.get("layer_gates")),
        )
        progress("4/6 preparing inference state")
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()
        print(f"Using device: {_format_device(self.device)}", file=sys.stderr, flush=True)

    @torch.inference_mode()
    def answer(
        self, question: str, source: str | None = None, *,
        source_type: str = "text", history: list[ContextEntry] | None = None,
        policy: ToolPolicy | None = None, output_type: str = "prose",
        max_generated_tokens: int | None = None,
    ) -> str:
        question = question.strip()
        generation_limit = (
            self.max_generated_tokens
            if max_generated_tokens is None else max_generated_tokens
        )
        if type(generation_limit) is not int or generation_limit <= 0:
            raise ValueError("max_generated_tokens must be a positive integer")
        policy = policy or ToolPolicy()
        context = [{"type": source_type, "text": source}] if source is not None else []
        context.extend(history or [])
        pasted_trace = None
        stripped_question = question.lstrip()
        if stripped_question.startswith(("Traceback (most recent call last):", 'File "')):
            try:
                pasted_trace = parse_stack_trace(question)
            except ParseError:
                pasted_trace = None
        if pasted_trace is not None:
            context.append({"type": "stack_trace", "text": question})
            _trace(
                "stack_trace.parsed",
                exception_type=pasted_trace.exception_type,
                exception_message=pasted_trace.exception_message,
                frames=[
                    {"file": frame.filename, "line": frame.line, "function": frame.function}
                    for frame in pasted_trace.frames
                ],
            )
            question = "Fix the bug shown by this Python stack trace."
            output_type = "code"
        turn_context = list(context)
        remaining_forks = MAX_FORK_QUESTIONS
        fork_lock = threading.Lock()

        def request(block: str) -> tuple[str, ToolReply | None]:
            call = parse_tool_call(block)
            if not policy.authorize(call.name, call.arguments):
                _trace("tool.requested", name=call.name, arguments=call.arguments)
                return call.name, None
            return call.name, _workspace_request(call.name, call.arguments, Path(__file__).resolve().parent)

        def complete(qa_context: list[ContextEntry], prompt: str, depth: int, requested_type: str) -> str:
            nonlocal remaining_forks
            result = self._generate_completion(
                list(qa_context), prompt, "", generation_limit,
                output_type=requested_type,
            )
            tool_rounds = 0
            if pending := _fork_questions(result):
                with fork_lock:
                    if depth >= MAX_FORK_DEPTH or len(pending) > remaining_forks:
                        raise ValueError("fork plan exceeds the turn's depth or question limit")
                    remaining_forks -= len(pending)
                parent_reply = None
                if block := _generated_tool_block(result):
                    name, parent_reply = request(block)
                    if parent_reply is None:
                        if depth:
                            raise ValueError(f"fork worker tool request was denied: {name}")
                        return block
                    tool_rounds += 1
                def run_child(item: tuple[list[ContextEntry], str, str]) -> ContextEntry:
                    extra_context, subquestion, worker_type = item
                    subanswer = complete([*qa_context, *extra_context], subquestion, depth + 1, worker_type)
                    return {"type": "exchange", "question": subquestion, "answer": subanswer}

                with concurrent.futures.ThreadPoolExecutor(max_workers=len(pending)) as executor:
                    children = list(executor.map(run_child, pending))
                _trace("fork.joined", depth=depth + 1, workers=len(children), question=prompt)
                qa_context = [*qa_context, *children]
                if parent_reply is not None:
                    qa_context.append({"type": "tool_reply", "text": parent_reply.envelope()})
                result = self._generate_completion(
                    list(qa_context), prompt, "", generation_limit,
                    output_type=requested_type,
                )
                if _fork_questions(result):
                    raise ValueError("model requested a second fork plan after joining")
            else:
                qa_context = list(qa_context)

            while True:
                if _fork_questions(result):
                    raise ValueError("fork plans must appear in the initial response")
                block = _generated_tool_block(result)
                if block is None:
                    if depth and not result.strip():
                        raise ValueError("fork worker returned an empty answer")
                    return result
                if tool_rounds >= MAX_TOOL_ROUNDS:
                    raise ValueError(f"model kept requesting tools after {MAX_TOOL_ROUNDS} rounds")
                tool_rounds += 1
                name, reply = request(block)
                if reply is None:
                    if depth:
                        raise ValueError(f"fork worker tool request was denied: {name}")
                    return block
                # Replace the generated request with its result before continuing.
                # Raw tool calls are output actions, not conversation history.
                qa_context.append({"type": "tool_reply", "text": reply.envelope()})
                # A calculator reply is already the exact result. Retyping it through a
                # second model pass only risks changing the digits, so it ends the turn.
                if (terminal := _terminal_answer(name, reply)) is not None:
                    _trace("tool.terminal", name=name, answer=terminal)
                    return terminal
                result = self._generate_completion(
                    list(qa_context), prompt, "", generation_limit,
                    output_type=requested_type,
                )

        return complete(turn_context, question, 0, output_type)

    @torch.inference_mode()
    def alternatives(
        self, question: str, source: str | None = None, *,
        source_type: str = "text", history: list[ContextEntry] | None = None,
        policy: ToolPolicy | None = None, output_type: str = "prose",
        max_generated_tokens: int | None = None,
        num_alternatives: int | None = None, beam_width: int | None = None,
    ) -> list[str]:
        """Return the most likely distinct direct completions."""
        count = self.num_alternatives if num_alternatives is None else num_alternatives
        width = self.beam_width if beam_width is None else beam_width
        if type(count) is not int or count <= 0:
            raise ValueError("num_alternatives must be a positive integer")
        if type(width) is not int or width <= 0:
            raise ValueError("beam_width must be a positive integer")
        if width < count:
            raise ValueError("beam_width must be at least num_alternatives")
        if count == 1:
            return [self.answer(
                question, source, source_type=source_type, history=history,
                policy=policy, output_type=output_type,
                max_generated_tokens=max_generated_tokens,
            )]
        stripped = question.strip().lstrip()
        if stripped.startswith(("Traceback (most recent call last):", 'File "')):
            return [self.answer(
                question, source, source_type=source_type, history=history,
                policy=policy, output_type=output_type,
                max_generated_tokens=max_generated_tokens,
            )]
        limit = self.max_generated_tokens if max_generated_tokens is None else max_generated_tokens
        if type(limit) is not int or limit <= 0:
            raise ValueError("max_generated_tokens must be a positive integer")
        context = [{"type": source_type, "text": source}] if source is not None else []
        context.extend(history or [])
        completions = self._generate_completions(
            context, question.strip(), "", limit, output_type=output_type,
            num_alternatives=count, beam_width=width,
        )
        primary = completions[0]
        if _generated_tool_block(primary) is not None or _fork_questions(primary):
            return [self.answer(
                question, source, source_type=source_type, history=history,
                policy=policy, output_type=output_type,
                max_generated_tokens=max_generated_tokens,
            )]
        return completions

    @torch.inference_mode()
    def _generate_completion(
        self, context: list[ContextEntry], question: str, prefix: str, limit: int,
        *, output_type: str = "prose",
    ) -> str:
        token_prefix = ANSWER_TOKEN_PREFIX
        labels = [
            label for label in self.vocabulary
            if label == ANSWER_END or label.startswith(token_prefix)
        ]
        if len(labels) < 2:
            raise ValueError("checkpoint has no answer tokens")
        label_ids = torch.tensor(
            [self.vocabulary[label] for label in labels], device=self.device,
        )
        token_ids = [
            None if label == ANSWER_END
            else self.tokenizer.token_id(label.removeprefix(token_prefix))
            for label in labels
        ]
        history = self.tokenizer.encode(prefix)[-TEXT_COMPLETION_WINDOW:]
        memory: list[tuple[int, float]] = []
        chunk_memory: list[tuple[int, float]] = []
        generated: list[int] = []
        utf8_tail = b""
        parsing_seconds = 0.0
        gpu_seconds = 0.0
        started = perf_counter()
        steps = 0
        status = "ok"

        def synchronize() -> None:
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)

        try:
            for step in range(1, limit + 1):
                steps = step
                tokens = history[-TEXT_COMPLETION_WINDOW:]
                record = _qa_jsonl_record(context, question, "", output_type=output_type)
                if _TRACE.isEnabledFor(logging.INFO):
                    visible = self.tokenizer.decode(tokens, errors="replace")
                    _trace(
                        "model.sent", step=step,
                        record=json.loads(_qa_jsonl_record(
                            context, question, visible, output_type=output_type,
                        )),
                        answer_tokens=tokens,
                    )
                parse_started = perf_counter()
                try:
                    graph = _text_answer_graph(
                        "<completion>", record, complete_answer=False, tokenizer=self.tokenizer,
                        answer_tokens=tokens,
                        answer_memory_tokens=(
                            [token for token, _score in chunk_memory] if chunk_memory else None
                        ),
                        answer_history_width=self.answer_history_width,
                        pause_tokens=self.pause_tokens,
                    )
                finally:
                    parsing_seconds += perf_counter() - parse_started
                (inputs,) = _tensorize_graphs([graph], self.vocabulary, self.relations)
                inputs.node_ids[list(graph.target_nodes)] = self.vocabulary[MASK_LABEL]
                node_ids, edge_index, edge_weights = _move_graph(inputs, self.device)
                synchronize()
                inference_started = perf_counter()
                try:
                    features = self.model.encode(node_ids, edge_index, edge_weights)
                    decoded = _decode_qa(
                        self.model, features,
                        torch.tensor(graph.target_nodes[-1:], device=self.device),
                        [inputs], last_only=True,
                    )
                finally:
                    synchronize()
                    if self.device.type == "cuda":
                        gpu_seconds += perf_counter() - inference_started
                if step == 1 and decoded.scores is not None:
                    _trace(
                        "logic.candidates",
                        options=logic_choice_options(question),
                        scores=decoded.scores[0].tolist(),
                    )
                scores = decoded.logits[0, label_ids]
                tails = [
                    (b"" if not utf8_tail else None) if token is None
                    else self.tokenizer.utf8_tail(utf8_tail, token)
                    for token in token_ids
                ]
                allowed = [tail is not None and (step < limit or not tail) for tail in tails]
                if not any(allowed):
                    raise ValueError("model has no valid UTF-8 continuation")
                scores = scores.masked_fill(~torch.tensor(allowed, device=scores.device), -torch.inf)
                choice = scores.argmax().item()
                predicted = labels[choice]
                _trace("model.received", step=step, prediction=predicted)
                if predicted == ANSWER_END:
                    break
                token = token_ids[choice]
                utf8_tail = tails[choice]
                assert token is not None and utf8_tail is not None
                generated.append(token)
                history.append(token)
                if decoded.memory_scores is not None and decoded.memory_scores.numel():
                    score = float(decoded.memory_scores.reshape(-1)[0].item())
                    memory = _update_answer_memory(
                        memory, token, score, self.answer_memory_slots, self.tokenizer,
                    )
                # Training only exposes cached tokens after a complete window.
                if len(generated) % TEXT_COMPLETION_WINDOW == 0:
                    chunk_memory = list(memory)
            completion = self.tokenizer.decode(generated)
            _trace(
                "model.completed", completion=completion,
                generated_tokens=len(generated),
            )
            answer = prefix + completion
            if not prefix and (block := _generated_tool_block(answer)) is not None:
                answer = block
            parse_started = perf_counter()
            try:
                _validate_answer(question, answer)
            finally:
                parsing_seconds += perf_counter() - parse_started
            return completion
        except Exception:
            status = "error"
            raise
        finally:
            total_seconds = perf_counter() - started
            cpu_seconds = max(0.0, total_seconds - parsing_seconds - gpu_seconds)
            getattr(self, "_progress", lambda _message: None)(
                f"5/6 generation finished: {len(generated)} tokens in "
                f"{total_seconds:.2f}s ({len(generated) / total_seconds:.2f} tokens/sec)"
            )
            write_profile(
                "cli.generate",
                status=status,
                device=str(self.device),
                checkpoint=getattr(self, "checkpoint_path", ""),
                steps=steps,
                generated_tokens=len(generated),
                parsing_seconds=parsing_seconds,
                gpu_seconds=gpu_seconds,
                cpu_seconds=cpu_seconds,
                total_seconds=total_seconds,
            )

    @torch.inference_mode()
    def _generate_completions(
        self, context: list[ContextEntry], question: str, prefix: str, limit: int,
        *, output_type: str, num_alternatives: int, beam_width: int,
    ) -> list[str]:
        token_prefix = ANSWER_TOKEN_PREFIX
        labels = [
            label for label in self.vocabulary
            if label == ANSWER_END or label.startswith(token_prefix)
        ]
        if len(labels) < 2:
            raise ValueError("checkpoint has no answer tokens")
        label_ids = torch.tensor(
            [self.vocabulary[label] for label in labels], device=self.device,
        )
        token_ids = [
            None if label == ANSWER_END
            else self.tokenizer.token_id(label.removeprefix(token_prefix))
            for label in labels
        ]
        initial_history = self.tokenizer.encode(prefix)[-TEXT_COMPLETION_WINDOW:]
        beams = [_Beam([], initial_history, [], [], b"", 0.0)]

        def rank(beam: _Beam) -> float:
            length = max(1, len(beam.generated))
            return beam.log_probability / (length ** 0.7)

        for step in range(1, limit + 1):
            candidates: list[_Beam] = [beam for beam in beams if beam.finished]
            for beam in (item for item in beams if not item.finished):
                tokens = beam.history[-TEXT_COMPLETION_WINDOW:]
                record = _qa_jsonl_record(
                    context, question, "", output_type=output_type,
                )
                graph = _text_answer_graph(
                    "<completion>", record, complete_answer=False,
                    tokenizer=self.tokenizer, answer_tokens=tokens,
                    answer_memory_tokens=(
                        [token for token, _score in beam.chunk_memory]
                        if beam.chunk_memory else None
                    ),
                    answer_history_width=self.answer_history_width,
                    pause_tokens=self.pause_tokens,
                )
                (inputs,) = _tensorize_graphs(
                    [graph], self.vocabulary, self.relations,
                )
                inputs.node_ids[list(graph.target_nodes)] = self.vocabulary[MASK_LABEL]
                node_ids, edge_index, edge_weights = _move_graph(inputs, self.device)
                features = self.model.encode(node_ids, edge_index, edge_weights)
                decoded = _decode_qa(
                    self.model, features,
                    torch.tensor(graph.target_nodes[-1:], device=self.device),
                    [inputs], last_only=True,
                )
                scores = decoded.logits[0, label_ids]
                tails = [
                    (b"" if not beam.utf8_tail else None) if token is None
                    else self.tokenizer.utf8_tail(beam.utf8_tail, token)
                    for token in token_ids
                ]
                allowed = [
                    tail is not None and (step < limit or not tail)
                    for tail in tails
                ]
                if not any(allowed):
                    continue
                scores = scores.masked_fill(
                    ~torch.tensor(allowed, device=scores.device), -torch.inf,
                )
                log_probabilities = torch.log_softmax(scores.float(), dim=0)
                branch_count = min(beam_width, int(torch.isfinite(log_probabilities).sum()))
                values, choices = torch.topk(log_probabilities, branch_count)
                memory_score = (
                    float(decoded.memory_scores.reshape(-1)[0].item())
                    if decoded.memory_scores is not None and decoded.memory_scores.numel()
                    else None
                )
                for value, choice_tensor in zip(values.tolist(), choices.tolist()):
                    choice = int(choice_tensor)
                    token = token_ids[choice]
                    if token is None:
                        candidates.append(_Beam(
                            list(beam.generated), list(beam.history),
                            list(beam.memory), list(beam.chunk_memory),
                            beam.utf8_tail, beam.log_probability + value, True,
                        ))
                        continue
                    tail = tails[choice]
                    assert tail is not None
                    generated = [*beam.generated, token]
                    history = [*beam.history, token]
                    memory = list(beam.memory)
                    if memory_score is not None:
                        memory = _update_answer_memory(
                            memory, token, memory_score,
                            self.answer_memory_slots, self.tokenizer,
                        )
                    chunk_memory = (
                        list(memory)
                        if len(generated) % TEXT_COMPLETION_WINDOW == 0
                        else list(beam.chunk_memory)
                    )
                    candidates.append(_Beam(
                        generated, history, memory, chunk_memory, tail,
                        beam.log_probability + value,
                    ))
            if not candidates:
                raise ValueError("model has no valid UTF-8 continuation")
            beams = sorted(candidates, key=rank, reverse=True)[:beam_width]
            if all(beam.finished for beam in beams):
                break

        completed: list[tuple[float, str]] = []
        seen: set[str] = set()
        for beam in sorted(beams, key=rank, reverse=True):
            if not beam.finished or beam.utf8_tail:
                continue
            completion = self.tokenizer.decode(beam.generated)
            answer = prefix + completion
            if not prefix and (block := _generated_tool_block(answer)) is not None:
                answer = block
            try:
                _validate_answer(question, answer)
            except (ParseError, ValueError):
                continue
            if completion not in seen:
                seen.add(completion)
                completed.append((rank(beam), completion))
            if len(completed) == num_alternatives:
                break
        if not completed:
            raise ValueError("beam search produced no valid completed answer")
        results = [completion for _score, completion in completed]
        _trace("model.alternatives", completions=results, beam_width=beam_width)
        return results

def _positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main() -> None:
    arguments = argparse.ArgumentParser(description="Predict the next word or answer a grounded code question.")
    arguments.add_argument("checkpoint", type=Path)
    context_options = arguments.add_mutually_exclusive_group()
    context_options.add_argument("--context", type=Path, help="C++ source or implication premises for question answering.")
    context_options.add_argument("--typed-context", type=Path, help="JSON array of QA context entries for --question.")
    arguments.add_argument("--no-execute", action="store_true",
                           help="Report model tool requests without running any program.")
    arguments.add_argument(
        "--calculator-only", action="store_true",
        help="Execute the built-in calculator but deny every other tool.",
    )
    arguments.add_argument(
        "--output-type", choices=("prose", "code", "logic"), default="prose",
        help="Output control token for the response (default: prose).",
    )
    arguments.add_argument(
        "--max-generated-tokens", type=_positive_int,
        help="Maximum answer tokens to generate (default: checkpoint max_generated_tokens).",
    )
    arguments.add_argument(
        "--num-alternatives", type=_positive_int,
        help="Number of likely answers (default: checkpoint num_alternatives).",
    )
    arguments.add_argument(
        "--beam-width", type=_positive_int,
        help="Number of answer branches retained (default: checkpoint beam_width).",
    )
    arguments.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto",
        help="Inference device (default: auto).",
    )
    arguments.add_argument(
        "--threads", type=_positive_int, default=1,
        help="PyTorch CPU threads for inference (default: 1).",
    )
    arguments.add_argument(
        "--score-progress", action="store_true", help=argparse.SUPPRESS,
    )
    request = arguments.add_mutually_exclusive_group()
    request.add_argument(
        "--question", help="Ask the model a question or request a tool."
    )
    args = arguments.parse_args()
    if args.typed_context is not None and args.question is None:
        arguments.error("--typed-context requires --question")

    torch.set_num_threads(args.threads)
    def progress(message: str) -> None:
        if args.score_progress:
            print(f"[score] {message}", file=sys.stderr, flush=True)

    progress("1/6 starting CLI process")
    try:
        predictor = NextWordPredictor(
            args.checkpoint, device=args.device, progress=progress,
        )
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, EOFError, UnpicklingError) as exc:
        arguments.exit(1, f"Could not load checkpoint: {exc}\n")
    policy = ToolPolicy(execute=not args.no_execute, calculator_only=args.calculator_only)
    configured_count = getattr(predictor, "num_alternatives", 1)
    configured_width = getattr(predictor, "beam_width", 1)
    alternative_count = (
        args.num_alternatives if args.num_alternatives is not None
        else configured_count if type(configured_count) is int else 1
    )
    beam_width = (
        args.beam_width if args.beam_width is not None
        else configured_width if type(configured_width) is int else 1
    )
    if beam_width < alternative_count:
        arguments.error("--beam-width must be at least --num-alternatives")

    def print_answers(answers: list[str]) -> None:
        if len(answers) == 1:
            answer = answers[0]
            print(answer, end="" if answer.endswith("\n") else "\n")
            return
        for index, answer in enumerate(answers, 1):
            print(f"Alternative {index}:")
            print(answer, end="" if answer.endswith("\n") else "\n")
    context = None
    typed_context = None
    source_type = "text"
    if args.context is not None:
        if args.context.suffix.lower() == ".json":
            source_type = "json"
        elif args.context.suffix.lower() in CODE_SUFFIXES:
            source_type = "code"
        try:
            with args.context.open(encoding="utf-8", newline="") as context_file:
                context = context_file.read()
        except (OSError, ValueError) as exc:
            arguments.exit(1, f"Could not load context {args.context}: {exc}\n")
    if args.typed_context is not None:
        try:
            entries = json.loads(args.typed_context.read_text(encoding="utf-8"))
            typed_context = _parse_qa_record(_qa_jsonl_record(entries, args.question, ""))["context"]
        except (OSError, ValueError) as exc:
            arguments.exit(1, f"Could not load typed context {args.typed_context}: {exc}\n")
    if args.question is not None:
        try:
            progress("5/6 generating answer token by token")
            answer_options = (
                {} if args.max_generated_tokens is None
                else {"max_generated_tokens": args.max_generated_tokens}
            )
            if alternative_count == 1:
                answers = [predictor.answer(
                    args.question, context, source_type=source_type, history=typed_context,
                    policy=policy, output_type=args.output_type, **answer_options,
                )]
            else:
                answers = predictor.alternatives(
                    args.question, context, source_type=source_type, history=typed_context,
                    policy=policy, output_type=args.output_type,
                    num_alternatives=alternative_count, beam_width=beam_width,
                    **answer_options,
                )
            progress("6/6 returning result and exiting")
            print_answers(answers)
        except ValueError as exc:
            progress("6/6 reporting failure and exiting")
            arguments.exit(1, f"Could not answer question: {exc}\n")
        return
    interactive = sys.stdin.isatty()
    if interactive:
        try:
            importlib.import_module("readline")  # Enables editing and session history.
        except ImportError:
            pass

    prompt = "Question> "
    exchanges: list[ContextEntry] = []
    while True:
        try:
            prefix = input(prompt if interactive else "").strip()
        except (EOFError, KeyboardInterrupt):
            if interactive:
                print()
            return
        if prefix == "/quit":
            return
        if prefix in {"/help", "/?"}:
            print("/help, /?          Show built-in commands")
            print("/quit              End the session")
            continue
        if not prefix:
            continue
        try:
            answer_options = (
                {} if args.max_generated_tokens is None
                else {"max_generated_tokens": args.max_generated_tokens}
            )
            if alternative_count == 1:
                answers = [predictor.answer(
                    prefix, context, source_type=source_type, history=exchanges, policy=policy,
                    output_type=args.output_type, **answer_options,
                )]
            else:
                answers = predictor.alternatives(
                    prefix, context, source_type=source_type, history=exchanges, policy=policy,
                    output_type=args.output_type, num_alternatives=alternative_count,
                    beam_width=beam_width, **answer_options,
                )
        except ValueError as exc:
            print(f"Could not answer question: {exc}", file=sys.stderr)
            continue
        print_answers(answers)
        if answers[0]:
            exchanges.append({"type": "exchange", "question": prefix, "answer": answers[0]})


if __name__ == "__main__":
    _TRACE.addHandler(logging.FileHandler("cli.log", encoding="utf-8"))
    _TRACE.setLevel(logging.INFO)
    _TRACE.propagate = False
    main()
