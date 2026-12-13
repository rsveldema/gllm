from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path
from pickle import UnpicklingError

import torch

from gllm import RelationalGraphPredictor
from gllm.bpe import ByteBPE
from gllm.tool_call import ToolReply, parse_tool_call
from gllm.workspace_tools import run_workspace_tool
from train import (
    ANSWER_END,
    ANSWER_TOKEN_PREFIX,
    CODE_SUFFIXES,
    ContextEntry,
    MASK_LABEL,
    ROTARY_RELATIONS,
    TEXT_COMPLETION_WINDOW,
    TRAINING_FORMAT,
    _qa_jsonl_record,
    _tensorize_graphs,
    _text_answer_graph,
    _validate_answer,
)


# Generation budget for one answer. Tool-call answers with 10 parameters run to
# ~170 BPE tokens under a 221-merge vocabulary, so 128 truncated them mid-argument.
MAX_GENERATED_TOKENS = 256
MAX_TOOL_ROUNDS = 3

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

    def authorize(self, name: str, arguments: dict) -> bool:
        if not self.execute:
            return False
        if name == "calculate":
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




class NextWordPredictor:
    def __init__(self, checkpoint_path: Path) -> None:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint.get("training_format") != TRAINING_FORMAT:
            raise ValueError("checkpoint uses an older graph format; retrain with the current trainer")
        self.tokenizer = ByteBPE(checkpoint["bpe_merges"])
        self.vocabulary = checkpoint["vocabulary"]
        self.relations = checkpoint["relations"]
        config = checkpoint["config"]
        self.model = RelationalGraphPredictor(
            vocab_size=len(self.vocabulary),
            hidden_dim=config["hidden_dim"],
            num_relations=len(self.relations),
            num_layers=config["layers"],
            dropout=config["dropout"],
            rotary_relation_ids=[self.relations[name] for name in ROTARY_RELATIONS],
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    @torch.inference_mode()
    def answer(
        self, question: str, source: str | None = None, *,
        source_type: str = "text", history: list[ContextEntry] | None = None,
        policy: ToolPolicy | None = None,
    ) -> str:
        question = question.strip()
        policy = policy or ToolPolicy()
        context = [{"type": source_type, "text": source}] if source is not None else []
        context.extend(history or [])
        turn_context = list(context)
        answer = self._generate_completion(list(turn_context), question, "", MAX_GENERATED_TOKENS)
        for _ in range(MAX_TOOL_ROUNDS):
            block = _generated_tool_block(answer)
            if block is None:
                return answer
            call = parse_tool_call(block)
            if not policy.authorize(call.name, call.arguments):
                # Requests the CLI must not run are reported back verbatim so
                # the caller can see exactly what the model asked for.
                _trace("tool.requested", name=call.name, arguments=call.arguments)
                return block
            reply = _workspace_request(call.name, call.arguments, Path(__file__).resolve().parent)
            # Replace the generated request with its result before continuing.
            # Raw tool calls are output actions, not conversation history.
            turn_context.append({"type": "tool_reply", "text": reply.envelope()})
            # A calculator reply is already the exact answer. Retyping it through a
            # second model pass only risks changing the digits, so it ends the turn.
            if (terminal := _terminal_answer(call.name, reply)) is not None:
                _trace("tool.terminal", name=call.name, answer=terminal)
                return terminal
            answer = self._generate_completion(list(turn_context), question, "", MAX_GENERATED_TOKENS)
        raise ValueError(f"model kept requesting tools after {MAX_TOOL_ROUNDS} rounds")

    @torch.inference_mode()
    def _generate_completion(self, context: list[ContextEntry], question: str, prefix: str, limit: int) -> str:
        token_prefix = ANSWER_TOKEN_PREFIX
        labels = [
            label for label in self.vocabulary
            if label == ANSWER_END or label.startswith(token_prefix)
        ]
        if len(labels) < 2:
            raise ValueError("checkpoint has no answer tokens")
        label_ids = torch.tensor([self.vocabulary[label] for label in labels])
        token_ids = [
            None if label == ANSWER_END
            else self.tokenizer.token_id(label.removeprefix(token_prefix))
            for label in labels
        ]
        history = self.tokenizer.encode(prefix)[-TEXT_COMPLETION_WINDOW:]
        generated: list[int] = []
        utf8_tail = b""
        for step in range(1, limit + 1):
            tokens = history[-TEXT_COMPLETION_WINDOW:]
            record = _qa_jsonl_record(context, question, "")
            if _TRACE.isEnabledFor(logging.INFO):
                visible = self.tokenizer.decode(tokens, errors="replace")
                _trace(
                    "model.sent", step=step,
                    record=json.loads(_qa_jsonl_record(context, question, visible)),
                    answer_tokens=tokens,
                )
            graph = _text_answer_graph(
                "<completion>", record, complete_answer=False, tokenizer=self.tokenizer,
                answer_tokens=tokens,
            )
            (inputs,) = _tensorize_graphs([graph], self.vocabulary, self.relations)
            inputs.node_ids[list(graph.target_nodes)] = self.vocabulary[MASK_LABEL]
            features = self.model.encode(
                inputs.node_ids, inputs.edge_index_by_relation, inputs.edge_weight_by_relation,
            )
            scores = self.model.output_projection(features[-1])[label_ids]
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
        completion = self.tokenizer.decode(generated)
        _trace("model.completed", completion=completion)
        answer = prefix + completion
        if not prefix and (block := _generated_tool_block(answer)) is not None:
            answer = block
        _validate_answer(question, answer)
        return completion

def main() -> None:
    arguments = argparse.ArgumentParser(description="Predict the next word or answer a grounded code question.")
    arguments.add_argument("checkpoint", type=Path)
    arguments.add_argument("--context", type=Path, help="C++ source or implication premises for question answering.")
    arguments.add_argument("--no-execute", action="store_true",
                           help="Report model tool requests without running any program.")
    arguments.add_argument(
        "--calculator-only", action="store_true",
        help="Execute the built-in calculator but deny every other tool.",
    )
    request = arguments.add_mutually_exclusive_group()
    request.add_argument(
        "--question", help="Ask the model a question or request a tool."
    )
    args = arguments.parse_args()

    torch.set_num_threads(1)
    try:
        predictor = NextWordPredictor(args.checkpoint)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, EOFError, UnpicklingError) as exc:
        arguments.exit(1, f"Could not load checkpoint: {exc}\n")
    policy = ToolPolicy(execute=not args.no_execute, calculator_only=args.calculator_only)
    context = None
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
    if args.question is not None:
        try:
            answer = predictor.answer(args.question, context, source_type=source_type, policy=policy)
            print(answer, end="" if answer.endswith("\n") else "\n")
        except ValueError as exc:
            arguments.exit(1, f"Could not answer question: {exc}\n")
        return
    interactive = sys.stdin.isatty()
    if interactive:
        try:
            import readline  # Enables editing and session history for input().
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
            answer = predictor.answer(
                prefix, context, source_type=source_type, history=exchanges, policy=policy,
            )
        except ValueError as exc:
            print(f"Could not answer question: {exc}", file=sys.stderr)
            continue
        print(answer, end="" if answer.endswith("\n") else "\n")
        if answer:
            exchanges.append({"type": "exchange", "question": prefix, "answer": answer})


if __name__ == "__main__":
    _TRACE.addHandler(logging.FileHandler("cli.log", encoding="utf-8"))
    _TRACE.setLevel(logging.INFO)
    _TRACE.propagate = False
    main()
