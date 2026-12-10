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
from gllm.tool_call import parse_tool_call
from gllm.workspace_tools import run_workspace_tool
from train import (
    ANSWER_END,
    ANSWER_HISTORY_RELATION,
    ANSWER_TOKEN_PREFIX,
    CODE_SUFFIXES,
    ContextEntry,
    MASK_LABEL,
    TEXT_COMPLETION_WINDOW,
    TRAINING_FORMAT,
    _qa_jsonl_record,
    _tensorize_graphs,
    _text_answer_graph,
    _validate_answer,
)


MAX_GENERATED_TOKENS = 128


_TOOL_BLOCK = re.compile(r"<tool>.*?</tool>", re.DOTALL)
_TRACE = logging.getLogger("gllm.cli.trace")


def _trace(event: str, **data: object) -> None:
    if _TRACE.isEnabledFor(logging.INFO):
        _TRACE.info("%s", json.dumps({"event": event, **data}))


def _workspace_request(name: str, arguments: dict, workspace: Path) -> str:
    _trace("tool.sent", name=name, arguments=arguments)
    try:
        result = run_workspace_tool(name, arguments, workspace)
    except ValueError as exc:
        _trace("tool.received", name=name, error=str(exc))
        raise
    _trace("tool.received", name=name, result=result)
    return result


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
            rotary_relation_id=self.relations[ANSWER_HISTORY_RELATION],
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    @torch.inference_mode()
    def answer(
        self, question: str, source: str | None = None, *,
        source_type: str = "text", history: list[ContextEntry] | None = None,
        allow_edits: bool = False,
    ) -> str:
        question = question.strip()
        context = [{"type": source_type, "text": source}] if source is not None else []
        context.extend(history or [])
        answer = self._generate_completion(context, question, "", MAX_GENERATED_TOKENS)
        if (block := _generated_tool_block(answer)) is not None:
            call = parse_tool_call(block)
            if call.name == "sed" and not allow_edits:
                raise ValueError("sed modifies files and requires --allow-edits")
            if call.name in {"awk", "cat", "grep", "find", "git", "sed"}:
                return _workspace_request(
                    call.name,
                    call.arguments,
                    Path(__file__).resolve().parent,
                )
            raise ValueError(f"unknown tool: {call.name}")
        return answer

    @torch.inference_mode()
    def _generate_completion(self, context: list[ContextEntry], question: str, prefix: str, limit: int) -> str:
        labels = [
            label for label in self.vocabulary
            if label == ANSWER_END or label.startswith(ANSWER_TOKEN_PREFIX)
        ]
        if len(labels) < 2:
            raise ValueError("checkpoint has no answer tokens")
        label_ids = torch.tensor([self.vocabulary[label] for label in labels])
        token_ids = [
            None if label == ANSWER_END else int(label.removeprefix(ANSWER_TOKEN_PREFIX))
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
                "<completion>", record, complete_answer=False, tokenizer=self.tokenizer, answer_tokens=tokens,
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

    def generate(
        self, prefix: str, max_tokens: int = MAX_GENERATED_TOKENS, *,
        context: list[ContextEntry] | None = None,
    ) -> str | None:
        if not prefix or max_tokens < 1:
            return None
        return self._generate_completion(context or [], "Complete the text.", prefix, max_tokens) or None


def main() -> None:
    arguments = argparse.ArgumentParser(description="Predict the next word or answer a grounded code question.")
    arguments.add_argument("checkpoint", type=Path)
    arguments.add_argument("--context", type=Path, help="C++ source or implication premises for question answering.")
    arguments.add_argument("--allow-edits", action="store_true", help="Allow model-generated sed calls to edit workspace files.")
    request = arguments.add_mutually_exclusive_group()
    request.add_argument(
        "--question", help="Ask the model a question or request a tool."
    )
    request.add_argument("--complete-code", metavar="PREFIX", help="Generate the rest of a code snippet.")
    args = arguments.parse_args()

    torch.set_num_threads(1)
    try:
        predictor = NextWordPredictor(args.checkpoint)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, EOFError, UnpicklingError) as exc:
        arguments.exit(1, f"Could not load checkpoint: {exc}\n")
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
            answer = predictor.answer(args.question, context, source_type=source_type, allow_edits=args.allow_edits)
            print(answer, end="" if answer.endswith("\n") else "\n")
        except ValueError as exc:
            arguments.exit(1, f"Could not answer question: {exc}\n")
        return
    if args.complete_code is not None:
        try:
            entries = [{"type": source_type, "text": context}] if context is not None else []
            print(predictor._generate_completion(
                entries, "Complete the code.", args.complete_code, MAX_GENERATED_TOKENS,
            ), end="")
        except ValueError as exc:
            arguments.exit(1, f"Could not complete code: {exc}\n")
        return

    interactive = sys.stdin.isatty()
    if interactive:
        try:
            import readline  # Enables editing and session history for input().
        except ImportError:
            pass

    prompt = "Question or /complete PREFIX> " if context is None else "Question> "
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
            if context is None:
                print("/complete PREFIX   Continue a text prefix")
            print("/quit              End the session")
            continue
        if not prefix:
            continue
        if context is None and (prefix == "/complete" or prefix.startswith("/complete ")):
            try:
                prediction = predictor.generate(prefix.removeprefix("/complete").lstrip(), context=exchanges)
            except ValueError as exc:
                print(f"Could not complete text: {exc}", file=sys.stderr)
                continue
            print(prediction if prediction is not None else "No continuation generated.")
            continue
        try:
            answer = predictor.answer(
                prefix, context, source_type=source_type, history=exchanges, allow_edits=args.allow_edits,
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
