from __future__ import annotations

import argparse
import json
import logging
import re
import subprocess
import sys
from pathlib import Path
from pickle import UnpicklingError

import torch

from gllm import RelationalGraphPredictor
from gllm.tool_call import parse_tool_call
from gllm.workspace_tools import run_workspace_tool
from train import (
    ANSWER_END,
    ANSWER_TOKEN_PREFIX,
    CODE_SUFFIXES,
    ContextEntry,
    MASK_LABEL,
    TEXT_COMPLETION_WINDOW,
    TRAINING_FORMAT,
    _completion_tokens,
    _qa_jsonl_record,
    _tensorize_graphs,
    _text_answer_graph,
    _validate_answer,
)


MAX_GENERATED_WORDS = 64


def _clang_format(source: str) -> str:
    try:
        result = subprocess.run(
            ["clang-format", "--style=LLVM", "--assume-filename=example.cpp"],
            input=source, encoding="utf-8", capture_output=True, check=True, timeout=30,
        )
    except FileNotFoundError as exc:
        raise ValueError("clang-format was not found on PATH") from exc
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.strip() or f"exit status {exc.returncode}"
        raise ValueError(f"clang-format failed: {detail}") from exc
    except subprocess.TimeoutExpired as exc:
        raise ValueError("clang-format timed out") from exc
    return result.stdout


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
            raise ValueError("the checkpoint must be retrained with the JSONL trainer")
        self.vocabulary = checkpoint["vocabulary"]
        self.relations = checkpoint["relations"]
        config = checkpoint["config"]
        self.model = RelationalGraphPredictor(
            vocab_size=len(self.vocabulary),
            hidden_dim=config["hidden_dim"],
            num_relations=len(self.relations),
            num_layers=config["layers"],
            dropout=config["dropout"],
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
        answer = self._generate_completion(context, question, "", MAX_GENERATED_WORDS)
        if (block := _generated_tool_block(answer)) is not None:
            call = parse_tool_call(block)
            if call.name == "solve_math":
                problem = call.arguments.get("question")
                if call.arguments.keys() != {"question"} or not isinstance(problem, str):
                    raise ValueError("solve_math requires one math question")
                return self._generate_completion(context, problem.strip(), "", MAX_GENERATED_WORDS)
            if call.name == "sed" and not allow_edits:
                raise ValueError("sed modifies files and requires --allow-edits")
            if call.name in {"awk", "cat", "grep", "find", "git", "sed"}:
                return _workspace_request(
                    call.name,
                    call.arguments,
                    Path(__file__).resolve().parent,
                )
            if call.name == "clang_format":
                if source is None:
                    raise ValueError("clang_format requires --context")
                if call.arguments:
                    raise ValueError("clang_format formats the context and takes no arguments")
                _trace("tool.sent", name=call.name, source=source)
                try:
                    result = _clang_format(source)
                except ValueError as exc:
                    _trace("tool.received", name=call.name, error=str(exc))
                    raise
                _trace("tool.received", name=call.name, result=result)
                return result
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
        history = _completion_tokens(prefix)[-TEXT_COMPLETION_WINDOW:]
        generated: list[str] = []
        for step in range(1, limit + 1):
            answer = "".join(history[-TEXT_COMPLETION_WINDOW:])
            record = _qa_jsonl_record(context, question, answer)
            if _TRACE.isEnabledFor(logging.INFO):
                _trace("model.sent", step=step, record=json.loads(record))
            graph = _text_answer_graph("<completion>", record, complete_answer=False)
            (inputs,) = _tensorize_graphs([graph], self.vocabulary, self.relations)
            inputs.node_ids[list(graph.target_nodes)] = self.vocabulary[MASK_LABEL]
            features = self.model.encode(
                inputs.node_ids, inputs.edge_index_by_relation, inputs.edge_weight_by_relation,
            )
            scores = self.model.output_projection(features[-1])[label_ids]
            predicted = labels[scores.argmax().item()]
            _trace("model.received", step=step, prediction=predicted)
            if predicted == ANSWER_END:
                break
            token = predicted.removeprefix(ANSWER_TOKEN_PREFIX)
            generated.append(token)
            history.append(token)
        completion = "".join(generated)
        _trace("model.completed", completion=completion)
        answer = prefix + completion
        if not prefix and (block := _generated_tool_block(answer)) is not None:
            answer = block
        _validate_answer(question, answer)
        return completion

    def generate(
        self, prefix: str, max_words: int = MAX_GENERATED_WORDS, *,
        context: list[ContextEntry] | None = None,
    ) -> str | None:
        if not prefix or max_words < 1:
            return None
        return self._generate_completion(context or [], "Complete the text.", prefix, max_words) or None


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
                entries, "Complete the code.", args.complete_code, MAX_GENERATED_WORDS,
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

    prompt = "Question> " if context is not None else "Sentence prefix or question> "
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
        if not prefix:
            continue
        try:
            if (
                context is not None
                or prefix.startswith("<tool")
                or re.match(r"git\s", prefix, re.IGNORECASE)
                or prefix.endswith("?")
                or prefix.casefold().startswith(("solve ", "calculate ", "evaluate ", "show ", "is there ", "replace "))
            ):
                answer = predictor.answer(
                    prefix, context, source_type=source_type, history=exchanges, allow_edits=args.allow_edits,
                )
            else:
                answer = None
        except ValueError as exc:
            print(f"Could not answer question: {exc}", file=sys.stderr)
            continue
        if answer is not None:
            print(answer, end="" if answer.endswith("\n") else "\n")
            if answer:
                exchanges.append({"type": "exchange", "question": prefix, "answer": answer})
            continue
        try:
            prediction = predictor.generate(prefix, context=exchanges)
        except ValueError as exc:
            print(f"Could not complete text: {exc}", file=sys.stderr)
            continue
        print(prediction if prediction is not None else "No continuation generated.")


if __name__ == "__main__":
    _TRACE.addHandler(logging.FileHandler("cli.log", encoding="utf-8"))
    _TRACE.setLevel(logging.INFO)
    _TRACE.propagate = False
    main()
