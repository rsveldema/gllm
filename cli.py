from __future__ import annotations

import argparse
import re
import shlex
import subprocess
import sys
from collections import deque
from functools import lru_cache
from pathlib import Path
from pickle import UnpicklingError

import torch
from lark import Tree

from gllm import GrammarParser, ParseError, RelationalGraphPredictor, Symbol
from gllm.qa import (
    LOGIC_SUPPORTED,
    OPENMP_ELIGIBLE,
    PHYSICS_SUPPORTED,
    ground_question,
    insert_openmp_directive,
)
from gllm.tool_call import parse_tool_call
from gllm.workspace_tools import run_workspace_tool
from train import (
    MASK_LABEL,
    ParsedGraph,
    _answer_candidates,
    _graph_from_tree,
    _logic_candidates,
    _openmp_candidates,
    _parse_graph,
    _physics_candidates,
    _tensorize_graphs,
)


MAX_SUFFIX_TOKENS = 6
MAX_PARSE_ATTEMPTS = 96
WORD = re.compile(r"[^\W\d_][\w'-]*")
CPP_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)*")
LANGUAGE_EXTENSIONS = {
    "c": "c",
    "c++": "cpp",
    "c#": "cs",
    "f#": "fs",
    "go": "go",
    "java": "java",
    "javascript": "js",
    "kotlin": "kt",
    "objective-c": "m",
    "python": "py",
    "ruby": "rb",
    "rust": "rs",
    "swift": "swift",
    "typescript": "ts",
}


@lru_cache(maxsize=1)
def _tool_parser() -> GrammarParser:
    return GrammarParser.from_file([Path(__file__).resolve().parent / "grammars/tool_call.bnf"])


@lru_cache(maxsize=1)
def _math_question_parser() -> GrammarParser:
    grammar = Path(__file__).resolve().parent / "grammars/algebra.bnf"
    return GrammarParser.from_file([grammar], start_symbol="math_question")


@lru_cache(maxsize=1)
def _parse_qa_context(source: str, grammars: tuple[Path, ...], start_symbol: str) -> Tree:
    parser = GrammarParser.from_file(grammars, start_symbol=start_symbol)
    return parser.parse(source).to_annotated_tree(resolve_ambiguity=True)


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


def _route_workspace_request(question: str) -> str | None:
    workspace = Path(__file__).resolve().parent
    git_request = re.fullmatch(r"git\s+(.+)", question, flags=re.IGNORECASE)
    if git_request:
        try:
            arguments = shlex.split(git_request.group(1))
        except ValueError as exc:
            raise ValueError(f"invalid git arguments: {exc}") from exc
        return run_workspace_tool("git", {"args": arguments}, workspace)

    use_request = re.fullmatch(
        r"does\s+(?:this|the)\s+project\s+use\s+(.+)",
        question.rstrip(".!?"),
        flags=re.IGNORECASE,
    )
    if use_request:
        term = use_request.group(1).strip().strip("\"'")
        if term:
            return run_workspace_tool(
                "grep",
                {"pattern": re.escape(term), "path": "."},
                workspace,
            )

    contains_request = re.fullmatch(
        r"does\s+(?:this|the)\s+project\s+contain\s+(.+?)\s+code",
        question.rstrip(".!?"),
        flags=re.IGNORECASE,
    )
    if contains_request:
        language = contains_request.group(1).strip().casefold()
        extension = LANGUAGE_EXTENSIONS.get(language, language)
        if not re.fullmatch(r"[a-z0-9_-]+", extension):
            raise ValueError(f"unsupported programming language name: {language}")
        return run_workspace_tool(
            "find",
            {"name": f"*.{extension}", "path": "."},
            workspace,
        )
    return None


def _matching_tokens(tokens: tuple[str, ...], expected: tuple[Symbol, ...]) -> tuple[str, ...]:
    literals = {terminal.name for terminal in expected if not terminal.regex}
    patterns = [re.compile(terminal.name) for terminal in expected if terminal.regex]
    return tuple(
        token for token in tokens
        if token in literals or any(pattern.fullmatch(token) for pattern in patterns)
    )


def _complete_graph(
    text: str, parser: GrammarParser, vocabulary_tokens: tuple[str, ...]
) -> ParsedGraph | None:
    """Find a short grammatical continuation to supply the masked node's context."""
    pending = deque([(text, 0)])
    seen_expectations = set()
    for _ in range(MAX_PARSE_ATTEMPTS):
        if not pending:
            break
        source, depth = pending.popleft()
        try:
            return _parse_graph("<input>", source, parser)
        except ValueError as exc:
            error = exc.__cause__
            if not isinstance(error, ParseError):
                raise
            expected = error.expected_at_eof
        if not expected or depth >= MAX_SUFFIX_TOKENS:
            continue
        state = (depth, frozenset(expected))
        if state in seen_expectations:
            continue
        seen_expectations.add(state)
        literals = {terminal.name for terminal in expected if not terminal.regex}
        known = _matching_tokens(vocabulary_tokens, expected)
        other_literals = sorted(literals.difference(known), key=lambda word: (len(word), word))
        for token in (*known, *other_literals[:8]):
            pending.append((f"{source} {token}", depth + 1))
    return None


class NextWordPredictor:
    def __init__(self, checkpoint_path: Path, grammar_paths: list[Path] | None = None) -> None:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        self.vocabulary = checkpoint["vocabulary"]
        self.relations = checkpoint["relations"]
        config = checkpoint["config"]
        if grammar_paths is None:
            stored = checkpoint["grammar"]
            names = [stored] if isinstance(stored, str) else stored
            grammar_paths = []
            for name in names:
                path = Path(name)
                if not path.is_absolute() and not path.is_file():
                    path = Path(__file__).resolve().parent / path
                grammar_paths.append(path)
        self.parser = GrammarParser.from_file(grammar_paths)
        self.grammar_paths = grammar_paths
        self.math_parser = GrammarParser.from_file(
            [Path(__file__).resolve().parent / "grammars/algebra.bnf"]
        )
        self.question_parser = None
        if question_grammar := checkpoint.get("question_grammar"):
            path = Path(question_grammar)
            if not path.is_absolute() and not path.is_file():
                path = Path(__file__).resolve().parent / path
            self.question_parser = GrammarParser.from_file([path])
        self.model = RelationalGraphPredictor(
            vocab_size=len(self.vocabulary),
            hidden_dim=config["hidden_dim"],
            num_relations=len(self.relations),
            num_layers=config["layers"],
            dropout=config["dropout"],
            qa_enabled=self.question_parser is not None,
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        self.tokens = tuple(sorted(
            label.removeprefix("token:")
            for label in self.vocabulary
            if label.startswith("token:")
        ))
        self.words = tuple(token for token in self.tokens if WORD.fullmatch(token))

    @torch.inference_mode()
    def answer(self, question: str, source: str | None = None) -> str:
        question = question.strip()
        if self.is_math_question(question):
            return self.answer_math(question)
        if question.casefold().rstrip(".?") == "call clang format to format the example":
            question = '<tool>{"name":"clang_format","arguments":{}}</tool>'
        if question.startswith("<tool"):
            call = parse_tool_call(question, _tool_parser())
            if call.name == "solve_math":
                problem = call.arguments.get("question")
                if call.arguments.keys() != {"question"} or not isinstance(problem, str):
                    raise ValueError("solve_math requires one math question")
                return self.answer_math(problem.strip())
            if call.name in {"grep", "find", "git", "python"}:
                return run_workspace_tool(
                    call.name,
                    call.arguments,
                    Path(__file__).resolve().parent,
                )
            if source is None:
                raise ValueError("this tool requires --context")
            if call.name == "clang_format":
                if call.arguments:
                    raise ValueError("clang_format formats the context and takes no arguments")
                return _clang_format(source)
            if call.name != "parallelize_openmp":
                raise ValueError(f"unknown tool: {call.name}")
            function = call.arguments.get("function")
            if (
                call.arguments.keys() != {"function"} or not isinstance(function, str)
                or not CPP_NAME.fullmatch(function)
            ):
                raise ValueError("parallelize_openmp requires one C++ function name")
            question = f"Parallelize {function} using OpenMP"
        if (result := _route_workspace_request(question)) is not None:
            return result
        if source is None:
            raise ValueError("expected a supported math question or a grounded question with --context")
        if self.question_parser is None:
            raise ValueError("the checkpoint has no question-answering head")
        query = self.question_parser.parse(question).to_annotated_tree(resolve_ambiguity=True)
        is_logic = "logic_premise" in query.meta.attributes
        is_physics = any(
            name in query.meta.attributes
            for name in ("physics_measure", "physics_times_left", "physics_divided_left")
        )
        if is_logic and LOGIC_SUPPORTED not in self.relations:
            raise ValueError("train the checkpoint with the logic QA examples first")
        if is_physics and PHYSICS_SUPPORTED not in self.relations:
            raise ValueError("train the checkpoint with the physics QA examples first")
        start = (
            "logic_qa_context" if is_logic
            else "physics_sample" if is_physics
            else "translation_unit"
        )
        context = _parse_qa_context(source, tuple(self.grammar_paths), start)
        tree = ground_question(query, context)
        graph = _graph_from_tree("<question>", tree)
        candidates = _answer_candidates(graph)
        openmp = _openmp_candidates(graph)
        if openmp and OPENMP_ELIGIBLE not in self.relations:
            raise ValueError("train the checkpoint with the OpenMP QA examples first")
        (inputs,) = _tensorize_graphs([graph], self.vocabulary, self.relations)
        scores = self.model.answer_scores(
            inputs.node_ids, inputs.edge_index_by_relation, inputs.edge_weight_by_relation,
            torch.tensor(candidates),
        )
        eligible = (
            _logic_candidates(graph) if is_logic
            else _physics_candidates(graph) if is_physics
            else openmp
        )
        if eligible:
            best = max(
                (index for index, node in enumerate(candidates) if node in eligible),
                key=lambda index: scores[index].item(),
            )
        else:
            best = scores.argmax().item()
        selected = candidates[best]
        if openmp:
            offset = graph.token_positions[selected]
            if offset is None:
                raise ValueError("the selected loop has no source position")
            return insert_openmp_directive(source, offset)
        return graph.labels[selected].removeprefix("token:")

    @staticmethod
    def is_math_question(question: str) -> bool:
        try:
            _math_question_parser().parse(question)
        except ParseError:
            return False
        return True

    def answer_math(self, question: str) -> str:
        question = question.strip()
        if not self.is_math_question(question):
            raise ValueError("question does not match the math question grammar")
        prefix = f"{question} Answer:"
        for step in range(MAX_SUFFIX_TOKENS + 1):
            try:
                self.math_parser.parse(prefix)
            except ParseError as exc:
                if not exc.expected_at_eof:
                    raise ValueError("checkpoint grammar cannot complete this math question") from exc
                if step == MAX_SUFFIX_TOKENS:
                    break
                token = self.predict(
                    prefix,
                    include_nonwords=True,
                    parser=self.math_parser,
                )
                if token is None:
                    raise ValueError("the model could not generate a math answer")
                prefix += f" {token}"
            else:
                return prefix.partition("Answer:")[2].strip().removesuffix(".").rstrip()
        raise ValueError("the model did not complete a math answer")

    @torch.inference_mode()
    def predict(
        self,
        prefix: str,
        *,
        include_nonwords: bool = False,
        parser: GrammarParser | None = None,
    ) -> str | None:
        prefix = prefix.strip()
        if not prefix:
            return None
        parser = parser or self.parser
        tokens = self.tokens if include_nonwords else self.words
        try:
            parser.parse(prefix)
        except ParseError as error:
            if error.expected_at_eof:
                tokens = _matching_tokens(tokens, error.expected_at_eof)
        offset = len(prefix) + 1
        best_word = None
        best_score = float("-inf")
        for word in tokens:
            graph = _complete_graph(f"{prefix} {word}", parser, self.tokens)
            if graph is None:
                continue
            label = f"token:{word}"
            target = next(
                (index for index, position in enumerate(graph.token_positions)
                 if position == offset and graph.labels[index] == label),
                None,
            )
            if target is None:
                continue
            (tensor_graph,) = _tensorize_graphs([graph], self.vocabulary, self.relations)
            node_ids = tensor_graph.node_ids
            for index, position in enumerate(graph.token_positions):
                if position is not None and position >= offset:
                    node_ids[index] = self.vocabulary[MASK_LABEL]
            logits = self.model(
                node_ids, tensor_graph.edge_index_by_relation, tensor_graph.edge_weight_by_relation
            )
            score = logits[target].log_softmax(dim=-1)[self.vocabulary[label]].item()
            if score > best_score:
                best_word, best_score = word, score
        return best_word


def main() -> None:
    arguments = argparse.ArgumentParser(description="Predict the next word or answer a grounded code question.")
    arguments.add_argument("checkpoint", type=Path)
    arguments.add_argument("--grammar", type=Path, nargs="+", help="Override the grammar files in the checkpoint.")
    arguments.add_argument("--context", type=Path, help="C++ source or implication premises for question answering.")
    arguments.add_argument(
        "--question", help="Answer a math question, ask about --context, or run a tagged tool call."
    )
    args = arguments.parse_args()

    torch.set_num_threads(1)
    try:
        predictor = NextWordPredictor(args.checkpoint, args.grammar)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, EOFError, UnpicklingError) as exc:
        arguments.exit(1, f"Could not load checkpoint or grammar: {exc}\n")
    context = None
    if args.context is not None:
        try:
            with args.context.open(encoding="utf-8", newline="") as context_file:
                context = context_file.read()
        except (OSError, ValueError) as exc:
            arguments.exit(1, f"Could not load context {args.context}: {exc}\n")
    if args.question is not None:
        try:
            answer = predictor.answer(args.question, context)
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

    prompt = "Question> " if context is not None else "Sentence prefix or math question> "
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
                or predictor.is_math_question(prefix)
            ):
                answer = predictor.answer(prefix, context)
            else:
                answer = None
        except ValueError as exc:
            print(f"Could not answer question: {exc}", file=sys.stderr)
            continue
        if answer is not None:
            print(answer, end="" if answer.endswith("\n") else "\n")
            continue
        prediction = predictor.predict(prefix)
        print(prediction if prediction is not None else "No grammatical next word found.")


if __name__ == "__main__":
    main()
