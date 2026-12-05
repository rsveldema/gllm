from __future__ import annotations

import argparse
import re
import sys
from collections import deque
from pathlib import Path
from pickle import UnpicklingError

import torch

from gllm import GrammarParser, ParseError, RelationalGraphPredictor, Symbol
from train import MASK_LABEL, ParsedGraph, _parse_graph, _tensorize_graphs


MAX_SUFFIX_TOKENS = 6
MAX_PARSE_ATTEMPTS = 96
WORD = re.compile(r"[^\W\d_][\w'-]*")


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
        self.model = RelationalGraphPredictor(
            vocab_size=len(self.vocabulary),
            hidden_dim=config["hidden_dim"],
            num_relations=len(self.relations),
            num_layers=config["layers"],
            dropout=config["dropout"],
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
    def predict(self, prefix: str) -> str | None:
        prefix = prefix.strip()
        if not prefix:
            return None
        words = self.words
        try:
            self.parser.parse(prefix)
        except ParseError as error:
            if error.expected_at_eof:
                words = _matching_tokens(words, error.expected_at_eof)
        offset = len(prefix) + 1
        best_word = None
        best_score = float("-inf")
        for word in words:
            graph = _complete_graph(f"{prefix} {word}", self.parser, self.tokens)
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
    arguments = argparse.ArgumentParser(description="Predict the next word from a gllm checkpoint.")
    arguments.add_argument("checkpoint", type=Path)
    arguments.add_argument("--grammar", type=Path, nargs="+", help="Override the grammar files in the checkpoint.")
    args = arguments.parse_args()

    torch.set_num_threads(1)
    try:
        predictor = NextWordPredictor(args.checkpoint, args.grammar)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, EOFError, UnpicklingError) as exc:
        arguments.exit(1, f"Could not load checkpoint or grammar: {exc}\n")

    interactive = sys.stdin.isatty()
    if interactive:
        try:
            import readline  # Enables editing and session history for input().
        except ImportError:
            pass

    while True:
        try:
            prefix = input("Sentence prefix> " if interactive else "").strip()
        except (EOFError, KeyboardInterrupt):
            if interactive:
                print()
            return
        if prefix == "/quit":
            return
        if prefix:
            prediction = predictor.predict(prefix)
            print(prediction if prediction is not None else "No grammatical next word found.")


if __name__ == "__main__":
    main()
