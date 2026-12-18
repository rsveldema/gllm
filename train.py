from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import sys
from collections import defaultdict
from collections.abc import Iterator, Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic
from typing import Any, TextIO, TypeVar

import torch
from lark import Token, Tree
from torch import Tensor
from torch.nn import functional as F

from gllm import ParseError, RelationalGraphPredictor, Symbol
from gllm.bpe import ByteBPE
from gllm.logic_graph import logic_choice_options, logic_graph
from gllm.physics_graph import PHYSICS_LABELS, PHYSICS_RELATIONS, physics_graph
from gllm.prose_graph import PROSE_LABELS, PROSE_RELATIONS, prose_graph
from gllm.output_frontier import OutputFrontier
from gllm.tree_sitter_relations import TREE_SITTER_RELATION_NAMES
from gllm.completion_syntax import (
    CODE_LANGUAGES_BY_SUFFIX, answer_language, code_language, parse_tree, syntax_trees,
    take_fallback_warnings,
)
from gllm.tool_call import parse_tool_call, parse_tool_reply

import generate_coding_algorithms


MASK_LABEL = "<MASK>"
UNKNOWN_LABEL = "<UNK>"
UNKNOWN_RELATION = "<UNK_RELATION>"
WORKLOADS = ("qa",)
METRIC_COLUMNS = (
    "epoch", "elapsed_seconds", "epoch_seconds", "train_loss", "validation_loss",
    "train_perplexity", "validation_perplexity", "validation_accuracy", "learning_rate",
    "parser_warnings",
    *(f"{split}_{workload}_{metric}"
      for workload in WORKLOADS
      for split, metrics in (("train", ("loss", "targets")), ("validation", ("loss", "targets", "accuracy")))
      for metric in metrics),
)
Sample = TypeVar("Sample")
RESUME_CHECKPOINT_SUFFIX = re.compile(r"[0-9]{8}T[0-9]{12}Z\.pt")


class ParseValueError(ValueError):
    """Raised when parsed training data violates a semantic constraint."""


@dataclass(frozen=True)
class EpochGenerator:
    name: str
    priority: int
    grammar: str
    variants: int


EPOCH_GENERATORS = {
    "coding_algorithms": generate_coding_algorithms,
}


def _preprocessing_progress(items: Sequence[Sample], label: str) -> Iterator[Sample]:
    total = len(items)
    if not total:
        return
    interactive = sys.stderr.isatty()
    interval = 0.25 if interactive else 10.0
    started = last_update = monotonic()

    def show(done: int, elapsed: float) -> None:
        filled = 20 * done // total
        bar = "#" * filled + "-" * (20 - filled)
        prefix = "\r" if interactive else ""
        end = "" if interactive and done < total else "\n"
        print(f"{prefix}{label} [{bar}] {done}/{total} ({elapsed:.1f}s)",
              file=sys.stderr, end=end, flush=True)

    show(0, 0)
    for done, item in enumerate(items, 1):
        yield item
        now = monotonic()
        if done == total or now - last_update >= interval:
            show(done, now - started)
            last_update = now


def _resume_checkpoints(output: Path) -> list[Path]:
    prefix = f"{output.name}.resume-"
    return sorted(
        path for path in output.parent.iterdir()
        if path.is_file() and path.name.startswith(prefix)
        and RESUME_CHECKPOINT_SUFFIX.fullmatch(path.name[len(prefix):])
    ) if output.parent.is_dir() else []


def _save_periodic_checkpoint(output: Path, payload: dict[str, Any]) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    destination = output.with_name(f"{output.name}.resume-{timestamp}.pt")
    with NamedTemporaryFile(dir=output.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(payload, temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)

    for path in _resume_checkpoints(output)[:-3]:
        path.unlink(missing_ok=True)
    return destination


def _checkpoint_improved(
    best_epoch: int,
    best_validation_accuracy: float,
    best_validation_loss: float,
    validation_accuracy: float,
    validation_loss: float,
    min_improvement: float,
) -> bool:
    """Decide whether an epoch deserves to become the saved checkpoint.

    Selection runs on validation answer-token accuracy: a router that keeps
    answering correctly while its loss drifts up is still the better model,
    which is exactly what a loss-only rule throws away. Loss only breaks ties,
    so equal accuracy prefers the sharper distribution.
    """
    if best_epoch == 0:
        return True
    if validation_accuracy > best_validation_accuracy * (1.0 + min_improvement):
        return True
    return (
        validation_accuracy >= best_validation_accuracy
        and validation_loss < best_validation_loss * (1.0 - min_improvement)
    )


def _perplexity(loss: float) -> float:
    try:
        return math.exp(loss)
    except OverflowError:
        return math.inf


@dataclass(frozen=True)
class ParsedGraph:
    source: str
    epoch: int
    labels: tuple[str, ...]
    parent_rules: tuple[str, ...]
    incident_relations: tuple[tuple[str, ...], ...]
    edges: tuple[tuple[str, int, int, float], ...]
    target_nodes: tuple[int, ...] = ()
    target_weights: tuple[float, ...] = ()
    target_categories: tuple[str, ...] = ()
    candidate_nodes: tuple[int, ...] = ()
    candidate_target: int = -1




ANSWER_TOKEN_PREFIX = "answer_token:"
ANSWER_END = "<ANSWER_END>"
TEXT_COMPLETION_WINDOW = 128
ANSWER_HISTORY_WIDTH = 8
ANSWER_HISTORY_RELATION = "answer_history"
CONTEXT_INPUT_RELATION = "context_input"
QUESTION_INPUT_RELATION = "question_input"
OUTPUT_TYPE_INPUT_RELATION = "output_type_input"
# The parse nodes of the context and question carry no usable token position: a
# tree-sitter terminal repeats the same characters at unrelated node indices.
# They still summarise the surface structure the answer has to follow, so they
# reach the prediction slots through these ordinary scaled relations.
CONTEXT_SYNTAX_RELATION = "context_syntax"
QUESTION_SYNTAX_RELATION = "question_syntax"
# Code syntax tokens and identifier bindings approximate attention over the
# parsed question, context, and visible answer prefix without Q/K/V scores.
CONTEXT_SYNTAX_TOKEN_RELATION = "context_syntax_token"
QUESTION_SYNTAX_TOKEN_RELATION = "question_syntax_token"
ANSWER_SYNTAX_TOKEN_RELATION = "answer_syntax_token"
SAME_SYMBOL_RELATION = "same_symbol"
SYMBOL_COPY_RELATION = "symbol_copy"
SYNTAX_RELATION_FORWARD_RELATION = "syntax_relation_forward"
SYNTAX_RELATION_BACKWARD_RELATION = "syntax_relation_backward"
QUESTION_SEQUENCE_FORWARD_RELATION = "question_sequence_forward"
QUESTION_SEQUENCE_BACKWARD_RELATION = "question_sequence_backward"
CONTEXT_SEQUENCE_FORWARD_RELATION = "context_sequence_forward"
CONTEXT_SEQUENCE_BACKWARD_RELATION = "context_sequence_backward"
INPUT_RELATIONS = frozenset({
    OUTPUT_TYPE_INPUT_RELATION,
    SAME_SYMBOL_RELATION,
    SYNTAX_RELATION_FORWARD_RELATION,
    SYNTAX_RELATION_BACKWARD_RELATION,
    QUESTION_SEQUENCE_FORWARD_RELATION,
    QUESTION_SEQUENCE_BACKWARD_RELATION,
    CONTEXT_SEQUENCE_FORWARD_RELATION,
    CONTEXT_SEQUENCE_BACKWARD_RELATION,
})
_CODE_SYMBOL = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+(?:\.[0-9]+)?")
# Relations whose edge payload is a source token position.  Their messages are
# rotated by that position instead of scaled, so a prediction slot can tell two
# source tokens apart.  Every other relation uses its payload as a scale.
ROTARY_RELATIONS = (ANSWER_HISTORY_RELATION, CONTEXT_INPUT_RELATION, QUESTION_INPUT_RELATION)
# Rotary payloads share one number line per record so rotations from different
# relations cannot alias onto each other: the answer history keeps 1..width, the
# question tokens continue after it, and the context tokens continue after those.
TRAINING_FORMAT = "jsonl-qa-byte-bpe-v37"
TOOL_TEMPLATE_WEIGHT = 0.2
TOOL_CONTENT_WEIGHT = 1.0
ContextEntry = dict[str, str]
TOOL_CONTEXT_TYPES = frozenset({"tool_reply"})
HISTORY_CONTEXT_TYPES = frozenset({"exchange"}) | TOOL_CONTEXT_TYPES
CODE_SUFFIXES = frozenset(CODE_LANGUAGES_BY_SUFFIX)
BYTE_TOKENIZER = ByteBPE()
CANDIDATE_OBJECTIVES = ("cross_entropy", "grpo")
CODE_OUTPUT_REQUEST = re.compile(
    r"(?i)(?<![a-z0-9_])answer in (?:code|java|c\+\+)(?=$|[\s.,;:!?])"
)
LOGIC_OUTPUT_REQUEST = re.compile(
    r"(?i)(?<![a-z0-9_])answer (?:logically|in logic|formally)(?=$|[\s.,;:!?])"
)


def requested_output_type(question: str, declared: str = "prose") -> str:
    """Resolve the single output control token requested by a question."""
    if LOGIC_OUTPUT_REQUEST.search(question):
        return "logic"
    return "code" if CODE_OUTPUT_REQUEST.search(question) else declared


def _qa_jsonl_record(
    context: list[ContextEntry], question: str, answer: str, epoch: int = -1,
    output_type: str = "prose",
) -> str:
    return json.dumps({
        "context": context, "question": question, "answer": answer,
        "output_type": requested_output_type(question, output_type), "epoch": epoch,
    })


def _parse_qa_record(record: str) -> dict[str, Any]:
    parse_tree(record, "json")
    fields = json.loads(record)
    required = {"context", "question", "answer", "output_type", "epoch"}
    if not isinstance(fields, dict) or fields.keys() != required:
        raise ValueError(
            "JSONL records require exactly context, question, answer, output_type, and epoch"
        )
    if not isinstance(fields["question"], str) or not fields["question"].strip():
        raise ValueError("question must be a nonempty string")
    if not isinstance(fields["answer"], str):
        raise ValueError("answer must be a string")
    if fields["output_type"] not in {"logic", "code", "prose"}:
        raise ValueError("output_type must be logic, code, or prose")
    fields["output_type"] = requested_output_type(
        fields["question"], fields["output_type"],
    )
    if not isinstance(fields["context"], list):
        raise ValueError("context must be an array of typed entries")
    if type(fields["epoch"]) is not int or fields["epoch"] < -1:
        raise ValueError("epoch must be -1 or a nonnegative integer")
    for entry in fields["context"]:
        if not isinstance(entry, dict) or not all(isinstance(value, str) for value in entry.values()):
            raise ValueError("context entries must be objects with string fields")
        kind = entry.get("type")
        if kind in {"code", "json", "text"} and entry.keys() == {"type", "text"}:
            continue
        if kind == "exchange" and entry.keys() == {"type", "question", "answer"}:
            continue
        if kind in TOOL_CONTEXT_TYPES and entry.keys() == {"type", "text"}:
            # Executed requests are replaced by their result in context.
            parse_tool_reply(entry["text"])
            continue
        raise ValueError(
            "context entry must be text, code, JSON, a question–answer exchange, "
            "a tool request, or a tool reply"
        )
    return fields


def _production_symbol(symbol: Symbol) -> str:
    if symbol.regex:
        value = f"/{symbol.name}/"
    elif symbol.terminal:
        value = json.dumps(symbol.name)
    else:
        value = symbol.name
    return f"{symbol.alias}:{value}" if symbol.alias else value


def _answer_target_metadata(
    answer: str, tokenizer: ByteBPE,
) -> tuple[list[float], list[str]]:
    """Assign loss weights structurally to answer tokens and the end target."""
    tokens = tokenizer.encode(answer)
    if not answer.startswith("<tool>"):
        return [TOOL_CONTENT_WEIGHT] * (len(tokens) + 1), ["answer"] * (len(tokens) + 1)

    # Validation also guarantees that this is one complete tool envelope. Tool
    # JSON is encoded with reserved template token IDs, so content can never
    # share a token (and therefore a loss weight) with its surrounding syntax.
    parse_tool_call(answer)
    categories = [
        "tool_template" if token in tokenizer.tool_template_token_ids else "tool_content"
        for token in tokens
    ]
    weights = [
        TOOL_TEMPLATE_WEIGHT if category == "tool_template" else TOOL_CONTENT_WEIGHT
        for category in categories
    ]
    return [*weights, TOOL_CONTENT_WEIGHT], [*categories, "answer_end"]


def _text_answer_graph(
    source: str, record: str, *, complete_answer: bool = True, code_hint: str | None = None,
    tokenizer: ByteBPE = BYTE_TOKENIZER, answer_tokens: list[int] | None = None,
    target_weights: list[float] | None = None,
    target_categories: list[str] | None = None, required_grammar: str = "general",
) -> ParsedGraph:
    fields = _parse_qa_record(record)
    labels = ["<CONTEXT>"]
    edges: list[tuple[str, int, int, float]] = []
    question = fields["question"]
    logic = logic_graph(
        [entry["text"] for entry in fields["context"] if entry["type"] == "text"],
        question, tokenizer,
    )
    if required_grammar == "logic" and logic is None:
        raise ParseError("required logic grammar did not parse the context and question")

    def append_syntax(
        node: Tree | Token, *, add_shortcuts: bool = False,
    ) -> tuple[int, list[tuple[int, str]]]:
        indices: dict[int, int] = {}
        syntax_tokens: list[tuple[int, str]] = []

        def append_node(label: str) -> int:
            index = len(labels)
            labels.append(label)
            return index

        def visit(item: Tree | Token) -> int:
            if not isinstance(item, Tree):
                index = append_node(f"token:{item}")
                indices[id(item)] = index
                syntax_tokens.append((index, str(item)))
                return index

            children = [visit(child) for child in item.children]
            production = getattr(item.meta, "production", None)
            rule = None
            if production is not None:
                rhs = " ".join(_production_symbol(symbol) for symbol in production.rhs)
                rule = append_node(f"production:{production.lhs} -> {rhs or 'ε'}")
                edges.extend(("production_input", child, rule, 1.0) for child in children)

            relations = []
            for relation in getattr(item.meta, "relations", ()):
                source_index = indices.get(id(relation.source))
                target_index = indices.get(id(relation.target))
                if source_index is None or target_index is None:
                    continue
                if add_shortcuts:
                    edges.append((
                        SYNTAX_RELATION_FORWARD_RELATION,
                        source_index, target_index, 1.0,
                    ))
                    edges.append((
                        SYNTAX_RELATION_BACKWARD_RELATION,
                        target_index, source_index, 1.0,
                    ))
                relation_index = append_node(f"grammar_relation:{relation.name}")
                edges.append(("grammar_source", source_index, relation_index, 1.0))
                edges.append(("grammar_target", target_index, relation_index, 1.0))
                relations.append((relation_index, relation.probability))

            index = append_node(f"syntax:{item.data}")
            indices[id(item)] = index
            edges.extend(("syntax_parent", child, index, 1.0) for child in children)
            if rule is not None:
                edges.append(("production_result", rule, index, 1.0))
            edges.extend(("grammar_relation", rel, index, weight) for rel, weight in relations)
            return index

        return visit(node), syntax_tokens

    add_code_relations = (
        fields["output_type"] == "code"
        or any(entry["type"] == "code" for entry in fields["context"])
    )

    source_token_streams: list[tuple[bytes, list[int], list[tuple[int, int]], list[int]]] = []

    def append_text(
        field: str, text: str, *, language: str | None = None,
        represented_by_logic: bool = False,
    ) -> tuple[list[int], list[int], list[tuple[int, str]]]:
        if represented_by_logic:
            trees = ()
        else:
            try:
                trees = syntax_trees(text, language=language)
            except ParseError as exc:
                raise ParseError(f"{field}: {exc}") from exc
        tokens = tokenizer.encode(text)
        first = len(labels)
        labels.extend(
            f"{ANSWER_TOKEN_PREFIX}{tokenizer.token_label(token)}"
            for token in tokens
        )
        spans: list[tuple[int, int]] = []
        offset = 0
        for token in tokens:
            size = len(tokenizer.pieces[token])
            spans.append((offset, offset + size))
            offset += size
        source_token_streams.append((
            text.encode("utf-8"),
            list(range(first, first + len(tokens))),
            spans,
            list(tokens),
        ))
        roots = []
        syntax_tokens: list[tuple[int, str]] = []
        for tree in trees:
            root, tokens_found = append_syntax(tree, add_shortcuts=add_code_relations)
            roots.append(root)
            syntax_tokens.extend(tokens_found)
        return list(range(first, first + len(tokens))), roots, syntax_tokens

    if complete_answer:
        _validate_answer(fields["question"], fields["answer"], code_hint=code_hint)
    context_tokens: list[int] = []
    context_syntax: list[int] = []
    context_syntax_tokens: list[tuple[int, str]] = []
    for entry in fields["context"]:
        kind = entry["type"]
        if kind == "exchange":
            labels.append("<HISTORY_QUESTION>")
            tokens, roots, syntax_tokens = append_text("history question", entry["question"])
            context_tokens.extend(tokens)
            context_syntax.extend(roots)
            context_syntax_tokens.extend(syntax_tokens)
            labels.append("<HISTORY_ANSWER>")
            tokens, roots, syntax_tokens = append_text("history answer", entry["answer"],
                        language=answer_language(entry["question"], entry["answer"]))
            context_tokens.extend(tokens)
            context_syntax.extend(roots)
            context_syntax_tokens.extend(syntax_tokens)
        elif kind in TOOL_CONTEXT_TYPES:
            labels.append(f"<CONTEXT_{kind.upper()}>")
            tokens, roots, syntax_tokens = append_text(f"context {kind}", entry["text"])
            context_tokens.extend(tokens)
            context_syntax.extend(roots)
            context_syntax_tokens.extend(syntax_tokens)
        else:
            labels.append(f"<CONTEXT_{kind.upper()}>")
            tokens, roots, syntax_tokens = append_text(
                f"context {kind}", entry["text"],
                language=None if kind == "text" else kind,
                represented_by_logic=logic is not None and kind == "text",
            )
            context_tokens.extend(tokens)
            context_syntax.extend(roots)
            context_syntax_tokens.extend(syntax_tokens)
    labels.append("<QUESTION>")
    question_tokens, question_syntax, question_syntax_tokens = append_text(
        "question", question, represented_by_logic=logic is not None,
    )
    candidate_nodes = ()
    candidate_target = -1
    if logic is not None:
        logic_labels, logic_edges, logic_root = logic
        offset = len(labels)
        labels.extend(logic_labels)
        edges.extend(
            (relation, offset + source, offset + target, weight)
            for relation, source, target, weight in logic_edges
        )
        question_syntax.append(offset + logic_root)
        candidate_nodes = tuple(offset + source for relation, source, _, _ in logic_edges
                                if relation == "logic_candidate")
        if candidate_nodes:
            options = logic_choice_options(question)
            answer = fields["answer"].strip()
            if answer in options:
                candidate_target = options.index(answer)
    physics_premises = []
    for entry in fields["context"]:
        if entry["type"] == "text":
            physics_premises.append(entry["text"])
        elif entry["type"] == "tool_reply":
            reply = parse_tool_reply(entry["text"])
            if reply.return_code == 0 and reply.stdout.strip():
                physics_premises.append(reply.stdout.strip())
    physics = physics_graph(physics_premises, question, tokenizer)
    if required_grammar == "physics" and physics is None:
        raise ParseError("required physics grammar did not parse the context and question")
    if physics is not None:
        physics_labels, physics_edges, physics_root = physics
        offset = len(labels)
        labels.extend(physics_labels)
        edges.extend(
            (relation, offset + source, offset + target, weight)
            for relation, source, target, weight in physics_edges
        )
        question_syntax.append(offset + physics_root)
    prose = None
    if logic is None and physics is None:
        prose_premises = []
        for entry in fields["context"]:
            if entry["type"] == "text":
                prose_premises.append(entry["text"])
            elif entry["type"] == "exchange":
                prose_premises.extend((entry["question"], entry["answer"]))
            elif entry["type"] == "tool_reply":
                reply = parse_tool_reply(entry["text"])
                if reply.return_code == 0 and reply.stdout.strip():
                    prose_premises.append(reply.stdout.strip())
        prose = prose_graph(prose_premises, question, tokenizer)
    if prose is not None:
        prose_labels, prose_edges, prose_root = prose
        offset = len(labels)
        labels.extend(prose_labels)
        edges.extend(
            (relation, offset + source, offset + target, weight)
            for relation, source, target, weight in prose_edges
        )
        question_syntax.append(offset + prose_root)
    source_identifiers: list[tuple[bytes, int, list[int], dict[int, int], list[int]]] = []
    for source_bytes, source_nodes, source_spans, source_tokens in source_token_streams:
        start_to_index = {start: index for index, (start, _end) in enumerate(source_spans)}
        for match in re.finditer(rb"[A-Za-z_][A-Za-z0-9_]*", source_bytes):
            source_identifiers.append((
                match.group(0), match.start(), source_nodes, start_to_index,
                source_tokens,
            ))
    labels.append("<ANSWER>")
    boundary = len(labels) - 1
    output_type_node = len(labels)
    labels.append(f"<OUTPUT_{fields['output_type'].upper()}>")
    targets = []
    visible_tokens: list[int] = []

    def prediction_slot() -> int:
        target = len(labels)
        targets.append(target)
        for offset, source_node in enumerate(reversed(visible_tokens[-ANSWER_HISTORY_WIDTH:]), 1):
            edges.append((ANSWER_HISTORY_RELATION, source_node, target, float(offset)))
        return target

    pending: list[int] = []
    syntax_roots: list[int] = []
    answer_syntax_tokens: list[int] = []
    visible_bytes = b""
    identifier_suffix = re.compile(rb"[A-Za-z_][A-Za-z0-9_]*$")
    language = code_hint or answer_language(fields["question"], "")
    frontier = OutputFrontier(language)
    frontier_sources: list[int] = []
    line_break_node = boundary
    pending_piece: bytes | None = None
    pending_node = boundary

    def advance_frontier() -> None:
        # The scanner sees exactly the text visible to the next prediction,
        # so training (gold prefix) and inference (generated prefix) derive
        # identical frontier state from identical inputs.
        nonlocal pending_piece, pending_node, line_break_node
        if pending_piece is None:
            return
        frontier.set_language(language)
        frontier.feed_bytes(pending_piece)
        del frontier_sources[len(frontier.stack):]
        frontier_sources.extend(
            pending_node for _ in range(len(frontier.stack) - len(frontier_sources))
        )
        if b"\n" in pending_piece:
            line_break_node = pending_node
        pending_piece = None

    def add_frontier_edges(target: int) -> None:
        depth = len(frontier.stack)
        # Payload 1 is the innermost open entry; outer entries scale down so
        # the innermost construct dominates the message it contributes.
        for index, (kind, source) in enumerate(zip(frontier.stack, frontier_sources)):
            edges.append((f"frontier_{kind}", source, target, 1.0 / (depth - index)))
        if frontier.tracks_indent:
            edges.append((
                "frontier_indent", line_break_node, target, 1.0 / (1 + frontier.indent_level),
            ))

    tokens = tokenizer.encode(fields["answer"]) if answer_tokens is None else answer_tokens
    if target_weights is None or target_categories is None:
        if answer_tokens is None:
            target_weights, target_categories = _answer_target_metadata(fields["answer"], tokenizer)
        else:
            target_weights = [TOOL_CONTENT_WEIGHT] * (len(tokens) + 1)
            target_categories = ["answer"] * (len(tokens) + 1)
    if len(target_weights) != len(tokens) + 1 or len(target_categories) != len(tokens) + 1:
        raise ValueError("target metadata must include every answer token and the end target")
    for position, token in enumerate(tokens):
        label = f"{ANSWER_TOKEN_PREFIX}{tokenizer.token_label(token)}"
        piece = tokenizer.pieces[token]
        advance_frontier()
        target = prediction_slot()
        add_frontier_edges(target)
        edges.extend(("answer_syntax", root, target, 1.0) for root in syntax_roots)
        edges.extend(
            (ANSWER_SYNTAX_TOKEN_RELATION, node, target, 1.0)
            for node in answer_syntax_tokens
        )
        if add_code_relations:
            prefix_match = identifier_suffix.search(visible_bytes)
            if prefix_match is not None:
                prefix = prefix_match.group(0)
                candidates: dict[int, list[int]] = defaultdict(list)
                for identifier, start, source_nodes, start_to_index, source_tokens in source_identifiers:
                    if len(identifier) <= len(prefix) or not identifier.startswith(prefix):
                        continue
                    next_index = start_to_index.get(start + len(prefix))
                    if next_index is None:
                        continue
                    source_node = source_nodes[next_index]
                    candidates[source_node].append(source_tokens[next_index])
                candidate_tokens = {
                    token for tokens_found in candidates.values() for token in tokens_found
                }
                if len(candidate_tokens) == 1:
                    source_node = next(iter(candidates))
                    edges.append((SYMBOL_COPY_RELATION, source_node, target, 1.0))
        labels.extend((label, label))
        visible_tokens.append(target + 1)
        pending.append(token)
        pending_piece = piece
        pending_node = target + 1
        visible_bytes += piece
        # Parse only text already visible to the next prediction. The
        # bounded fragments keep graph size linear in answer length.
        unit_ended = b"\n" in piece or piece in {b".", b"!", b"?", b";", b"}"} or len(pending) >= 16
        if unit_ended or (position < 8 and not piece.isspace()):
            try:
                fragment = tokenizer.decode(pending)
            except UnicodeDecodeError:
                if unit_ended and len(pending) > 19:
                    pending.clear()
                continue
            language = code_hint or code_language(fragment) or language
            try:
                trees = syntax_trees(fragment, language=language)
            except ParseError:
                # This view is a prefix or window of an answer. Keep the
                # last confirmed syntax until another fragment parses.
                pass
            else:
                parsed = [append_syntax(tree) for tree in trees]
                syntax_roots = [root for root, _ in parsed]
                answer_syntax_tokens = [
                    node for _, tokens_found in parsed
                    for node, _ in tokens_found
                ]
            if unit_ended:
                pending.clear()
    advance_frontier()
    end_target = prediction_slot()
    add_frontier_edges(end_target)
    edges.extend(("answer_syntax", root, end_target, 1.0) for root in syntax_roots)
    edges.extend(
        (ANSWER_SYNTAX_TOKEN_RELATION, node, end_target, 1.0)
        for node in answer_syntax_tokens
    )
    labels.append(ANSWER_END)

    # Every prediction slot comes before its visible token. Answer edges flow
    # forward, while the independent input-only logic subgraph can contain cycles.
    edges.extend(("next_sibling", index, index + 1, 1.0) for index in range(len(labels) - 1))
    # Keep the boundary summary, but also connect the source material directly
    # to every prediction.  Requiring a question token to travel through the
    # single boundary node makes exact copying (especially calculator operands)
    # needlessly lossy as an answer grows.
    input_targets = (boundary, *targets)
    edges.extend((OUTPUT_TYPE_INPUT_RELATION, output_type_node, target, 1.0)
                 for target in input_targets)
    # Only the byte-token nodes carry copy edges, and their payload is the
    # token's one-based position on a single per-record number line. Parse
    # nodes duplicate the same characters at unrelated node indices, and both
    # fields restarting at 1 made their rotations alias onto each other. The
    # answer history already owns 1..ANSWER_HISTORY_WIDTH, so the question
    # tokens continue after it and the context tokens continue after those.
    question_base = ANSWER_HISTORY_WIDTH
    context_base = question_base + len(question_tokens)
    edges.extend(
        (QUESTION_INPUT_RELATION, index, target, float(question_base + offset))
        for offset, index in enumerate(question_tokens, 1)
        for target in input_targets
    )
    edges.extend(
        (CONTEXT_INPUT_RELATION, index, target, float(context_base + offset))
        for offset, index in enumerate(context_tokens, 1)
        for target in input_targets
    )
    edges.extend(
        (QUESTION_SYNTAX_RELATION, root, target, 1.0)
        for root in question_syntax
        for target in input_targets
    )
    edges.extend(
        (CONTEXT_SYNTAX_RELATION, root, target, 1.0)
        for root in context_syntax
        for target in input_targets
    )
    if add_code_relations:
        edges.extend(
            (QUESTION_SYNTAX_TOKEN_RELATION, node, target, 1.0)
            for node, _ in question_syntax_tokens
            for target in input_targets
        )
        edges.extend(
            (CONTEXT_SYNTAX_TOKEN_RELATION, node, target, 1.0)
            for node, _ in context_syntax_tokens
            for target in input_targets
        )
        symbols: dict[str, list[int]] = defaultdict(list)

        def add_symbol(node: int, text: str) -> None:
            normalized = text.strip()
            if _CODE_SYMBOL.fullmatch(normalized):
                symbols[normalized.casefold()].append(node)

        for node, text in (*context_syntax_tokens, *question_syntax_tokens):
            add_symbol(node, text)
        for node in (*context_tokens, *question_tokens):
            label = labels[node]
            if not label.startswith(ANSWER_TOKEN_PREFIX):
                continue
            token = tokenizer.token_id(label.removeprefix(ANSWER_TOKEN_PREFIX))
            try:
                add_symbol(node, tokenizer.pieces[token].decode("utf-8"))
            except UnicodeDecodeError:
                continue
        for occurrences in symbols.values():
            for index, first_node in enumerate(occurrences):
                for second_node in occurrences[index + 1:]:
                    edges.append((SAME_SYMBOL_RELATION, first_node, second_node, 1.0))
                    edges.append((SAME_SYMBOL_RELATION, second_node, first_node, 1.0))
        for left_node, right_node in zip(question_tokens, question_tokens[1:]):
            edges.append((QUESTION_SEQUENCE_FORWARD_RELATION, left_node, right_node, 1.0))
            edges.append((QUESTION_SEQUENCE_BACKWARD_RELATION, right_node, left_node, 1.0))
        for left_node, right_node in zip(context_tokens, context_tokens[1:]):
            edges.append((CONTEXT_SEQUENCE_FORWARD_RELATION, left_node, right_node, 1.0))
            edges.append((CONTEXT_SEQUENCE_BACKWARD_RELATION, right_node, left_node, 1.0))
    edges.extend(("answer_input", boundary, index, 1.0) for index in targets)
    # Diagnostics aggregate target losses by node kind and by the relations
    # reaching each node, so derive them from the graph instead of constants.
    incoming: list[list[str]] = [[] for _ in labels]
    for name, _source, target, _weight in edges:
        bucket = incoming[target]
        if name not in bucket:
            bucket.append(name)
    parent_rules = tuple(label.split(":", 1)[0] if ":" in label else label for label in labels)
    return ParsedGraph(
        source, fields["epoch"], tuple(labels), parent_rules,
        tuple(tuple(relation) for relation in incoming),
        tuple(edges), tuple(targets),
        tuple(target_weights), tuple(target_categories),
        candidate_nodes, candidate_target,
    )


def _validate_answer(question: str, answer: str, *, code_hint: str | None = None) -> None:
    try:
        syntax_trees(answer, language=code_hint or answer_language(question, answer))
    except ParseError as exc:
        raise ParseError(f"answer: {exc}") from exc


@dataclass(frozen=True)
class CompletionExample:
    source: str
    context: list[ContextEntry]
    question: str
    answer: str
    output_type: str
    epoch: int
    required_grammar: str = "general"
    code_hint: str | None = None

    def graphs(self, tokenizer: ByteBPE) -> list[ParsedGraph]:
        window_language = "cpp" if self.code_hint == "cpp_bnf" else self.code_hint
        tokens = tokenizer.encode(self.answer)
        weights, categories = _answer_target_metadata(self.answer, tokenizer)
        record = _qa_jsonl_record(
            self.context, self.question, self.answer, self.epoch, self.output_type,
        )
        try:
            return [
                _text_answer_graph(
                    self.source, record, complete_answer=False, code_hint=window_language,
                    tokenizer=tokenizer, answer_tokens=tokens[start:start + TEXT_COMPLETION_WINDOW],
                    target_weights=[
                        *weights[:-1][start:start + TEXT_COMPLETION_WINDOW], weights[-1],
                    ],
                    target_categories=[
                        *categories[:-1][start:start + TEXT_COMPLETION_WINDOW], categories[-1],
                    ],
                    required_grammar=self.required_grammar,
                )
                for start in range(0, len(tokens), TEXT_COMPLETION_WINDOW)
            ]
        except ParseError as exc:
            raise ParseError(f"{self.source}: {exc}") from exc


def _qa_example_groups(
    paths: list[Path], *, show_progress: bool = False,
    required_grammars: dict[Path, str] | None = None,
) -> list[list[CompletionExample]]:
    groups: dict[tuple[str, str], list[CompletionExample]] = {}
    for path in paths:
        lines = path.read_text(encoding="utf-8").splitlines()
        records = _preprocessing_progress(lines, f"Validating {path.name}") if show_progress else iter(lines)
        for line_number, line in enumerate(records, 1):
            if not line.strip():
                continue
            source = f"{path}:{line_number}"
            try:
                record = _parse_qa_record(line)
                context = record["context"]
                question, answer = record["question"], record["answer"]
                if not answer.strip():
                    raise ValueError("training answer must be nonempty")
                base_context = [
                    entry for entry in context if entry["type"] not in TOOL_CONTEXT_TYPES
                ]
                if not base_context:
                    key = ("question", question)
                elif all(entry["type"] in HISTORY_CONTEXT_TYPES for entry in base_context):
                    first = base_context[0]
                    key = ("question", first.get("question") or first["text"])
                else:
                    key = ("context", json.dumps(base_context, sort_keys=True))
                _validate_answer(question, answer)
                groups.setdefault(key, []).append(
                    CompletionExample(
                        source, context, question, answer, record["output_type"], record["epoch"],
                        (required_grammars or {}).get(path.resolve(), "general"),
                    )
                )
            except ValueError as exc:
                raise ValueError(f"{source}: {exc}") from exc
    return list(groups.values())


def _generated_example_groups(
    generator: EpochGenerator, epoch: int, seed: int,
) -> list[list[CompletionExample]]:
    module = EPOCH_GENERATORS[generator.name]
    records = module.random_records(
        seed * 100003 + epoch, generator.variants,
    )
    groups: list[list[CompletionExample]] = []
    for index, record in enumerate(records, 1):
        source = f"generated:{generator.name}:{epoch}:{index}"
        line = json.dumps(record, separators=(",", ":"))
        fields = _parse_qa_record(line)
        context, question, answer = fields["context"], fields["question"], fields["answer"]
        _validate_answer(question, answer)
        groups.append([CompletionExample(
            source, context, question, answer, fields["output_type"],
            -1, generator.grammar,
        )])
    return groups


def _qa_training_groups(paths: list[Path]) -> list[list[ParsedGraph]]:
    return [
        [graph for example in group for graph in example.graphs(BYTE_TOKENIZER)]
        for group in _qa_example_groups(paths)
    ]

@dataclass(frozen=True)
class InputFile:
    path: Path


@dataclass(frozen=True)
class TensorGraph:
    source: str
    epoch: int
    node_ids: Tensor
    labels: tuple[str, ...]
    edge_index_by_relation: dict[int, Tensor]
    edge_weight_by_relation: dict[int, Tensor]
    parent_rules: tuple[str, ...]
    incident_relations: tuple[tuple[str, ...], ...]
    target_nodes: tuple[int, ...] = ()
    target_weights: tuple[float, ...] = ()
    target_categories: tuple[str, ...] = ()
    candidate_nodes: tuple[int, ...] = ()
    candidate_target: int = -1




def _input_files(
    inputs: list[Path],
    skip_unreadable: bool = False,
    omitted_log: TextIO | None = None,
    *,
    excluded_dirs: tuple[Path, ...] = (),
    extensions: frozenset[str] = frozenset(),
) -> list[InputFile]:
    files: set[Path] = set()
    skipped_dirs: set[Path] = set()

    def excluded(path: Path) -> bool:
        resolved = path.resolve()
        for directory in excluded_dirs:
            if resolved.is_relative_to(directory):
                skipped_dirs.add(directory)
                return True
        return False

    for input_path in inputs:
        if input_path.is_file():
            if not excluded(input_path):
                files.add(input_path.resolve())
        elif input_path.is_dir():
            if excluded(input_path):
                continue
            for root, dirs, names in os.walk(input_path):
                directory = Path(root)
                dirs[:] = [name for name in dirs if not name.startswith(".") and not excluded(directory / name)]
                for name in names:
                    path = directory / name
                    if not name.startswith(".") and path.is_file() and not excluded(path):
                        files.add(path.resolve())
        else:
            raise FileNotFoundError(f"data path does not exist: {input_path}")

    for path in sorted(skipped_dirs):
        print(f"Skipping excluded directory: {path}", file=sys.stderr)
        if omitted_log is not None:
            print(f"excluded directory: {path}", file=omitted_log)
    if extensions:
        unsupported = sorted(path for path in files if path.suffix.lower() not in extensions)
        for path in unsupported:
            print(f"Skipping unsupported extension: {path}", file=sys.stderr)
            if omitted_log is not None:
                print(f"unsupported extension: {path}", file=omitted_log)
        files.difference_update(unsupported)

    if not files:
        raise ValueError("the data paths contain no files")

    sources: list[InputFile] = []
    for path in sorted(files):
        try:
            content = path.read_bytes()
            text = content.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
        except UnicodeDecodeError as exc:
            if not skip_unreadable:
                raise ValueError(f"data file is not UTF-8: {path}") from exc
            message = f"skipping non-UTF-8 data file: {path}"
            print(message, file=sys.stderr)
            if omitted_log is not None:
                print(message, file=omitted_log)
            continue
        if not text.strip():
            if omitted_log is not None:
                print(f"empty data file: {path}", file=omitted_log)
            continue
        if path.suffix.lower() != ".jsonl":
            raise ValueError(f"training data must be JSONL QA: {path}")
        sources.append(InputFile(path))
    return sources


def _split_graphs(
    graphs: list[Sample],
    validation_fraction: float,
    seed: int,
) -> tuple[list[Sample], list[Sample]]:
    indices = list(range(len(graphs)))
    random.Random(seed).shuffle(indices)
    validation_count = max(1, round(len(indices) * validation_fraction))
    validation_count = min(validation_count, len(indices) - 1)
    validation_indices = set(indices[:validation_count])
    train = [graph for index, graph in enumerate(graphs) if index not in validation_indices]
    validation = [graph for index, graph in enumerate(graphs) if index in validation_indices]
    return train, validation


def _answer_tokens(
    groups: Sequence[Sequence[CompletionExample]], tokenizer: ByteBPE,
) -> set[int]:
    return {
        token
        for group in groups
        for example in group
        for token in tokenizer.encode(example.answer)
    }


def _relocate_uncovered_random_validation_groups(
    train_groups: list[list[CompletionExample]],
    validation_groups: list[list[CompletionExample]],
    tokenizer: ByteBPE,
    known_tokens: Sequence[int],
) -> list[list[CompletionExample]]:
    """Keep random validation groups only when their tokens are trained.

    A shuffled holdout can single out a token class that never appears in
    training. Those groups move to training so every validation target has
    training signal; explicit validation sources are still checked strictly.
    """
    trained = set(known_tokens) | _answer_tokens(train_groups, tokenizer)
    kept: list[list[CompletionExample]] = []
    for group in validation_groups:
        tokens = _answer_tokens([group], tokenizer)
        if tokens - trained:
            train_groups.append(group)
            trained.update(tokens)
        else:
            kept.append(group)
    return kept


def _validate_validation_answer_vocabulary(
    train_groups: list[list[CompletionExample]],
    validation_groups: list[list[CompletionExample]],
    tokenizer: ByteBPE,
    known_tokens: Sequence[int] = (),
) -> None:
    """Require every validation target token to occur in a training answer."""
    training_tokens = set(known_tokens) | _answer_tokens(train_groups, tokenizer)
    missing: dict[int, list[str]] = defaultdict(list)
    for group in validation_groups:
        for example in group:
            for token in tokenizer.encode(example.answer):
                if token not in training_tokens and len(missing[token]) < 3:
                    missing[token].append(example.source)
    if not missing:
        return
    details = []
    for token, sources in sorted(missing.items()):
        piece = tokenizer.pieces[token].decode("utf-8", errors="backslashreplace")
        details.append(
            f"{tokenizer.token_label(token)}={piece!r} at {', '.join(sources)}"
        )
    raise ParseValueError(
        "validation answer tokens must also occur in training answers; missing:\n"
        + "\n".join(f"- {detail}" for detail in details)
    )


def _tensorize_graphs(
    graphs: list[ParsedGraph],
    label_to_id: dict[str, int],
    relation_to_id: dict[str, int],
) -> list[TensorGraph]:
    result: list[TensorGraph] = []
    unknown_relation_id = relation_to_id[UNKNOWN_RELATION]
    for graph in graphs:
        edges_by_relation: dict[int, list[tuple[int, int]]] = defaultdict(list)
        weights_by_relation: dict[int, list[float]] = defaultdict(list)
        for name, source, target, weight in graph.edges:
            relation_id = relation_to_id.get(name, unknown_relation_id)
            edges_by_relation[relation_id].append((source, target))
            weights_by_relation[relation_id].append(weight)

        edge_index_by_relation: dict[int, Tensor] = {}
        edge_weight_by_relation: dict[int, Tensor] = {}
        for relation_id, pairs in edges_by_relation.items():
            edge_index_by_relation[relation_id] = torch.tensor(
                pairs,
                dtype=torch.long,
            ).t().contiguous()
            edge_weight_by_relation[relation_id] = torch.tensor(
                weights_by_relation[relation_id],
                dtype=torch.float32,
            )

        result.append(
            TensorGraph(
                graph.source,
                graph.epoch,
                torch.tensor(
                    [label_to_id.get(label, label_to_id[UNKNOWN_LABEL]) for label in graph.labels],
                    dtype=torch.long,
                ),
                graph.labels,
                edge_index_by_relation,
                edge_weight_by_relation,
                graph.parent_rules,
                graph.incident_relations,
                graph.target_nodes,
                graph.target_weights,
                graph.target_categories,
                graph.candidate_nodes,
                graph.candidate_target,
            )
        )
    return result


def _move_graph(
    graph: TensorGraph,
    device: torch.device,
) -> tuple[Tensor, dict[int, Tensor], dict[int, Tensor]]:
    return (
        graph.node_ids.to(device),
        {key: value.to(device) for key, value in graph.edge_index_by_relation.items()},
        {key: value.to(device) for key, value in graph.edge_weight_by_relation.items()},
    )




def _move_batch(
    graphs: list[TensorGraph], device: torch.device,
) -> tuple[Tensor, dict[int, Tensor], dict[int, Tensor], Tensor]:
    if len(graphs) == 1:
        graph = graphs[0]
        return (*_move_graph(graph, device), torch.tensor(graph.target_nodes, dtype=torch.long, device=device))

    indices: dict[int, list[Tensor]] = defaultdict(list)
    weights: dict[int, list[Tensor]] = defaultdict(list)
    targets = []
    offset = 0
    for graph in graphs:
        targets.extend(offset + node for node in graph.target_nodes)
        for relation, edge_index in graph.edge_index_by_relation.items():
            indices[relation].append(edge_index + offset)
            weights[relation].append(graph.edge_weight_by_relation[relation])
        offset += graph.node_ids.numel()
    return (
        torch.cat([graph.node_ids for graph in graphs]).to(device),
        {relation: torch.cat(parts, dim=1).to(device) for relation, parts in indices.items()},
        {relation: torch.cat(parts).to(device) for relation, parts in weights.items()},
        torch.tensor(targets, dtype=torch.long, device=device),
    )


def _candidate_loss(
    scores: Tensor, labels: Tensor, objective: str,
) -> Tensor:
    if objective == "cross_entropy":
        return F.cross_entropy(
            scores.float(), labels, ignore_index=-1, reduction="sum",
        )
    if objective != "grpo":
        raise ValueError(f"unknown candidate objective: {objective}")
    valid = labels.ge(0)
    if not valid.any():
        return scores.float().sum() * 0.0
    valid_scores = scores[valid].float()
    valid_labels = labels[valid]
    candidate_ids = torch.arange(valid_scores.shape[1], device=scores.device)
    rewards = (candidate_ids.unsqueeze(0) == valid_labels.unsqueeze(1)).to(valid_scores.dtype)
    advantages = rewards - rewards.mean(dim=1, keepdim=True)
    std = rewards.std(dim=1, keepdim=True, unbiased=False)
    advantages = torch.where(
        std > 0, advantages / std.clamp_min(1e-8), torch.zeros_like(advantages),
    )
    log_probs = F.log_softmax(valid_scores, dim=-1)
    return -(advantages * log_probs).sum()


def _decode_qa(
    model: RelationalGraphPredictor, features: Tensor, masked: Tensor,
    graphs: Sequence[TensorGraph], *, last_only: bool = False,
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    if model.answer_projection is None:
        return model.output_projection(features[masked]), None, None
    candidates, slots, groups, labels = [], [], [], []
    node_offset = slot_offset = 0
    for graph in graphs:
        slot_count = 1 if last_only else len(graph.target_nodes)
        if graph.candidate_nodes:
            groups.extend([len(candidates)] * slot_count)
            slots.extend(range(slot_offset, slot_offset + slot_count))
            candidates.append([node + node_offset for node in graph.candidate_nodes])
            labels.append(graph.candidate_target)
        node_offset += graph.node_ids.numel()
        slot_offset += slot_count
    if not candidates:
        return model.output_projection(features[masked]), None, None
    device = features.device
    logits, scores = model.decode_answers(
        features, masked, torch.tensor(candidates, device=device),
        torch.tensor(slots, device=device), torch.tensor(groups, device=device),
    )
    return logits, scores, torch.tensor(labels, device=device)


def _evaluate(
    model: RelationalGraphPredictor,
    graphs: list[tuple[str, TensorGraph]],
    mask_id: int,
    device: torch.device,
    unknown_id: int,
    candidate_objective: str,
    mixed_precision: bool = False,
) -> tuple[float, float, dict[str, Any]]:
    model.eval()
    loss_sum = 0.0
    loss_weight_sum = 0.0
    correct = 0
    target_count = 0
    workload_totals = {name: [0.0, 0.0, 0, 0] for name in WORKLOADS}
    category_totals: dict[str, list[float | int]] = defaultdict(lambda: [0.0, 0.0, 0, 0])
    vocabulary_totals: dict[str, list[float | int]] = defaultdict(lambda: [0.0, 0])
    parent_totals: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    relation_totals: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    high_loss_nodes: list[dict[str, Any]] = []
    candidate_count = candidate_correct = 0
    candidate_loss = 0.0
    candidate_cross_entropy = 0.0

    with torch.no_grad():
        for workload, graph in graphs:
            node_ids, edge_index, edge_weights = _move_graph(graph, device)
            masked = torch.tensor(graph.target_nodes, dtype=torch.long, device=device)
            inputs = node_ids.clone()
            inputs[masked] = mask_id
            with torch.autocast(device.type, dtype=torch.float16, enabled=mixed_precision):
                features = model.encode(inputs, edge_index, edge_weights)
                logits, scores, labels = _decode_qa(model, features, masked, [graph])
            if scores is not None and graph.candidate_target >= 0:
                candidate_count += 1
                candidate_correct += int(scores.argmax(dim=-1).eq(labels).sum())
                candidate_loss += _candidate_loss(scores, labels, candidate_objective).item()
                candidate_cross_entropy += F.cross_entropy(scores.float(), labels).item()
            logits = logits.float()
            targets = node_ids[masked]
            losses = F.cross_entropy(logits, targets, reduction="none")
            predictions = logits.argmax(dim=-1)
            target_weights = torch.tensor(graph.target_weights, device=device)
            graph_loss = (losses * target_weights).sum().item()
            graph_weight = target_weights.sum().item()
            graph_correct = (predictions == targets).sum().item()
            count = targets.numel()
            loss_sum += graph_loss
            loss_weight_sum += graph_weight
            correct += graph_correct
            target_count += count
            totals = workload_totals[workload]
            totals[0] += graph_loss
            totals[1] += graph_weight
            totals[2] += count
            totals[3] += graph_correct

            for node_index, target_id, loss, weight, category, is_correct in zip(
                graph.target_nodes, graph.node_ids[list(graph.target_nodes)].tolist(),
                losses.cpu().tolist(), graph.target_weights, graph.target_categories,
                (predictions == targets).cpu().tolist(), strict=True,
            ):
                category_total = category_totals[category]
                category_total[0] += loss * weight
                category_total[1] += weight
                category_total[2] += 1
                category_total[3] += int(is_correct)
                coverage = "out_of_vocabulary" if target_id == unknown_id else "in_vocabulary"
                vocabulary_totals[coverage][0] += loss
                vocabulary_totals[coverage][1] += 1
                parent = graph.parent_rules[node_index]
                parent_totals[parent][0] += loss
                parent_totals[parent][1] += 1
                incident = graph.incident_relations[node_index]
                for relation in incident:
                    relation_totals[relation][0] += loss
                    relation_totals[relation][1] += 1
                high_loss_nodes.append(
                    {
                        "source": graph.source,
                        "node": graph.labels[node_index],
                        "parent_rule": parent,
                        "relations": list(incident),
                        "loss": loss,
                        "loss_weight": weight,
                        "category": category,
                    }
                )

    if target_count == 0:
        raise ValueError("validation set contains no nodes to evaluate")
    high_loss_nodes.sort(key=lambda item: item["loss"], reverse=True)

    def summarize(groups: dict[str, list[float]]) -> dict[str, dict[str, float | int]]:
        return {
            name: {"count": int(values[1]), "mean_loss": values[0] / values[1]}
            for name, values in sorted(groups.items())
        }

    diagnostics = {
        "candidate_readout": {
            "count": candidate_count,
            "objective": candidate_objective,
            "accuracy": candidate_correct / candidate_count if candidate_count else None,
            "loss": candidate_loss / candidate_count if candidate_count else None,
            "cross_entropy": candidate_cross_entropy / candidate_count if candidate_count else None,
        },
        "by_workload": {
            name: {
                "loss": total / weight if weight else None,
                "targets": count,
                "accuracy": correct / count if count else None,
            }
            for name, (total, weight, count, correct) in workload_totals.items()
        },
        "by_target_category": {
            name: {
                "count": count,
                "loss_weight": weight,
                "loss": total / weight,
                "accuracy": category_correct / count,
            }
            for name, (total, weight, count, category_correct) in sorted(category_totals.items())
        },
        "by_target_vocabulary": {
            name: {"count": count, "mean_loss": total / count}
            for name, (total, count) in vocabulary_totals.items()
        },
        "by_parent_rule": summarize(parent_totals),
        "by_relation": summarize(relation_totals),
        "highest_loss_nodes": high_loss_nodes[:20],
    }
    return loss_sum / loss_weight_sum, correct / target_count, diagnostics


def _positive_int(value: str) -> int:
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def _probability(value: str) -> float:
    result = float(value)
    if not 0.0 < result < 1.0:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return result


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a relational graph model to complete JSONL answers."
    )
    parser.add_argument("--config", type=Path, help="JSON file overriding the default training configuration")
    parser.add_argument("--resume", action="store_true", help="continue from the latest training snapshot")
    parser.add_argument("--epochs", type=_positive_int)
    parser.add_argument("--hidden-dim", type=_positive_int)
    parser.add_argument("--layers", type=_positive_int)
    parser.add_argument("--relation-bases", type=_positive_int)
    parser.add_argument("--batch-size", type=_positive_int)
    parser.add_argument("--checkpoint-interval-seconds", type=_positive_int)
    parser.add_argument("--dropout", type=float)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--validation-fraction", type=_probability, default=0.2)
    parser.add_argument("--min-improvement", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--check-data",
        action="store_true",
        help="parse and count usable QA groups without training",
    )
    args = parser.parse_args()
    if args.resume and args.check_data:
        parser.error("--resume and --check-data are mutually exclusive")
    project_dir = Path(__file__).resolve().parent
    default_config = project_dir / "configs" / "train-config.json"
    config = {}
    for config_path in (default_config, args.config):
        if config_path is None:
            continue
        try:
            values = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            parser.error(f"could not read {config_path}: {exc}")
        if not isinstance(values, dict):
            parser.error(f"{config_path} must contain a JSON object")
        config.update(values)
    config_path = args.config or default_config
    device = config.get("device")
    if device not in ("auto", "cpu", "cuda"):
        parser.error(f"{config_path}: device must be auto, cpu, or cuda")
    args.device = device
    precision = config["precision"]
    if precision not in ("float32", "float16"):
        parser.error(f"{config_path}: precision must be float32 or float16")
    args.precision = precision
    skip_unparseable = config.get("skip_unparseable")
    if not isinstance(skip_unparseable, bool):
        parser.error(f"{config_path}: skip_unparseable must be a boolean")
    args.skip_unparseable = skip_unparseable
    patience = config["patience"]
    if patience is not None and (type(patience) is not int or patience <= 0):
        parser.error(f"{config_path}: patience must be null or a positive integer")
    args.patience = patience
    args.candidate_loss_weight = config["candidate_loss_weight"]
    if (
        type(args.candidate_loss_weight) not in (int, float)
        or not math.isfinite(args.candidate_loss_weight)
        or args.candidate_loss_weight < 0
    ):
        parser.error(f"{config_path}: candidate_loss_weight must be a finite nonnegative number")
    args.candidate_objective = config.get("candidate_objective")
    if args.candidate_objective not in CANDIDATE_OBJECTIVES:
        parser.error(
            f"{config_path}: candidate_objective must be one of "
            + ", ".join(CANDIDATE_OBJECTIVES)
        )
    if args.candidate_objective == "grpo" and not args.candidate_loss_weight:
        parser.error(
            f"{config_path}: candidate_objective grpo requires a positive candidate_loss_weight"
        )
    args.checkpoint_activations_to_cpu = config["checkpoint_activations_to_cpu"]
    if type(args.checkpoint_activations_to_cpu) is not bool:
        parser.error(f"{config_path}: checkpoint_activations_to_cpu must be a boolean")
    learning_rate = config.get("learning_rate")
    if (
        type(learning_rate) not in (int, float)
        or not math.isfinite(learning_rate)
        or learning_rate <= 0
    ):
        parser.error(f"{config_path}: learning_rate must be a finite positive number")
    if args.learning_rate is None:
        args.learning_rate = float(learning_rate)
    dropout = config.get("dropout")
    if (
        type(dropout) not in (int, float)
        or not math.isfinite(dropout)
        or not 0.0 <= dropout < 1.0
    ):
        parser.error(f"{config_path}: dropout must be a finite number in [0, 1)")
    if args.dropout is None:
        args.dropout = float(dropout)
    elif not math.isfinite(args.dropout) or not 0.0 <= args.dropout < 1.0:
        parser.error("--dropout must be a finite number in [0, 1)")
    for key in ("layers", "relation_bases", "hidden_dim", "epochs", "checkpoint_interval_seconds", "batch_size"):
        value = config.get(key)
        if type(value) is not int or value <= 0:
            parser.error(f"{config_path}: {key} must be a positive integer")
        if getattr(args, key) is None:
            setattr(args, key, value)
    excluded_dirs = config.get("excluded_dirs", [])
    if not isinstance(excluded_dirs, list) or any(
        not isinstance(path, str) or not path.strip() for path in excluded_dirs
    ):
        parser.error(f"{config_path}: excluded_dirs must be a list of directory paths")
    args.excluded_dirs = tuple((project_dir / path).resolve() for path in excluded_dirs)
    data = config.get("data")
    if not isinstance(data, list) or not data or any(
        not isinstance(source, dict)
        or source.keys() != {"path", "priority", "split", "grammar"}
        or not isinstance(source["path"], str)
        or not source["path"].strip()
        or type(source["priority"]) is not int
        or source["split"] not in {"random", "train", "validation"}
        or source["grammar"] not in {"general", "logic", "physics"}
        for source in data
    ):
        parser.error(
            f"{config_path}: data must be a non-empty list of path/priority/split/grammar objects"
        )
    args.data = [project_dir / source["path"] for source in data]
    args.data_settings = tuple(
        ((project_dir / source["path"]).resolve(), source["priority"], source["split"], source["grammar"])
        for source in data
    )
    generators = config.get("epoch_generators", [])
    if not isinstance(generators, list) or any(
        not isinstance(source, dict)
        or source.keys() != {"name", "priority", "grammar", "variants"}
        or source["name"] not in EPOCH_GENERATORS
        or type(source["priority"]) is not int
        or source["grammar"] not in {"general", "logic", "physics"}
        or type(source["variants"]) is not int
        or source["variants"] <= 0
        for source in generators
    ):
        parser.error(
            f"{config_path}: epoch_generators must be a list of "
            "name/priority/grammar/variants objects"
        )
    args.epoch_generators = tuple(
        EpochGenerator(
            source["name"], source["priority"], source["grammar"], source["variants"],
        )
        for source in generators
    )
    extensions = config.get("data_extensions", [])
    if not isinstance(extensions, list) or any(
        not isinstance(suffix, str) or len(suffix) < 2 or not suffix.startswith(".")
        for suffix in extensions
    ):
        parser.error(f"{config_path}: data_extensions must be a list of suffixes starting with a dot")
    args.data_extensions = frozenset(extensions)
    output = config.get("output")
    if not isinstance(output, str) or not output.strip():
        parser.error(f"{config_path}: output must be a checkpoint path")
    args.output = project_dir / output
    base_checkpoint = config.get("base_checkpoint")
    if base_checkpoint is not None and (
        not isinstance(base_checkpoint, str) or not base_checkpoint.strip()
    ):
        parser.error(f"{config_path}: base_checkpoint must be a checkpoint path or null")
    args.base_checkpoint = project_dir / base_checkpoint if base_checkpoint is not None else None
    omitted_log = config.get("omitted_log")
    if omitted_log is not None and (not isinstance(omitted_log, str) or not omitted_log.strip()):
        parser.error(f"{config_path}: omitted_log must be a file path or null")
    args.omitted_log = project_dir / omitted_log if omitted_log is not None else None
    if args.omitted_log is not None and args.omitted_log.resolve() == args.output.resolve():
        parser.error(f"{config_path}: output and omitted_log must be different files")
    return args


def main() -> None:
    args = _arguments()
    take_fallback_warnings()
    parser_warnings: list[dict[str, str]] = []

    def drain_parser_warnings(context: str) -> None:
        for warning in take_fallback_warnings():
            parser_warnings.append(warning)
            print(f"parser warning [{context}]: {warning['message']}", file=sys.stderr, flush=True)
    if not 0.0 <= args.min_improvement < 1.0:
        raise ValueError("--min-improvement must be in [0, 1)")
    if args.learning_rate <= 0.0:
        raise ValueError("--learning-rate must be positive")
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is not available")
        device = torch.device("cuda")
    elif args.device == "auto" and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    mixed_precision = args.precision == "float16"
    if mixed_precision and device.type != "cuda" and not args.check_data:
        raise ValueError("float16 training requires a CUDA or ROCm GPU")
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    resume_path = None
    if args.resume:
        snapshots = _resume_checkpoints(args.output)
        if not snapshots:
            raise SystemExit(
                f"No resumable checkpoint for {args.output}. "
                "Start a run with the updated trainer to save optimizer and progress state."
            )
        resume_path = snapshots[-1]

    if args.omitted_log is not None:
        args.omitted_log.parent.mkdir(parents=True, exist_ok=True)
    log_context = (
        args.omitted_log.open("w", encoding="utf-8")
        if args.omitted_log is not None else nullcontext()
    )
    with log_context as omitted_log:
        sources = _input_files(
            args.data, args.skip_unparseable, omitted_log,
            excluded_dirs=args.excluded_dirs, extensions=args.data_extensions,
        )
    jsonl_paths = [source.path for source in sources]
    def data_setting(path: Path) -> tuple[int, str]:
        matches = [
            (len(root.parts), priority, split, grammar)
            for root, priority, split, grammar in args.data_settings
            if path == root or path.is_relative_to(root)
        ]
        if not matches:
            raise ValueError(f"no data settings configured for {path}")
        _, priority, split, _ = max(matches)
        return priority, split

    train_only_paths = [path for path in jsonl_paths if data_setting(path)[1] == "train"]
    validation_only_paths = [path for path in jsonl_paths if data_setting(path)[1] == "validation"]
    regular_paths = [path for path in jsonl_paths if data_setting(path)[1] == "random"]
    required_grammars = {root: grammar for root, _, _, grammar in args.data_settings}
    regular_groups = _qa_example_groups(regular_paths, show_progress=True, required_grammars=required_grammars)
    train_only_groups = _qa_example_groups(train_only_paths, show_progress=True, required_grammars=required_grammars)
    validation_only_groups = _qa_example_groups(validation_only_paths, show_progress=True, required_grammars=required_grammars)
    qa_groups = [*regular_groups, *train_only_groups, *validation_only_groups]
    drain_parser_warnings("loading data")
    invalid_epochs = sorted({
        example.epoch
        for group in qa_groups
        for example in group
        if example.epoch >= args.epochs
    })
    if invalid_epochs:
        raise ValueError(
            f"QA epoch tags must be -1 or between 0 and {args.epochs - 1}; "
            f"found {invalid_epochs[:5]}"
        )
    corpus = sha256()
    corpus.update(b"qa")
    for group in qa_groups:
        corpus.update(json.dumps([asdict(example) for example in group]).encode())
    for generator in args.epoch_generators:
        corpus.update(asdict(generator).__repr__().encode())
    corpus_digest = corpus.hexdigest()
    print(f"Loaded {len(qa_groups)} QA groups.", file=sys.stderr)
    if args.check_data:
        for group in qa_groups:
            for example in group:
                try:
                    _text_answer_graph(
                        example.source, _qa_jsonl_record(example.context, example.question, ""),
                        complete_answer=False,
                        required_grammar=example.required_grammar,
                    )
                except ParseError as exc:
                    raise ParseError(f"{example.source}: {exc}") from exc
        drain_parser_warnings("check-data")
        print(len(qa_groups))
        return
    if len(qa_groups) < 2:
        raise ValueError("at least two QA groups are required")
    if regular_groups:
        train_qa_groups, random_validation_groups = _split_graphs(
            regular_groups,
            args.validation_fraction,
            args.seed,
        )
    else:
        train_qa_groups, random_validation_groups = [], []
    train_qa_groups.extend(train_only_groups)
    validation_qa_groups = [*random_validation_groups, *validation_only_groups]
    if not train_qa_groups or not validation_qa_groups:
        raise ValueError("training and validation splits must both contain QA groups")
    tagged_validation = [
        example.source
        for group in validation_qa_groups
        for example in group
        if example.epoch != -1
    ]
    if tagged_validation:
        raise ValueError(
            "validation examples must use epoch -1 so validation remains fixed; "
            f"first tagged example: {tagged_validation[0]}"
        )
    base_checkpoint = None
    base_answer_tokens: list[int] = []
    if args.base_checkpoint is None:
        print("Phase 1/2: fitting byte-level BPE on training answers.", flush=True)
        tokenizer = ByteBPE.fit(
            example.answer for group in train_qa_groups for example in group
        )
        print(f"Learned {len(tokenizer.merges)} merges ({len(tokenizer.pieces)} tokens).", flush=True)
    else:
        base_checkpoint = torch.load(args.base_checkpoint, map_location="cpu", weights_only=True)
        if base_checkpoint.get("training_format") != TRAINING_FORMAT:
            raise ValueError(f"{args.base_checkpoint}: incompatible training format")
        if "trained_answer_tokens" not in base_checkpoint:
            raise ValueError(
                f"{args.base_checkpoint}: checkpoint has no trained answer token record; "
                "retrain it with the current trainer"
            )
        base_answer_tokens = base_checkpoint["trained_answer_tokens"]
        tokenizer = ByteBPE(base_checkpoint["bpe_merges"])
        print(
            f"Phase 1/2: reusing {len(tokenizer.merges)} BPE merges from {args.base_checkpoint}.",
            flush=True,
        )
    random_validation_groups = _relocate_uncovered_random_validation_groups(
        train_qa_groups, random_validation_groups, tokenizer, base_answer_tokens,
    )
    validation_qa_groups = [*random_validation_groups, *validation_only_groups]
    if not validation_qa_groups:
        raise ValueError("training and validation splits must both contain QA groups")
    _validate_validation_answer_vocabulary(
        train_qa_groups, validation_qa_groups, tokenizer, base_answer_tokens,
    )
    trained_answer_tokens = sorted(
        set(base_answer_tokens) | _answer_tokens(train_qa_groups, tokenizer)
    )
    print("Phase 2/2: building grammar graphs with the fitted tokenizer and training the model.", flush=True)

    def build_graphs(groups: list[list[CompletionExample]], label: str) -> list[ParsedGraph]:
        examples = [example for group in groups for example in group]
        graphs = [graph for example in _preprocessing_progress(examples, label) for graph in example.graphs(tokenizer)]
        drain_parser_warnings(label)
        return graphs

    initial_train_groups = [
        [example for example in group if example.epoch in {-1, 0}]
        for group in train_qa_groups
    ]
    initial_train_groups = [group for group in initial_train_groups if group]
    train_qa_graphs = build_graphs(initial_train_groups, "Building epoch 0 training QA graphs")
    validation_qa_graphs = build_graphs(validation_qa_groups, "Building validation QA graphs")
    validation_graphs = validation_qa_graphs
    if not validation_graphs:
        raise ValueError("the training split requires at least one validation group")
    train_graphs = train_qa_graphs

    if base_checkpoint is None:
        graph_labels = {label for graph in train_graphs for label in graph.labels}
        labels = sorted(
            graph_labels
            | set(PHYSICS_LABELS)
            | set(PROSE_LABELS)
            | {
                f"{ANSWER_TOKEN_PREFIX}{tokenizer.token_label(token)}"
                for token in range(len(tokenizer.pieces))
            }
            | {f"grammar_relation:{relation}" for relation in TREE_SITTER_RELATION_NAMES}
        )
        label_to_id = {label: index for index, label in enumerate([UNKNOWN_LABEL, MASK_LABEL, *labels])}
        relation_names = {
            name
            for graph in train_graphs + validation_graphs
            for name, _, _, _ in graph.edges
        }
        relation_to_id = {
            name: index
            for index, name in enumerate([
                UNKNOWN_RELATION,
                *sorted(
                    relation_names
                    | set(PHYSICS_RELATIONS)
                    | set(PROSE_RELATIONS)
                    | set(ROTARY_RELATIONS)
                ),
            ])
        }
    else:
        label_to_id = base_checkpoint["vocabulary"]
        relation_to_id = base_checkpoint["relations"]
        base_config = base_checkpoint["config"]
        if args.relation_bases != base_config["relation_bases"]:
            raise ValueError("base checkpoint and training configuration must have the same relation_bases")
        if bool(args.candidate_loss_weight) != bool(base_config["candidate_loss_weight"]):
            raise ValueError("base checkpoint and training configuration must agree on enabling the candidate head")
        args.hidden_dim = base_config["hidden_dim"]
        args.layers = base_config["layers"]
    del train_qa_graphs, train_graphs
    validation_graph_tensors = _tensorize_graphs(validation_graphs, label_to_id, relation_to_id)
    validation_tensors = [("qa", graph) for graph in validation_graph_tensors]

    model = RelationalGraphPredictor(
        vocab_size=len(label_to_id),
        hidden_dim=args.hidden_dim,
        num_relations=len(relation_to_id),
        num_layers=args.layers,
        dropout=args.dropout,
        qa_enabled=bool(args.candidate_loss_weight),
        rotary_relation_ids=[relation_to_id[name] for name in ROTARY_RELATIONS],
        relation_bases=args.relation_bases,
        checkpoint_activations_to_cpu=args.checkpoint_activations_to_cpu,
    ).to(device)
    if base_checkpoint is not None:
        model.load_state_dict(base_checkpoint["model_state_dict"])
        print(f"initialized model weights from {args.base_checkpoint}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    scaler = torch.amp.GradScaler("cuda", enabled=mixed_precision)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
    )
    mask_id = label_to_id[MASK_LABEL]
    rng = random.Random(args.seed)
    best_validation_accuracy = -1.0
    best_validation_loss = float("inf")
    best_epoch = 0
    stale_epochs = 0
    best_diagnostics: dict[str, Any] | None = None
    latest_validation: dict[str, Any] | None = None
    diagnostics_path = args.output.with_name(f"{args.output.stem}.diagnostics.json")
    gpu_memory_samples: list[dict[str, Any]] = []

    def write_diagnostics(epoch: int, step: int, event: str) -> None:
        if device.type == "cuda":
            gpu_memory_samples.append({
                "epoch": epoch,
                "step": step,
                "event": event,
                "allocated_bytes": torch.cuda.memory_allocated(device),
                "reserved_bytes": torch.cuda.memory_reserved(device),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
            })
        report: dict[str, Any] = {
            "gpu_memory_samples": gpu_memory_samples,
            "parser_warnings": list(parser_warnings),
        }
        if latest_validation is not None:
            report["latest_validation"] = latest_validation
        if best_diagnostics is not None:
            report.update(
                best_epoch=best_epoch,
                validation_accuracy=best_validation_accuracy,
                validation_loss=best_validation_loss,
                **best_diagnostics,
            )
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=diagnostics_path.parent, suffix=".tmp", delete=False
        ) as stream:
            temporary = Path(stream.name)
            try:
                json.dump(report, stream, indent=2)
                stream.write("\n")
                stream.close()
                temporary.replace(diagnostics_path)
            finally:
                temporary.unlink(missing_ok=True)

    print(
        f"training on {device} with {args.precision} precision, "
        f"validating {len(validation_tensors)} QA graphs; "
        f"vocab={len(label_to_id)}, relations={len(relation_to_id)}"
    )
    metrics_path = args.output.with_suffix(".metrics.csv")
    checkpoint_metadata = {
        "training_format": TRAINING_FORMAT,
        "bpe_merges": [list(pair) for pair in tokenizer.merges],
        "vocabulary": label_to_id,
        "relations": relation_to_id,
        "trained_answer_tokens": trained_answer_tokens,
        "config": {
            "hidden_dim": args.hidden_dim,
            "layers": args.layers,
            "epochs": args.epochs,
            "checkpoint_interval_seconds": args.checkpoint_interval_seconds,
            "batch_size": args.batch_size,
            "dropout": args.dropout,
            "relation_bases": args.relation_bases,
            "candidate_loss_weight": args.candidate_loss_weight,
            "candidate_objective": args.candidate_objective,
            "precision": args.precision,
            "learning_rate": args.learning_rate,
            "validation_fraction": args.validation_fraction,
            "patience": args.patience,
            "min_improvement": args.min_improvement,
            "seed": args.seed,
            "epoch_generators": [asdict(generator) for generator in args.epoch_generators],
        },
    }

    start_epoch = 1
    resume_progress = None
    elapsed_before_resume = 0.0
    metric_rows = []
    if resume_path is not None:
        snapshot = torch.load(resume_path, map_location="cpu", weights_only=True)
        if snapshot.get("resume_format") != 2:
            raise SystemExit(f"Unsupported resume checkpoint: {resume_path}")
        allowed_changes = {"epochs", "patience", "checkpoint_interval_seconds"}
        if (
            snapshot["corpus_digest"] != corpus_digest
            or snapshot["device_type"] != device.type
            or any(snapshot[key] != checkpoint_metadata[key]
                   for key in ("training_format", "bpe_merges", "vocabulary", "relations",
                               "trained_answer_tokens"))
            or any(snapshot["config"][key] != value
                   for key, value in checkpoint_metadata["config"].items()
                   if key not in allowed_changes)
        ):
            raise SystemExit("Cannot resume with a changed corpus, device type, or training configuration.")
        resume_progress = snapshot["epoch_progress"]
        start_epoch = snapshot["epoch"] + (resume_progress is None)
        if start_epoch > args.epochs:
            raise SystemExit(f"Checkpoint already completed epoch {snapshot['epoch']}. Increase the epoch limit.")
        model.load_state_dict(snapshot["model_state_dict"])
        optimizer.load_state_dict(snapshot["optimizer"])
        scheduler.load_state_dict(snapshot["scheduler"])
        scaler.load_state_dict(snapshot["scaler"])
        rng.setstate(snapshot["shuffle_rng"])
        torch.set_rng_state(snapshot["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(snapshot["gpu_rng"], device)
        best_epoch = snapshot["best_epoch"]
        best_validation_accuracy = snapshot["best_validation_accuracy"]
        best_validation_loss = snapshot["best_validation_loss"]
        best_diagnostics = snapshot["best_diagnostics"]
        latest_validation = snapshot["latest_validation"]
        stale_epochs = snapshot["stale_epochs"]
        gpu_memory_samples = snapshot["gpu_memory_samples"]
        metric_rows = snapshot["metric_rows"]
        elapsed_before_resume = snapshot["elapsed_seconds"]
        print(f"resuming {resume_path} at epoch {start_epoch}", flush=True)

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8", newline="") as metrics_file:
        writer = csv.writer(metrics_file)
        writer.writerow(METRIC_COLUMNS)
        writer.writerows(metric_rows)
    print(f"training metrics: {metrics_path}", flush=True)

    def checkpoint_payload(
        epoch: int,
        step: int,
        validation_loss: float | None,
        validation_accuracy: float | None,
    ) -> dict[str, Any]:
        return {
            **checkpoint_metadata,
            "model_state_dict": {
                name: value.detach().cpu() for name, value in model.state_dict().items()
            },
            "epoch": epoch,
            "step": step,
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy,
        }

    training_started = monotonic() - elapsed_before_resume
    next_checkpoint_at = monotonic() + args.checkpoint_interval_seconds

    def save_snapshot(epoch: int, step: int, progress: dict | None) -> None:
        nonlocal next_checkpoint_at
        path = _save_periodic_checkpoint(args.output, {
            **checkpoint_payload(
                epoch,
                step,
                None if progress is not None else latest_validation["loss"],
                None if progress is not None else latest_validation["accuracy"],
            ),
            "resume_format": 2,
            "corpus_digest": corpus_digest,
            "device_type": device.type,
            "epoch_progress": progress,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "shuffle_rng": rng.getstate(),
            "torch_rng": torch.get_rng_state(),
            "gpu_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            "best_epoch": best_epoch,
            "best_validation_accuracy": best_validation_accuracy,
            "best_validation_loss": best_validation_loss,
            "best_diagnostics": best_diagnostics,
            "latest_validation": latest_validation,
            "stale_epochs": stale_epochs,
            "gpu_memory_samples": gpu_memory_samples,
            "metric_rows": metric_rows,
            "elapsed_seconds": monotonic() - training_started,
        })
        print(f"training snapshot: {path} (epoch {epoch}, step {step})", flush=True)
        next_checkpoint_at = monotonic() + args.checkpoint_interval_seconds

    def source_priority(item: tuple[str, TensorGraph]) -> int:
        raw_source = item[1].source
        if raw_source.startswith("generated:"):
            name = raw_source.split(":", 2)[1]
            for generator in args.epoch_generators:
                if generator.name == name:
                    return generator.priority
            raise ValueError(f"no generator priority configured for {raw_source}")
        source = Path(raw_source.rsplit(":", 1)[0])
        matches = [
            (len(root.parts), priority)
            for root, priority, _, _ in args.data_settings
            if source == root or source.is_relative_to(root)
        ]
        if not matches:
            raise ValueError(f"no data priority configured for {source}")
        return max(matches)[1]

    priority_levels = sorted({
        *{data_setting(path)[0] for path in [*regular_paths, *train_only_paths]},
        *{generator.priority for generator in args.epoch_generators},
    }, reverse=True)

    def stage_for_epoch(epoch: int) -> int:
        return min(
            (epoch - 1) * len(priority_levels) // args.epochs,
            len(priority_levels) - 1,
        )

    previous_curriculum_stage = None if start_epoch == 1 else stage_for_epoch(start_epoch - 1)
    for epoch in range(start_epoch, args.epochs + 1):
        epoch_started = monotonic()
        learning_rate = optimizer.param_groups[0]["lr"]
        model.train()
        active_train_groups = [
            [example for example in group if example.epoch in {-1, epoch - 1}]
            for group in train_qa_groups
        ]
        active_train_groups = [group for group in active_train_groups if group]
        for generator in args.epoch_generators:
            active_train_groups.extend(
                _generated_example_groups(generator, epoch, args.seed)
            )
        if args.epoch_generators:
            drain_parser_warnings(f"epoch {epoch} generated data")
        active_train_graphs = build_graphs(
            active_train_groups, f"Building epoch {epoch - 1} training QA graphs",
        )
        train_qa_tensors = [
            ("qa", graph)
            for graph in _tensorize_graphs(active_train_graphs, label_to_id, relation_to_id)
        ]
        train_loss_sums = {name: torch.zeros((), device=device) for name in WORKLOADS}
        train_weight_sums = dict.fromkeys(WORKLOADS, 0.0)
        train_target_counts = dict.fromkeys(WORKLOADS, 0)
        step = 0
        if resume_progress is not None:
            rng.setstate(resume_progress["epoch_shuffle_rng"])
            step = resume_progress["step"]
            train_target_counts = resume_progress["target_counts"]
            train_weight_sums = resume_progress["weight_sums"]
            train_loss_sums = {
                name: torch.tensor(total, device=device)
                for name, total in resume_progress["loss_sums"].items()
            }
            epoch_started -= resume_progress["elapsed_seconds"]
            resume_progress = None
        epoch_shuffle_rng = rng.getstate()

        curriculum_stage = stage_for_epoch(epoch)
        if previous_curriculum_stage is not None and curriculum_stage != previous_curriculum_stage:
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = args.learning_rate
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=0.5, patience=2,
            )
            best_validation_accuracy = -1.0
            best_validation_loss = float("inf")
            best_epoch = 0
            stale_epochs = 0
            best_diagnostics = None
            learning_rate = args.learning_rate
        previous_curriculum_stage = curriculum_stage
        minimum_priority = priority_levels[curriculum_stage]
        shuffled_graphs = [
            item for item in train_qa_tensors if source_priority(item) >= minimum_priority
        ]
        if not shuffled_graphs:
            raise ValueError(f"epoch {epoch - 1} has no active training QA graphs")
        print(f"epoch={epoch} training {len(shuffled_graphs)} QA graphs", flush=True)
        rng.shuffle(shuffled_graphs)
        batches = range(step * args.batch_size, len(shuffled_graphs), args.batch_size)
        for step, start in enumerate(batches, step + 1):
            batch = shuffled_graphs[start:start + args.batch_size]
            batch_graphs = [graph for _, graph in batch]
            node_ids, edge_index, edge_weights, masked = _move_batch(batch_graphs, device)
            inputs = node_ids.clone()
            inputs[masked] = mask_id
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=mixed_precision):
                features = model.encode(inputs, edge_index, edge_weights)
                logits, scores, candidate_labels = _decode_qa(model, features, masked, batch_graphs)
            losses = F.cross_entropy(logits.float(), node_ids[masked], reduction="none")
            target_weights = torch.tensor(
                [weight for _, graph in batch for weight in graph.target_weights],
                device=device,
            )
            loss = (losses * target_weights).sum() / target_weights.sum()
            if scores is not None:
                candidate_loss = _candidate_loss(scores, candidate_labels, args.candidate_objective)
                loss = loss + args.candidate_loss_weight * candidate_loss / candidate_labels.ge(0).sum().clamp_min(1)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            offset = 0
            token_losses = losses.detach()
            detached_weights = target_weights.detach()
            for workload, graph in batch:
                count = len(graph.target_nodes)
                graph_weights = detached_weights[offset:offset + count]
                train_loss_sums[workload] += (
                    token_losses[offset:offset + count] * graph_weights
                ).sum()
                train_weight_sums[workload] += graph_weights.sum().item()
                train_target_counts[workload] += count
                offset += count
            if monotonic() >= next_checkpoint_at:
                write_diagnostics(epoch, step, "periodic_checkpoint")
                save_snapshot(epoch, step, {
                    "epoch_shuffle_rng": epoch_shuffle_rng,
                    "step": step,
                    "loss_sums": {name: value.item() for name, value in train_loss_sums.items()},
                    "weight_sums": train_weight_sums,
                    "target_counts": train_target_counts,
                    "elapsed_seconds": monotonic() - epoch_started,
                })

        train_totals = dict(zip(WORKLOADS, torch.stack(list(train_loss_sums.values())).tolist()))
        train_loss = sum(train_totals.values()) / sum(train_weight_sums.values())
        train_by_workload = {
            name: {
                "loss": train_totals[name] / train_weight_sums[name] if count else None,
                "targets": count,
            }
            for name, count in train_target_counts.items()
        }
        graphs_per_second = len(shuffled_graphs) / (monotonic() - epoch_started)
        active_validation_tensors = [
            item for item in validation_tensors if source_priority(item) >= minimum_priority
        ]
        if not active_validation_tensors:
            raise ValueError(
                f"curriculum priority {minimum_priority} has no active validation graphs"
            )
        validation_loss, validation_accuracy, diagnostics = _evaluate(
            model,
            active_validation_tensors,
            mask_id,
            device,
            label_to_id[UNKNOWN_LABEL],
            args.candidate_objective,
            mixed_precision,
        )
        latest_validation = {
            "epoch": epoch,
            "loss": validation_loss,
            "accuracy": validation_accuracy,
            "by_target_vocabulary": diagnostics["by_target_vocabulary"],
            "by_target_category": diagnostics["by_target_category"],
            "by_workload": diagnostics["by_workload"],
            "candidate_readout": diagnostics["candidate_readout"],
        }
        finished = monotonic()
        train_perplexity = _perplexity(train_loss)
        validation_perplexity = _perplexity(validation_loss)
        metric_row = (
                epoch, finished - training_started, finished - epoch_started,
                train_loss, validation_loss, train_perplexity, validation_perplexity,
                validation_accuracy, learning_rate, len(parser_warnings),
                *(value for name in WORKLOADS for value in (
                    train_by_workload[name]["loss"], train_by_workload[name]["targets"],
                    diagnostics["by_workload"][name]["loss"],
                    diagnostics["by_workload"][name]["targets"],
                    diagnostics["by_workload"][name]["accuracy"],
                )),
        )
        metric_rows.append(metric_row)
        with metrics_path.open("a", encoding="utf-8", newline="") as metrics_file:
            csv.writer(metrics_file).writerow(metric_row)
        scheduler.step(validation_loss)
        improved = _checkpoint_improved(
            best_epoch,
            best_validation_accuracy,
            best_validation_loss,
            validation_accuracy,
            validation_loss,
            args.min_improvement,
        )
        if improved:
            best_validation_accuracy = validation_accuracy
            best_validation_loss = validation_loss
            best_epoch = epoch
            stale_epochs = 0
            best_diagnostics = diagnostics
            torch.save(
                checkpoint_payload(epoch, step, validation_loss, validation_accuracy),
                args.output,
            )
        else:
            stale_epochs += 1
        write_diagnostics(epoch, step, "epoch_end")
        save_snapshot(epoch, step, None)

        print(
            f"epoch={epoch} batch_size={args.batch_size} graphs_per_second={graphs_per_second:.1f} "
            f"train_loss={train_loss:.4f} "
            f"validation_loss={validation_loss:.4f} "
            f"train_perplexity={train_perplexity:.3f} "
            f"validation_perplexity={validation_perplexity:.3f} "
            f"validation_accuracy={validation_accuracy:.3f} "
            f"learning_rate={learning_rate:.2e}",
            flush=True,
        )
        if args.patience is not None and stale_epochs >= args.patience:
            plateau_path = args.output.with_suffix(".plateau.json")
            ranked_rules = sorted(
                (item for item in diagnostics["by_parent_rule"].items() if item[0] != "<ROOT>"),
                key=lambda item: (-item[1]["mean_loss"], item[0]),
            )
            plateau_path.write_text(
                json.dumps({
                    "epoch": epoch,
                    "validation_loss": validation_loss,
                    "validation_accuracy": validation_accuracy,
                    "best_epoch": best_epoch,
                    "best_validation_accuracy": best_validation_accuracy,
                    "best_validation_loss": best_validation_loss,
                    "checks_without_improvement": stale_epochs,
                    "min_improvement": args.min_improvement,
                    "highest_loss_rules": [
                        {"rule": rule, **stats} for rule, stats in ranked_rules
                    ],
                    "highest_loss_nodes": diagnostics["highest_loss_nodes"],
                }, indent=2) + "\n",
                encoding="utf-8",
            )
            print(f"early stopping after {stale_epochs} validation checks without improvement")
            print(f"plateau report: {plateau_path}")
            break

    if best_diagnostics is None:
        raise RuntimeError("training ended without a best validation checkpoint")
    print(f"best checkpoint: {args.output} (epoch {best_epoch})")
    print(f"validation diagnostics: {diagnostics_path}")


if __name__ == "__main__":
    main()
