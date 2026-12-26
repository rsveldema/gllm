"""Build training and inference graphs for JSONL QA records."""

from __future__ import annotations

import itertools
import json
import re
import zlib
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from lark import Token, Tree

from gllm import ParseError, Symbol
from gllm.bpe import ByteBPE, PAUSE_TOKEN_LABEL
from gllm.completion_syntax import (
    answer_language,
    code_language,
    parse_tree,
    syntax_trees,
    unfinished_syntax_trees,
)
from gllm.english_syntax import normalize_indentation
from gllm.logic_graph import logic_choice_options, logic_graph
from gllm.member_resolution import resolve_members
from gllm.model import COPY_CONTEXT_BUCKETS
from gllm.output_frontier import OutputFrontier
from gllm.parse_warnings import (
    record_context_parse_fallback,
    record_copy_candidate_overflow,
)
from gllm.physics_graph import physics_graph
from gllm.prose_graph import _STOPWORDS, _mentions, prose_graph
from gllm.tool_call import parse_tool_call, parse_tool_reply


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
    copy_start_candidates: tuple[tuple[int, int], ...] = ()
    copy_start_targets: tuple[bool, ...] = ()
    copy_start_contexts: tuple[int, ...] = ()
    copy_continuation_candidates: tuple[tuple[tuple[int, int], ...], ...] = ()
    memory_keep_targets: tuple[bool, ...] = ()


ANSWER_TOKEN_PREFIX = "answer_token:"
ANSWER_END = "<ANSWER_END>"
ANSWER_HISTORY_WIDTH = 8
ANSWER_HISTORY_RELATION = "answer_history"
ANSWER_MEMORY_RELATION = "answer_memory"
ANSWER_MEMORY_SLOTS = 32
CONTEXT_INPUT_RELATION = "context_input"
QUESTION_INPUT_RELATION = "question_input"
OUTPUT_TYPE_INPUT_RELATION = "output_type_input"
CONTEXT_SYNTAX_RELATION = "context_syntax"
QUESTION_SYNTAX_RELATION = "question_syntax"
CONTEXT_SYNTAX_TOKEN_RELATION = "context_syntax_token"
QUESTION_SYNTAX_TOKEN_RELATION = "question_syntax_token"
ANSWER_SYNTAX_TOKEN_RELATION = "answer_syntax_token"
SAME_SYMBOL_RELATION = "same_symbol"
SYMBOL_COPY_RELATION = "symbol_copy"
COPY_CANDIDATE_SLOTS = 256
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
_CODE_SYMBOL = re.compile(
    r"0[xX][0-9a-fA-F]+|0[bB][01]+|0[oO][0-7]+|[0-9]+(?:\.[0-9]+)?|[A-Za-z_][A-Za-z0-9_]*"
)
ROTARY_RELATIONS = (ANSWER_HISTORY_RELATION, CONTEXT_INPUT_RELATION, QUESTION_INPUT_RELATION)
TOOL_TEMPLATE_WEIGHT = 0.2
TOOL_CONTENT_WEIGHT = 1.0
ContextEntry = dict[str, str]
TOOL_CONTEXT_TYPES = frozenset({"tool_reply"})
HISTORY_CONTEXT_TYPES = frozenset({"exchange"}) | TOOL_CONTEXT_TYPES
BYTE_TOKENIZER = ByteBPE()
CODE_OUTPUT_REQUEST = re.compile(
    r"(?i)(?<![a-z0-9_])answer in (?:code|java|c\+\+)(?=$|[\s.,;:!?])"
)
LOGIC_OUTPUT_REQUEST = re.compile(
    r"(?i)(?<![a-z0-9_])answer (?:logically|in logic|formally)(?=$|[\s.,;:!?])"
)
_PYTHON_FENCE = re.compile(r"(?m)^[ \t]*```(?:python|py)\b")
_IDENTIFIER_BYTE = re.compile(rb"[A-Za-z0-9_]")
_IDENTIFIER_SUFFIX = re.compile(
    rb"(?:0[xX][0-9a-fA-F]*|0[bB][01]*|0[oO][0-7]*|[0-9]+(?:\.[0-9]*)?|[A-Za-z_][A-Za-z0-9_]*)$"
)
_LAST_WORD_AT_BOUNDARY = re.compile(rb"([A-Za-z0-9_]+)[^A-Za-z0-9_]+$")
_PROSE_IDENTIFIER_BLACKLIST = frozenset(
    word.encode("utf-8") for word in _STOPWORDS
)
_IDENTIFIER_SCAN = re.compile(
    rb"0[xX][0-9a-fA-F]+|0[bB][01]+|0[oO][0-7]+|[0-9]+(?:\.[0-9]+)?|[A-Za-z_][A-Za-z0-9_]*"
)
_WORD_SHAPE = re.compile(rb"[A-Za-z0-9_]+")
_MEMORY_TOKEN_BYTE = re.compile(rb"[A-Za-z0-9_]")
_IDENTIFIER_BYTE_VALUES = frozenset(
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_"
)


@dataclass
class _TextAnswerGraphState:
    tokenizer: ByteBPE
    fields: dict[str, Any]
    labels: list[str]
    edges: list[tuple[str, int, int, float]]
    add_code_relations: bool
    answer_history_width: int = ANSWER_HISTORY_WIDTH
    source_token_streams: list[tuple[bytes, list[int], list[tuple[int, int]], list[int]]] = field(
        default_factory=list,
    )
    source_stream_labels: list[str] = field(default_factory=list)
    question_shape: bytes = b""
    source_identifiers: list[
        tuple[int, bytes, int, list[int], dict[int, int], dict[int, int], list[int]]
    ] = field(default_factory=list)
    source_identifier_values: set[bytes] = field(default_factory=set)
    targets: list[int] = field(default_factory=list)
    visible_tokens: list[int] = field(default_factory=list)
    visible_bytes: bytes = b""
    copy_start_targets: list[bool] = field(default_factory=list)
    copy_start_contexts: list[int] = field(default_factory=list)
    copy_continuation_candidates: list[tuple[tuple[int, int], ...]] = field(
        default_factory=list,
    )
    skeleton_completed: bytearray = field(default_factory=bytearray)
    skeleton_word: bytearray = field(default_factory=bytearray)
    pending_piece: bytes | None = None
    pending_node: int = 0
    line_break_node: int = 0
    language: str | None = None
    frontier: OutputFrontier | None = None
    frontier_sources: list[int] = field(default_factory=list)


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


def _patch_python_indentation(text: str) -> str:
    if code_language(text) == "python" or _PYTHON_FENCE.search(text):
        return normalize_indentation(text)
    return text


def _parse_qa_record(record: str) -> dict[str, Any]:
    parse_tree(record, "json")
    fields = json.loads(record)
    required = {"context", "question", "answer", "output_type", "epoch"}
    if not isinstance(fields, dict) or fields.keys() != required:
        raise ValueError(
            "JSONL records require exactly context, question, answer, output_type, and epoch"
        )
    if not isinstance(fields["answer"], str):
        raise TypeError("answer must be a string")
    if type(fields["epoch"]) is not int or fields["epoch"] < -1:
        raise ValueError("epoch must be -1 or a nonnegative integer")
    _validate_question_context(fields)
    fields["answer"] = _patch_python_indentation(fields["answer"])
    return fields


def parse_fork_request(payload: str) -> dict[str, Any]:
    parse_tree(payload, "json")
    fields = json.loads(payload)
    if not isinstance(fields, dict) or fields.keys() != {"context", "question", "output_type"}:
        raise ValueError("fork requests require exactly context, question, and output_type")
    _validate_question_context(fields)
    return fields


def _validate_question_context(fields: dict[str, Any]) -> None:
    if not isinstance(fields["question"], str) or not fields["question"].strip():
        raise ValueError("question must be a nonempty string")
    if fields["output_type"] not in {"logic", "code", "prose"}:
        raise ValueError("output_type must be logic, code, or prose")
    fields["output_type"] = requested_output_type(
        fields["question"], fields["output_type"],
    )
    if not isinstance(fields["context"], list):
        raise TypeError("context must be an array of typed entries")
    for entry in fields["context"]:
        if not isinstance(entry, dict) or not all(isinstance(value, str) for value in entry.values()):
            raise ValueError("context entries must be objects with string fields")
        kind = entry.get("type")
        if kind in {"code", "json", "text", "stack_trace"} and entry.keys() == {"type", "text"}:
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
    fields["question"] = _patch_python_indentation(fields["question"])
    for entry in fields["context"]:
        kind = entry["type"]
        if kind == "exchange":
            entry["question"] = _patch_python_indentation(entry["question"])
            entry["answer"] = _patch_python_indentation(entry["answer"])
        elif kind == "stack_trace":
            entry["text"] = normalize_indentation(entry["text"])
        elif kind in {"code", "text"}:
            entry["text"] = _patch_python_indentation(entry["text"])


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


def append_node(state: _TextAnswerGraphState, label: str) -> int:
    index = len(state.labels)
    state.labels.append(label)
    return index


def visit(
    state: _TextAnswerGraphState,
    item: Tree | Token,
    indices: dict[int, int],
    syntax_tokens: list[tuple[int, str]],
    add_shortcuts: bool,
) -> int:
    if not isinstance(item, Tree):
        index = append_node(state, f"token:{item}")
        indices[id(item)] = index
        syntax_tokens.append((index, str(item)))
        return index

    children = [
        visit(state, child, indices, syntax_tokens, add_shortcuts)
        for child in item.children
    ]
    production = getattr(item.meta, "production", None)
    rule = None
    if production is not None:
        rhs = " ".join(_production_symbol(symbol) for symbol in production.rhs)
        rule = append_node(state, f"production:{production.lhs} -> {rhs or 'ε'}")
        state.edges.extend(("production_input", child, rule, 1.0) for child in children)

    relations = []
    for relation in getattr(item.meta, "relations", ()):
        source_index = indices.get(id(relation.source))
        target_index = indices.get(id(relation.target))
        if source_index is None or target_index is None:
            continue
        if add_shortcuts:
            state.edges.append((
                SYNTAX_RELATION_FORWARD_RELATION,
                source_index, target_index, 1.0,
            ))
            state.edges.append((
                SYNTAX_RELATION_BACKWARD_RELATION,
                target_index, source_index, 1.0,
            ))
        relation_index = append_node(state, f"grammar_relation:{relation.name}")
        state.edges.append(("grammar_source", source_index, relation_index, 1.0))
        state.edges.append(("grammar_target", target_index, relation_index, 1.0))
        relations.append((relation_index, relation.probability))

    index = append_node(state, f"syntax:{item.data}")
    indices[id(item)] = index
    state.edges.extend(("syntax_parent", child, index, 1.0) for child in children)
    if rule is not None:
        state.edges.append(("production_result", rule, index, 1.0))
    state.edges.extend(("grammar_relation", rel, index, weight) for rel, weight in relations)
    return index


def append_syntax(
    state: _TextAnswerGraphState,
    node: Tree | Token,
    *,
    add_shortcuts: bool = False,
) -> tuple[int, list[tuple[int, str]]]:
    indices: dict[int, int] = {}
    syntax_tokens: list[tuple[int, str]] = []
    return visit(state, node, indices, syntax_tokens, add_shortcuts), syntax_tokens


def append_text(
    state: _TextAnswerGraphState,
    field: str,
    text: str,
    *,
    language: str | None = None,
    represented_by_logic: bool = False,
) -> tuple[list[int], list[int], list[tuple[int, str]]]:
    if represented_by_logic:
        trees = ()
    else:
        try:
            trees = syntax_trees(text, language=language)
        except ParseError as exc:
            # Unparseable input text keeps its token nodes without a syntax
            # tree, matching the answer-fragment fallback.
            record_context_parse_fallback(field, text, exc)
            trees = ()
    tokenizer = state.tokenizer
    tokens = tokenizer.encode(text)
    first = len(state.labels)
    state.labels.extend(
        f"{ANSWER_TOKEN_PREFIX}{tokenizer.token_label(token)}"
        for token in tokens
    )
    spans: list[tuple[int, int]] = []
    offset = 0
    for token in tokens:
        size = len(tokenizer.pieces[token])
        spans.append((offset, offset + size))
        offset += size
    state.source_token_streams.append((
        text.encode("utf-8"),
        list(range(first, first + len(tokens))),
        spans,
        list(tokens),
    ))
    state.source_stream_labels.append(field)
    roots = []
    syntax_tokens: list[tuple[int, str]] = []
    for tree in trees:
        root, tokens_found = append_syntax(
            state, tree, add_shortcuts=state.add_code_relations,
        )
        roots.append(root)
        syntax_tokens.extend(tokens_found)
    return list(range(first, first + len(tokens))), roots, syntax_tokens


def advance_skeleton(state: _TextAnswerGraphState, piece: bytes) -> None:
    for byte in piece:
        if byte in _IDENTIFIER_BYTE_VALUES:
            state.skeleton_word.append(byte)
        else:
            if state.skeleton_word:
                word = bytes(state.skeleton_word)
                if word in state.source_identifier_values:
                    state.skeleton_completed.extend(b"\x00")
                else:
                    state.skeleton_completed.extend(word)
                state.skeleton_word.clear()
            state.skeleton_completed.append(byte)


def start_context_key(state: _TextAnswerGraphState) -> int:
    skeleton = bytes(state.skeleton_completed)
    if state.skeleton_word:
        skeleton += b"\x00"
    key = (
        state.fields["output_type"].encode("utf-8")
        + b"\x00" + state.question_shape + b"\x00" + skeleton
    )
    return zlib.crc32(key) % COPY_CONTEXT_BUCKETS


def prediction_slot(state: _TextAnswerGraphState) -> int:
    target = len(state.labels)
    state.targets.append(target)
    for offset, source_node in enumerate(
        reversed(state.visible_tokens[-state.answer_history_width:]), 1,
    ):
        state.edges.append((
            ANSWER_HISTORY_RELATION, source_node, target, float(offset),
        ))
    return target


def answer_memory_candidate(token: int, tokenizer: ByteBPE) -> bool:
    return bool(_MEMORY_TOKEN_BYTE.search(tokenizer.pieces[token]))


def answer_memory_keep_targets(
    tokens: list[int], tokenizer: ByteBPE,
) -> tuple[bool, ...]:
    keep = [False] * len(tokens)
    seen: set[int] = set()
    for index in range(len(tokens) - 1, -1, -1):
        token = tokens[index]
        keep[index] = answer_memory_candidate(token, tokenizer) and token in seen
        seen.add(token)
    return tuple(keep)


def _append_symbol_copy_edges(state: _TextAnswerGraphState, target: int) -> None:
    if not state.add_code_relations:
        # Prose copies whole words only: fire once a terminator byte (space,
        # punctuation, ...) ends the word, matching the complete word against
        # context identifiers. Mid-word prefixes like "She" never link to
        # "Sheila".
        boundary_match = _LAST_WORD_AT_BOUNDARY.search(state.visible_bytes)
        if boundary_match is None:
            return
        word = boundary_match.group(1)
        for _slot, identifier, start, source_nodes, _start_to_index, end_to_index, _source_tokens in state.source_identifiers:
            if identifier != word:
                continue
            last_index = end_to_index.get(start + len(word))
            if last_index is not None:
                state.edges.append((
                    SYMBOL_COPY_RELATION, source_nodes[last_index], target, 1.0,
                ))
        return
    prefix_match = _IDENTIFIER_SUFFIX.search(state.visible_bytes)
    if prefix_match is None:
        return
    prefix = prefix_match.group(0)
    for _slot, identifier, start, source_nodes, start_to_index, end_to_index, _source_tokens in state.source_identifiers:
        if identifier == prefix:
            last_index = end_to_index.get(start + len(prefix))
            if last_index is not None:
                state.edges.append((
                    SYMBOL_COPY_RELATION, source_nodes[last_index], target, 1.0,
                ))
            continue
        if len(identifier) <= len(prefix) or not identifier.startswith(prefix):
            continue
        next_index = start_to_index.get(start + len(prefix))
        if next_index is not None:
            state.edges.append((
                SYMBOL_COPY_RELATION, source_nodes[next_index], target, 1.0,
            ))


def record_copy_candidates(state: _TextAnswerGraphState) -> None:
    suffix_match = _IDENTIFIER_SUFFIX.search(state.visible_bytes)
    at_boundary = (
        not state.visible_bytes
        or (
            _IDENTIFIER_BYTE.fullmatch(state.visible_bytes[-1:]) is None
            and suffix_match is None
        )
    )
    state.copy_start_targets.append(at_boundary)
    state.copy_start_contexts.append(
        start_context_key(state) if at_boundary else 0,
    )
    candidates: list[tuple[int, int]] = []
    if not at_boundary and suffix_match is not None:
        prefix = suffix_match.group(0)
        for slot, identifier, start, source_nodes, start_to_index, _end_to_index, _source_tokens in state.source_identifiers:
            if len(identifier) <= len(prefix) or not identifier.startswith(prefix):
                continue
            next_index = start_to_index.get(start + len(prefix))
            if next_index is not None:
                candidates.append((slot, source_nodes[next_index]))
    state.copy_continuation_candidates.append(tuple(candidates))


def advance_frontier(state: _TextAnswerGraphState) -> None:
    # The scanner sees exactly the text visible to the next prediction,
    # so training (gold prefix) and inference (generated prefix) derive
    # identical frontier state from identical inputs.
    if state.pending_piece is None:
        return
    assert state.frontier is not None
    state.frontier.set_language(state.language)
    state.frontier.feed_bytes(state.pending_piece)
    del state.frontier_sources[len(state.frontier.stack):]
    state.frontier_sources.extend(
        state.pending_node
        for _ in range(len(state.frontier.stack) - len(state.frontier_sources))
    )
    if b"\n" in state.pending_piece:
        state.line_break_node = state.pending_node
    state.pending_piece = None


def add_frontier_edges(state: _TextAnswerGraphState, target: int) -> None:
    assert state.frontier is not None
    depth = len(state.frontier.stack)
    # Payload 1 is the innermost open entry; outer entries scale down so
    # the innermost construct dominates the message it contributes.
    for index, (kind, source) in enumerate(
        zip(state.frontier.stack, state.frontier_sources)
    ):
        state.edges.append((
            f"frontier_{kind}", source, target, 1.0 / (depth - index),
        ))
    if state.frontier.tracks_indent:
        state.edges.append((
            "frontier_indent", state.line_break_node, target,
            1.0 / (1 + state.frontier.indent_level),
        ))


def add_symbol(symbols: dict[str, list[int]], node: int, text: str) -> None:
    normalized = text.strip()
    if _CODE_SYMBOL.fullmatch(normalized):
        symbols[normalized.casefold()].append(node)


def _context_member_resolution(
    code_blocks: list[
        tuple[str, list[tuple[int, str]], dict[int, tuple[int, int]]]
    ],
    labels: list[str],
    tokenizer: ByteBPE,
) -> tuple[list[set[int]], dict[int, bool]]:
    groups: list[set[int]] = []
    restricted_surface: dict[int, bool] = {}
    for source_text, syntax_tokens, surface_spans in code_blocks:
        resolution = resolve_members(
            source_text, syntax_tokens, code_language(source_text),
        )
        if not resolution.token_spans:
            continue
        syntax_text = dict(syntax_tokens)
        span_to_syntax = {
            span: node for node, span in resolution.token_spans.items()
        }
        local_groups = [set(group) for group in resolution.groups]
        node_to_group = {
            node: index
            for index, group in enumerate(local_groups)
            for node in group
        }
        for surface_node, span in surface_spans.items():
            syntax_node = span_to_syntax.get(span)
            allowed = False
            if syntax_node is not None:
                label = labels[surface_node]
                if label.startswith(ANSWER_TOKEN_PREFIX):
                    try:
                        token = tokenizer.token_id(
                            label.removeprefix(ANSWER_TOKEN_PREFIX),
                        )
                        piece = tokenizer.pieces[token].decode("utf-8")
                    except (ValueError, UnicodeDecodeError):
                        piece = None
                    if piece == syntax_text.get(syntax_node):
                        allowed = True
                        group_index = node_to_group.get(syntax_node)
                        if group_index is not None:
                            local_groups[group_index].add(surface_node)
            restricted_surface[surface_node] = allowed
        groups.extend(local_groups)
    return groups, restricted_surface


def _scan_identifier_list(
    state: _TextAnswerGraphState,
) -> list[tuple[str, int, bytes, bool]]:
    """Full identifier scan for overflow post-mortem logs.

    Returns (stream label, byte offset, identifier, kept) for every identifier
    occurrence in scan order; kept marks the first COPY_CANDIDATE_SLOTS ones.
    Mirrors the copy-candidate scan: streams backwards (current question
    first), prose stopword blacklist applied.
    """
    scanned: list[tuple[str, int, bytes, bool]] = []
    prose_mode = not state.add_code_relations
    streams = state.source_token_streams
    labels = state.source_stream_labels
    for stream_index in range(len(streams) - 1, -1, -1):
        source_bytes, _nodes, _spans, _tokens = streams[stream_index]
        stream = (
            labels[stream_index]
            if stream_index < len(labels)
            else f"stream[{stream_index}]"
        )
        for match in _IDENTIFIER_SCAN.finditer(source_bytes):
            identifier = match.group(0)
            if prose_mode and identifier.lower() in _PROSE_IDENTIFIER_BLACKLIST:
                continue
            scanned.append((
                stream, match.start(), identifier,
                len(scanned) < COPY_CANDIDATE_SLOTS,
            ))
    return scanned


def _text_answer_graph(
    source: str, record: str, *, complete_answer: bool = True, code_hint: str | None = None,
    tokenizer: ByteBPE = BYTE_TOKENIZER, answer_tokens: list[int] | None = None,
    answer_prefix_tokens: list[int] | None = None,
    answer_memory_tokens: list[int] | None = None,
    target_weights: list[float] | None = None,
    target_categories: list[str] | None = None, required_grammar: str = "general",
    answer_history_width: int = ANSWER_HISTORY_WIDTH,
    pause_tokens: int = 0,
    include_answer_end: bool = True,
    memory_keep_targets: list[bool] | None = None,
) -> ParsedGraph:
    if type(answer_history_width) is not int or answer_history_width <= 0:
        raise ValueError("answer_history_width must be a positive integer")
    if type(pause_tokens) is not int or pause_tokens < 0:
        raise ValueError("pause_tokens must be a nonnegative integer")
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

    add_code_relations = (
        fields["output_type"] == "code"
        or any(entry["type"] in {"code", "stack_trace"} for entry in fields["context"])
    )
    state = _TextAnswerGraphState(
        tokenizer=tokenizer,
        fields=fields,
        labels=labels,
        edges=edges,
        add_code_relations=add_code_relations,
        answer_history_width=answer_history_width,
    )

    if complete_answer:
        _validate_answer(fields["question"], fields["answer"], code_hint=code_hint)
    context_tokens: list[int] = []
    context_syntax: list[int] = []
    context_syntax_tokens: list[tuple[int, str]] = []
    context_code_blocks: list[
        tuple[str, list[tuple[int, str]], dict[int, tuple[int, int]]]
    ] = []
    for entry in fields["context"]:
        kind = entry["type"]
        if kind == "exchange":
            labels.append("<HISTORY_QUESTION>")
            tokens, roots, syntax_tokens = append_text(
                state, "history question", entry["question"],
            )
            context_tokens.extend(tokens)
            context_syntax.extend(roots)
            context_syntax_tokens.extend(syntax_tokens)
            labels.append("<HISTORY_ANSWER>")
            tokens, roots, syntax_tokens = append_text(
                state, "history answer", entry["answer"],
                language=answer_language(entry["question"], entry["answer"]),
            )
            context_tokens.extend(tokens)
            context_syntax.extend(roots)
            context_syntax_tokens.extend(syntax_tokens)
        elif kind in TOOL_CONTEXT_TYPES:
            labels.append(f"<CONTEXT_{kind.upper()}>")
            tokens, roots, syntax_tokens = append_text(
                state, f"context {kind}", entry["text"],
            )
            context_tokens.extend(tokens)
            context_syntax.extend(roots)
            context_syntax_tokens.extend(syntax_tokens)
        else:
            labels.append(f"<CONTEXT_{kind.upper()}>")
            tokens, roots, syntax_tokens = append_text(
                state, f"context {kind}", entry["text"],
                language=None if kind == "text" else kind,
                represented_by_logic=(logic is not None or physics is not None) and kind == "text",
            )
            context_tokens.extend(tokens)
            context_syntax.extend(roots)
            context_syntax_tokens.extend(syntax_tokens)
            if kind == "code":
                stream = state.source_token_streams[-1]
                surface_spans = dict(zip(stream[1], stream[2]))
                context_code_blocks.append(
                    (entry["text"], list(syntax_tokens), surface_spans),
                )
    member_groups, restricted_surface = _context_member_resolution(
        context_code_blocks, labels, tokenizer,
    )
    labels.append("<QUESTION>")
    question_tokens, question_syntax, question_syntax_tokens = append_text(
        state, "question", question,
        represented_by_logic=logic is not None or physics is not None,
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
        candidate_nodes = tuple(
            offset + source for relation, source, _, _ in logic_edges
            if relation == "logic_candidate"
        )
        if candidate_nodes:
            options = logic_choice_options(question)
            answer = fields["answer"].strip()
            if answer in options:
                candidate_target = options.index(answer)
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
    context_mention_nodes: list[tuple[str, int]] = []
    mention_nodes: list[tuple[str, int]] = []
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
        prose = prose_graph(
            prose_premises, question, tokenizer, mention_nodes=mention_nodes,
        )
    if prose is not None:
        prose_labels, prose_edges, prose_root = prose
        offset = len(labels)
        labels.extend(prose_labels)
        edges.extend(
            (relation, offset + source, offset + target, weight)
            for relation, source, target, weight in prose_edges
        )
        question_syntax.append(offset + prose_root)
        context_mention_nodes = [
            (key, offset + node) for key, node in mention_nodes
        ]
    source_identifiers: list[
        tuple[int, bytes, int, list[int], dict[int, int], dict[int, int], list[int]]
    ] = []
    identifier_overflow = False
    prose_mode = not state.add_code_relations
    # Scan streams backwards: the current question (appended last) gets the
    # first copy slots, then the latest history answer, the question before
    # that, and so on down to the oldest context. Recent streams starve last
    # when the copy-candidate slot list overflows.
    streams = state.source_token_streams
    for stream_index in range(len(streams) - 1, -1, -1):
        source_bytes, source_nodes, source_spans, source_tokens = streams[stream_index]
        start_to_index = {
            start: index for index, (start, _end) in enumerate(source_spans)
        }
        end_to_index = {
            end: index for index, (_start, end) in enumerate(source_spans)
        }
        for match in _IDENTIFIER_SCAN.finditer(source_bytes):
            if prose_mode and match.group(0).lower() in _PROSE_IDENTIFIER_BLACKLIST:
                continue
            if len(source_identifiers) >= COPY_CANDIDATE_SLOTS:
                identifier_overflow = True
                break
            source_identifiers.append((
                len(source_identifiers), match.group(0), match.start(),
                source_nodes, start_to_index, end_to_index, source_tokens,
            ))
    if identifier_overflow:
        record_copy_candidate_overflow(
            source, COPY_CANDIDATE_SLOTS, _scan_identifier_list(state),
        )
    copy_start_candidates = [
        (slot, source_nodes[first_index])
        for slot, _identifier, start, source_nodes, start_to_index, _end_to_index, _source_tokens
        in source_identifiers
        if (first_index := start_to_index.get(start)) is not None
    ]
    state.source_identifiers = source_identifiers
    state.source_identifier_values = {
        identifier
        for _slot, identifier, _start, _nodes, _start_index, _end_index, _tokens in source_identifiers
    }
    state.question_shape = _WORD_SHAPE.sub(b"w", question.encode("utf-8"))
    pause_nodes: list[int] = []
    if pause_tokens:
        pause_token = tokenizer.token_id(PAUSE_TOKEN_LABEL)
        pause_label = f"{ANSWER_TOKEN_PREFIX}{tokenizer.token_label(pause_token)}"
        for _ in range(pause_tokens):
            pause_nodes.append(len(labels))
            labels.append(pause_label)
    memory_tokens = [] if answer_memory_tokens is None else list(answer_memory_tokens)
    memory_nodes: list[int] = []
    for token in memory_tokens:
        memory_nodes.append(len(labels))
        labels.append(f"{ANSWER_TOKEN_PREFIX}{tokenizer.token_label(token)}")
    labels.append("<ANSWER>")
    boundary = len(labels) - 1
    output_type_node = len(labels)
    labels.append(f"<OUTPUT_{fields['output_type'].upper()}>")
    targets = state.targets
    state.pending_node = boundary
    state.line_break_node = boundary
    state.language = code_hint or (
        "code" if fields["output_type"] == "code"
        else answer_language(fields["question"], "")
    )
    state.frontier = OutputFrontier(state.language)
    pending: list[int] = []
    syntax_roots: list[int] = []
    answer_syntax_tokens: list[int] = []

    tokens = tokenizer.encode(fields["answer"]) if answer_tokens is None else answer_tokens
    prefix_tokens = [] if answer_prefix_tokens is None else list(answer_prefix_tokens)
    expected_targets = len(tokens) + int(include_answer_end)
    if target_weights is None or target_categories is None:
        if answer_tokens is None:
            target_weights, target_categories = _answer_target_metadata(
                fields["answer"], tokenizer,
            )
            if not include_answer_end:
                target_weights = target_weights[:-1]
                target_categories = target_categories[:-1]
        else:
            target_weights = [TOOL_CONTENT_WEIGHT] * expected_targets
            target_categories = ["answer"] * expected_targets
    if len(target_weights) != expected_targets or len(target_categories) != expected_targets:
        raise ValueError("target metadata must include every answer token and the end target")
    if memory_keep_targets is None:
        memory_keep_targets = list(answer_memory_keep_targets(tokens, tokenizer))
        if include_answer_end:
            memory_keep_targets.append(False)
    elif len(memory_keep_targets) != expected_targets:
        raise ValueError("memory metadata must align with prediction targets")

    def token_label(token: int) -> str:
        return f"{ANSWER_TOKEN_PREFIX}{tokenizer.token_label(token)}"

    answer_mention_nodes: dict[tuple[str, int], int] = {}
    answer_coreference_sources: list[tuple[int, float]] = []

    def lexicalized_answer_node(label: str, text: str) -> int:
        """Create a mention node that receives its own lexical content."""
        sources = []
        for token in tokenizer.encode(text):
            sources.append(len(labels))
            labels.append(token_label(token))
        result = len(labels)
        labels.append(label)
        edges.extend(("prose_lexeme", source, result, 1.0) for source in sources)
        return result

    def update_answer_coreference(fragment: str) -> None:
        """Rewire coreference sources from the visible answer fragment.

        Pronouns in the generated answer resolve against context mentions and
        earlier answer mentions. Every candidate antecedent is wired into the
        following prediction slots with a distance-decayed weight, so message
        passing learns which antecedent each pronoun refers to. Training and
        inference derive identical sources from identical visible prefixes.
        """
        nonlocal answer_coreference_sources
        if prose is None:
            return
        occurrence: dict[str, int] = {}
        stream: list[tuple[str, int, str]] = [
            (key, node, "mention") for key, node in context_mention_nodes
        ]
        for kind, key in _mentions(fragment):
            if kind == "pronoun":
                stream.append((key, -1, kind))
                continue
            index = occurrence.get(key, 0)
            occurrence[key] = index + 1
            node = answer_mention_nodes.get((key, index))
            if node is None:
                node = lexicalized_answer_node("prose:mention", key)
                answer_mention_nodes[(key, index)] = node
            stream.append((key, node, kind))
        sources: list[tuple[int, float]] = []
        for position, (_key, _node, kind) in enumerate(stream):
            if kind != "pronoun":
                continue
            distance = 0
            for candidate in range(position - 1, -1, -1):
                _candidate_key, candidate_node, candidate_kind = stream[candidate]
                if candidate_kind != "mention":
                    continue
                sources.append((candidate_node, 0.8 * 0.7 ** distance))
                distance += 1
                if distance >= 6:
                    break
        answer_coreference_sources = sources

    def consume_answer_token(token: int, node: int, position: int) -> None:
        nonlocal syntax_roots, answer_syntax_tokens
        piece = tokenizer.pieces[token]
        pending.append(token)
        state.pending_piece = piece
        state.pending_node = node
        state.visible_bytes += piece
        advance_skeleton(state, piece)
        # Parse only text already visible to the next prediction. The
        # bounded fragments keep graph size linear in answer length.
        unit_ended = (
            b"\n" in piece
            or piece in {b".", b"!", b"?", b";", b"}"}
        )
        parse_due = (
            unit_ended
            or (position < 8 and not piece.isspace())
            or len(pending) % 16 == 0
        )
        if parse_due:
            try:
                fragment = tokenizer.decode(pending)
            except UnicodeDecodeError:
                return
            state.language = code_hint or code_language(fragment) or state.language
            try:
                trees = unfinished_syntax_trees(fragment, language=state.language)
            except ParseError:
                # This view is a prefix or window of an answer. Keep the
                # last confirmed syntax until another fragment parses.
                pass
            else:
                parsed = [append_syntax(state, tree) for tree in trees]
                syntax_roots = [root for root, _ in parsed]
                answer_syntax_tokens = [
                    node for _, tokens_found in parsed
                    for node, _ in tokens_found
                ]
            if fragment and not _IDENTIFIER_BYTE.fullmatch(state.visible_bytes[-1:]):
                # Only resolve coreference at word boundaries, so partial
                # words cannot create spurious mention nodes.
                update_answer_coreference(fragment)

    for position, token in enumerate(prefix_tokens):
        advance_frontier(state)
        label = token_label(token)
        node = len(labels)
        labels.append(label)
        state.visible_tokens.append(node)
        consume_answer_token(token, node, position)

    for position, token in enumerate(tokens):
        label = token_label(token)
        advance_frontier(state)
        target = prediction_slot(state)
        record_copy_candidates(state)
        add_frontier_edges(state, target)
        edges.extend(("answer_syntax", root, target, 1.0) for root in syntax_roots)
        edges.extend(
            (ANSWER_SYNTAX_TOKEN_RELATION, node, target, 1.0)
            for node in answer_syntax_tokens
        )
        _append_symbol_copy_edges(state, target)
        edges.extend(
            ("prose_coreference", source, target, weight)
            for source, weight in answer_coreference_sources
        )
        labels.extend((label, label))
        node = target + 1
        state.visible_tokens.append(node)
        consume_answer_token(token, node, len(prefix_tokens) + position)
    if include_answer_end:
        advance_frontier(state)
        end_target = prediction_slot(state)
        record_copy_candidates(state)
        add_frontier_edges(state, end_target)
        edges.extend(("answer_syntax", root, end_target, 1.0) for root in syntax_roots)
        edges.extend(
            (ANSWER_SYNTAX_TOKEN_RELATION, node, end_target, 1.0)
            for node in answer_syntax_tokens
        )
        _append_symbol_copy_edges(state, end_target)
        edges.extend(
            ("prose_coreference", source, end_target, weight)
            for source, weight in answer_coreference_sources
        )
        labels.append(ANSWER_END)

    # Every prediction slot comes before its visible token. Answer edges flow
    # forward, while the independent input-only logic subgraph can contain cycles.
    edges.extend(("next_sibling", index, index + 1, 1.0) for index in range(len(labels) - 1))
    input_targets = (boundary, *targets)
    question_input_nodes = [*question_tokens, *pause_nodes]
    edges.extend(
        (OUTPUT_TYPE_INPUT_RELATION, output_type_node, target, 1.0)
        for target in input_targets
    )
    question_base = answer_history_width
    context_base = question_base + len(question_input_nodes)
    edges.extend(
        (QUESTION_INPUT_RELATION, index, target, float(question_base + offset))
        for offset, index in enumerate(question_input_nodes, 1)
        for target in input_targets
    )
    edges.extend(
        (CONTEXT_INPUT_RELATION, index, target, float(context_base + offset))
        for offset, index in enumerate(context_tokens, 1)
        for target in input_targets
    )
    if memory_nodes:
        memory_base = context_base + len(context_tokens)
        edges.extend(
            (ANSWER_MEMORY_RELATION, node, target, float(memory_base + rank))
            for rank, node in enumerate(memory_nodes, 1)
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

        for node, text in (*context_syntax_tokens, *question_syntax_tokens):
            add_symbol(symbols, node, text)
        for node in (*context_tokens, *question_tokens):
            if restricted_surface.get(node) is False:
                continue
            label = labels[node]
            if not label.startswith(ANSWER_TOKEN_PREFIX):
                continue
            token = tokenizer.token_id(label.removeprefix(ANSWER_TOKEN_PREFIX))
            try:
                add_symbol(symbols, node, tokenizer.pieces[token].decode("utf-8"))
            except UnicodeDecodeError:
                continue
        same_symbol_pairs: set[tuple[int, int]] = set()
        resolved_nodes: set[int] = set()
        for group in member_groups:
            nodes = sorted(group)
            resolved_nodes.update(nodes)
            for index, first_node in enumerate(nodes):
                for second_node in nodes[index + 1:]:
                    same_symbol_pairs.add((first_node, second_node))
        for occurrences in symbols.values():
            fallback = [node for node in occurrences if node not in resolved_nodes]
            if not fallback:
                continue
            for fallback_node in fallback:
                for other_node in occurrences:
                    if fallback_node == other_node:
                        continue
                    pair = (
                        (fallback_node, other_node)
                        if fallback_node < other_node
                        else (other_node, fallback_node)
                    )
                    same_symbol_pairs.add(pair)
        for first_node, second_node in sorted(same_symbol_pairs):
            edges.append((SAME_SYMBOL_RELATION, first_node, second_node, 1.0))
            edges.append((SAME_SYMBOL_RELATION, second_node, first_node, 1.0))
        for left_node, right_node in itertools.pairwise(question_input_nodes):
            edges.append((QUESTION_SEQUENCE_FORWARD_RELATION, left_node, right_node, 1.0))
            edges.append((QUESTION_SEQUENCE_BACKWARD_RELATION, right_node, left_node, 1.0))
        for left_node, right_node in itertools.pairwise(context_tokens):
            edges.append((CONTEXT_SEQUENCE_FORWARD_RELATION, left_node, right_node, 1.0))
            edges.append((CONTEXT_SEQUENCE_BACKWARD_RELATION, right_node, left_node, 1.0))
    edges.extend(("answer_input", boundary, index, 1.0) for index in targets)
    incoming: list[list[str]] = [[] for _ in labels]
    for name, _source, target, _weight in edges:
        bucket = incoming[target]
        if name not in bucket:
            bucket.append(name)
    parent_rules = tuple(
        label.split(":", 1)[0] if ":" in label else label for label in labels
    )
    if (
        len(state.copy_start_targets) != len(targets)
        or len(state.copy_start_contexts) != len(targets)
        or len(state.copy_continuation_candidates) != len(targets)
    ):
        raise ValueError("copy target metadata must align with prediction targets")
    return ParsedGraph(
        source, fields["epoch"], tuple(labels), parent_rules,
        tuple(tuple(relation) for relation in incoming),
        tuple(edges), tuple(targets),
        tuple(target_weights), tuple(target_categories),
        candidate_nodes, candidate_target,
        tuple(copy_start_candidates), tuple(state.copy_start_targets),
        tuple(state.copy_start_contexts),
        tuple(state.copy_continuation_candidates),
        tuple(memory_keep_targets),
    )


def _validate_answer(question: str, answer: str, *, code_hint: str | None = None) -> None:
    try:
        syntax_trees(answer, language=code_hint or answer_language(question, answer))
        if answer.lstrip().startswith("<fork>"):
            for payload in re.findall(r"<fork>(.*?)</fork>", answer, re.DOTALL):
                parse_fork_request(payload)
    except ParseError as exc:
        raise ParseError(f"answer: {exc}\nInvalid answer string: {answer!r}") from exc
