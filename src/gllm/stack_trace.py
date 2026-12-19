"""Parse Python stack traces into structured failure locations."""

from __future__ import annotations

import ast
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

from lark import Token, Tree

from .parser import GrammarParser, ParseError

_STACK_TRACE_GRAMMAR = (
    Path(__file__).resolve().parents[2] / "grammars" / "python_stack_trace.bnf"
)


@dataclass(frozen=True)
class StackFrame:
    """One ``File ..., line ..., in ...`` frame from a traceback."""

    filename: str
    line: int
    function: str | None = None
    code: str | None = None
    column: int | None = None


@dataclass(frozen=True)
class StackTrace:
    """A parsed Python traceback, including earlier chained exceptions."""

    frames: tuple[StackFrame, ...]
    exception_type: str
    exception_message: str = ""
    chained: tuple[StackTrace, ...] = ()

    @property
    def exception(self) -> str:
        if self.exception_message:
            return f"{self.exception_type}: {self.exception_message}"
        return self.exception_type

    @property
    def failure_frame(self) -> StackFrame | None:
        return self.frames[-1] if self.frames else None


@lru_cache(maxsize=1)
def _parser() -> GrammarParser:
    return GrammarParser.from_file(_STACK_TRACE_GRAMMAR, "python_stack_trace")


def _normalize(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def parse_stack_trace_tree(text: str) -> Tree:
    """Parse a pasted Python stack trace into the grammar's annotated tree."""
    source = _normalize(text)
    try:
        forest = _parser().parse(source)
        if forest.errors:
            raise ParseError("unexpected or incomplete stack trace")
        return forest.to_annotated_tree(resolve_ambiguity=True)
    except ParseError as exc:
        raise ParseError(f"not a Python stack trace: {exc}") from exc


def _iter_named(node: Tree | Token | None, name: str) -> list[Tree]:
    if node is None or isinstance(node, Token):
        return []
    found: list[Tree] = []
    if node.data == name:
        found.append(node)
    for child in node.children:
        found.extend(_iter_named(child, name))
    return found


def _first(node: Tree | Token | None, name: str) -> Tree | None:
    matches = _iter_named(node, name)
    return matches[0] if matches else None


def _token(node: Tree | Token | None) -> Token | None:
    if node is None:
        return None
    if isinstance(node, Token):
        return node
    for child in node.children:
        found = _token(child)
        if found is not None:
            return found
    return None


def _text(node: Tree | Token | None) -> str:
    if node is None:
        return ""
    if isinstance(node, Token):
        return str(node)
    return "".join(_text(child) for child in node.children)


def _quoted_text(node: Tree | Token | None) -> str:
    raw = _text(node)
    try:
        value = ast.literal_eval(raw)
    except (SyntaxError, ValueError):
        value = raw.strip('"')
    return value if isinstance(value, str) else raw.strip('"')


def _iter_tracebacks(node: Tree) -> list[Tree]:
    if node.data == "traceback":
        return [node]
    found: list[Tree] = []
    for child in node.children:
        if isinstance(child, Tree):
            found.extend(_iter_tracebacks(child))
    return found


def _column(source_token: Token, caret_token: Token, source: str) -> int | None:
    if source_token.start_pos is None or caret_token.start_pos is None:
        return None
    source_line_start = source.rfind("\n", 0, source_token.start_pos) + 1
    caret_line_start = source.rfind("\n", 0, caret_token.start_pos) + 1
    source_column = source_token.start_pos - source_line_start
    caret_column = caret_token.start_pos - caret_line_start
    if caret_column < source_column:
        return None
    return caret_column - source_column + 1


def _source_text(token: Token, source: str) -> str:
    if token.start_pos is None or token.end_pos is None:
        return str(token).rstrip()
    line_start = source.rfind("\n", 0, token.start_pos) + 1
    line_end = source.find("\n", token.end_pos)
    if line_end < 0:
        line_end = len(source)
    raw = source[line_start:line_end].rstrip()
    if raw.startswith("    "):
        return raw[4:]
    if raw.startswith("\t"):
        return raw[1:]
    return raw


def _parse_frame(node: Tree, source: str) -> StackFrame:
    filename = _quoted_text(_first(node, "file_name"))
    line = int(_text(_first(node, "line_number")))
    function_clause = _first(node, "function_clause")
    function_name = _first(function_clause, "function_name") if function_clause else None
    function = _text(function_name) or None
    tail = _first(node, "frame_tail")
    source_tree = _first(tail, "source_line") if tail else None
    source_token = _token(source_tree)
    code = _source_text(source_token, source) if source_token is not None else None
    caret_token = _token(_first(tail, "caret_line")) if tail else None
    column = (
        _column(source_token, caret_token, source)
        if source_token is not None and caret_token is not None
        else None
    )
    return StackFrame(filename, line, function, code, column)


def _parse_traceback(node: Tree, source: str) -> StackTrace:
    frames = tuple(
        _parse_frame(frame, source)
        for frame in _iter_named(node, "frame")
    )
    exception_line = _first(node, "exception_line")
    exception_type = _text(_first(exception_line, "exception_type"))
    message_text = _text(_first(exception_line, "exception_message"))
    exception_message = message_text.removeprefix(":").strip()
    if not exception_type:
        raise ParseError("stack trace has no exception line")
    return StackTrace(frames, exception_type, exception_message)


def parse_stack_trace(text: str) -> StackTrace:
    """Parse a Python traceback and return its final exception and frames.

    Chained exceptions from ``During handling...`` or ``The above exception ...``
    are preserved on ``StackTrace.chained`` in chronological order.
    """
    source = _normalize(text)
    tree = parse_stack_trace_tree(source)
    parsed = [
        _parse_traceback(node, source)
        for node in _iter_tracebacks(tree)
    ]
    if not parsed:
        raise ParseError("not a Python stack trace: no traceback found")
    if len(parsed) == 1:
        return parsed[0]
    return replace(parsed[-1], chained=tuple(parsed[:-1]))
