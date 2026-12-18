"""Language-specific member and symbol resolution for graph construction."""

from __future__ import annotations

import bisect
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import jedi
from tree_sitter import Node

from .completion_syntax import parse_tree
from .parser import ParseError

_JEDI_PROJECT_PATH = "/nonexistent-gllm-jedi-project"
_JEDI_SCRIPT_PATH = f"{_JEDI_PROJECT_PATH}/code.py"
_JEDI_PROJECT = jedi.Project(_JEDI_PROJECT_PATH)


@dataclass(frozen=True)
class MemberResolution:
    groups: tuple[tuple[int, ...], ...] = ()
    token_spans: dict[int, tuple[int, int]] = field(default_factory=dict)


@dataclass
class _ClassInfo:
    fields: dict[str, int] = field(default_factory=dict)
    bases: list[str] = field(default_factory=list)


def _node_text(node: Node) -> str:
    return node.text.decode("utf-8")


def _leaf_nodes(node: Node) -> Iterator[Node]:
    if node.child_count == 0:
        yield node
        return
    for child in node.children:
        yield from _leaf_nodes(child)


def _descendants(node: Node) -> Iterator[Node]:
    yield node
    for child in node.children:
        yield from _descendants(child)


def _declarator_identifiers(node: Node | None) -> Iterator[Node]:
    if node is None:
        return
    if node.type in {"identifier", "field_identifier"}:
        yield node
        return
    if node.type in {
        "init_declarator", "pointer_declarator", "reference_declarator",
        "array_declarator", "parenthesized_declarator", "function_declarator",
    }:
        inner = node.child_by_field_name("declarator")
        if inner is not None:
            yield from _declarator_identifiers(inner)
        return
    for child in node.children:
        yield from _declarator_identifiers(child)


def _declaration_declarators(node: Node) -> list[Node]:
    declarator = node.child_by_field_name("declarator")
    result: list[Node] = []
    if declarator is not None:
        result.append(declarator)
    for child in node.children:
        if declarator is not None and (
            child.type == declarator.type
            and child.start_byte == declarator.start_byte
            and child.end_byte == declarator.end_byte
        ):
            continue
        if child.type in {
            "init_declarator", "pointer_declarator", "reference_declarator",
            "array_declarator", "identifier",
        }:
            result.append(child)
    return result


class _CppResolver:
    def __init__(self, root: Node, start_to_graph: dict[int, int]) -> None:
        self.root = root
        self.start_to_graph = start_to_graph
        self.classes: dict[str, _ClassInfo] = {}
        self.use_to_declaration: dict[int, int] = {}

    def resolve(self) -> list[set[int]]:
        self._collect_classes()
        self._walk(self.root, [{}], None)
        groups: dict[int, set[int]] = {}
        for info in self.classes.values():
            for field_start in info.fields.values():
                declaration = self.start_to_graph.get(field_start)
                if declaration is not None:
                    groups.setdefault(declaration, {declaration})
        for use_node, declaration in self.use_to_declaration.items():
            if declaration in groups:
                groups[declaration].add(use_node)
        return list(groups.values())

    def _collect_classes(self) -> None:
        for node in _descendants(self.root):
            if node.type not in {"class_specifier", "struct_specifier"}:
                continue
            name_node = node.child_by_field_name("name")
            if name_node is None:
                continue
            name = _node_text(name_node).casefold()
            info = self.classes.setdefault(name, _ClassInfo())
            for child in node.children:
                if child.type != "base_class_clause":
                    continue
                for descendant in _descendants(child):
                    if descendant.type == "type_identifier":
                        info.bases.append(_node_text(descendant).casefold())
            body = node.child_by_field_name("body")
            if body is None:
                continue
            for child in body.children:
                if child.type != "field_declaration":
                    continue
                for leaf in _leaf_nodes(child):
                    if leaf.type == "field_identifier":
                        info.fields[_node_text(leaf).casefold()] = leaf.start_byte

    def _lookup_field(
        self, class_name: str, member: str, seen: set[str] | None = None,
    ) -> int | None:
        if seen is None:
            seen = set()
        name = class_name.casefold()
        if name in seen:
            return None
        seen.add(name)
        info = self.classes.get(name)
        if info is None:
            return None
        declaration = info.fields.get(member)
        if declaration is not None:
            return declaration
        for base in info.bases:
            found = self._lookup_field(base, member, seen)
            if found is not None:
                return found
        return None

    def _class_type(
        self, type_node: Node | None, initializer: Node | None,
    ) -> str | None:
        if type_node is not None:
            candidates = [
                _node_text(descendant).casefold()
                for descendant in _descendants(type_node)
                if descendant.type == "type_identifier"
            ]
            for candidate in reversed(candidates):
                if candidate in self.classes:
                    return candidate
        if initializer is not None:
            for descendant in _descendants(initializer):
                if descendant.type != "new_expression":
                    continue
                new_type = descendant.child_by_field_name("type")
                if new_type is None:
                    continue
                for candidate in _descendants(new_type):
                    if candidate.type == "type_identifier":
                        name = _node_text(candidate).casefold()
                        if name in self.classes:
                            return name
        return None

    def _record_variable(self, node: Node, scope: dict[str, str | None]) -> None:
        type_node = node.child_by_field_name("type")
        for declarator in _declaration_declarators(node):
            initializer = (
                declarator.child_by_field_name("value")
                if declarator.type == "init_declarator" else None
            )
            class_name = self._class_type(type_node, initializer)
            for identifier in _declarator_identifiers(declarator):
                scope[_node_text(identifier).casefold()] = class_name

    def _receiver_class(
        self, node: Node, scopes: list[dict[str, str | None]], current_class: str | None,
    ) -> str | None:
        while node.type == "parenthesized_expression":
            children = list(node.named_children)
            if not children:
                return None
            node = children[0]
        if node.type == "identifier":
            name = _node_text(node).casefold()
            for scope in reversed(scopes):
                if name in scope:
                    return scope[name]
            return None
        if node.type == "this":
            return current_class
        return None

    def _record_field_access(
        self, node: Node, scopes: list[dict[str, str | None]], current_class: str | None,
    ) -> None:
        argument = node.child_by_field_name("argument")
        field_node = node.child_by_field_name("field")
        if argument is None or field_node is None:
            return
        receiver = self._receiver_class(argument, scopes, current_class)
        if receiver is None:
            return
        declaration_start = self._lookup_field(receiver, _node_text(field_node).casefold())
        if declaration_start is None:
            return
        use_node = self.start_to_graph.get(field_node.start_byte)
        declaration = self.start_to_graph.get(declaration_start)
        if use_node is not None and declaration is not None:
            self.use_to_declaration[use_node] = declaration

    def _record_qualified_access(self, node: Node) -> None:
        scope = node.child_by_field_name("scope")
        name_node = node.child_by_field_name("name")
        if scope is None or name_node is None:
            return
        if scope.type not in {"type_identifier", "namespace_identifier"}:
            return
        class_name = _node_text(scope).casefold()
        if class_name not in self.classes:
            return
        declaration_start = self._lookup_field(class_name, _node_text(name_node).casefold())
        if declaration_start is None:
            return
        use_node = self.start_to_graph.get(name_node.start_byte)
        declaration = self.start_to_graph.get(declaration_start)
        if use_node is not None and declaration is not None:
            self.use_to_declaration[use_node] = declaration

    def _walk(
        self, node: Node, scopes: list[dict[str, str | None]], current_class: str | None,
    ) -> None:
        if node.type in {"class_specifier", "struct_specifier"}:
            name_node = node.child_by_field_name("name")
            class_name = _node_text(name_node).casefold() if name_node else current_class
            for child in node.children:
                self._walk(child, scopes, class_name)
            return
        if node.type in {"function_definition", "compound_statement"}:
            scopes.append({})
            for child in node.children:
                self._walk(child, scopes, current_class)
            scopes.pop()
            return
        if node.type in {"declaration", "parameter_declaration"}:
            self._record_variable(node, scopes[-1])
            for child in node.children:
                self._walk(child, scopes, current_class)
            return
        if node.type == "field_expression":
            self._record_field_access(node, scopes, current_class)
            for child in node.children:
                self._walk(child, scopes, current_class)
            return
        if node.type == "qualified_identifier":
            self._record_qualified_access(node)
        for child in node.children:
            self._walk(child, scopes, current_class)


def _line_starts(source_bytes: bytes) -> list[int]:
    starts = [0]
    for index, byte in enumerate(source_bytes):
        if byte == 0x0A:
            starts.append(index + 1)
    return starts


def _line_column(
    line_starts: list[int], source_bytes: bytes, byte_offset: int,
) -> tuple[int, int]:
    line_index = bisect.bisect_right(line_starts, byte_offset) - 1
    start = line_starts[line_index]
    column = len(source_bytes[start:byte_offset].decode("utf-8"))
    return line_index + 1, column


def _align_syntax_tokens(
    source: str, syntax_tokens: Sequence[tuple[int, str]], language: str,
) -> tuple[Node, list[tuple[int, Node]], dict[int, tuple[int, int]]] | None:
    try:
        root = parse_tree(source, language)
    except ParseError:
        return None
    leaves = list(_leaf_nodes(root))
    if len(leaves) != len(syntax_tokens):
        return None
    aligned: list[tuple[int, Node]] = []
    token_spans: dict[int, tuple[int, int]] = {}
    for (graph_node, text), leaf in zip(syntax_tokens, leaves):
        try:
            leaf_text = leaf.text.decode("utf-8")
        except UnicodeDecodeError:
            return None
        if leaf_text != text:
            return None
        token_spans[graph_node] = (leaf.start_byte, leaf.end_byte)
        aligned.append((graph_node, leaf))
    return root, aligned, token_spans


class _PythonResolver:
    def __init__(
        self,
        script: jedi.Script,
        source_path: str,
        position_to_graph: dict[tuple[int, int], int],
        identifier_positions: list[tuple[int, tuple[int, int]]],
    ) -> None:
        self.script = script
        self.source_path = source_path
        self.position_to_graph = position_to_graph
        self.identifier_positions = identifier_positions

    def _local_node(self, line: int | None, column: int | None, module_path: Path | None) -> int | None:
        if line is None or column is None or module_path is None:
            return None
        if str(module_path) != self.source_path:
            return None
        return self.position_to_graph.get((line, column))

    def resolve(self) -> list[set[int]]:
        groups: list[set[int]] = []
        claimed: set[int] = set()
        for graph_node, (line, column) in self.identifier_positions:
            if graph_node in claimed:
                continue
            try:
                definitions = self.script.goto(line, column, follow_imports=False)
            except Exception:  # noqa: BLE001
                definitions = ()
            definition_nodes = {
                node
                for definition in definitions
                if (node := self._local_node(
                    definition.line, definition.column, definition.module_path,
                )) is not None
            }
            if not definition_nodes:
                continue
            try:
                references = self.script.get_references(line, column)
            except Exception:  # noqa: BLE001
                references = ()
            group = set(definition_nodes)
            group.add(graph_node)
            for reference in references:
                node = self._local_node(
                    reference.line, reference.column, reference.module_path,
                )
                if node is not None:
                    group.add(node)
            groups.append(group)
            claimed.update(group)
        return groups


def _resolve_python(
    source: str, syntax_tokens: Sequence[tuple[int, str]],
) -> MemberResolution:
    aligned = _align_syntax_tokens(source, syntax_tokens, "python")
    if aligned is None:
        return MemberResolution()
    _root, items, token_spans = aligned
    source_bytes = source.encode("utf-8")
    starts = _line_starts(source_bytes)
    position_to_graph: dict[tuple[int, int], int] = {}
    identifier_positions: list[tuple[int, tuple[int, int]]] = []
    for graph_node, leaf in items:
        if leaf.type != "identifier":
            continue
        position = _line_column(starts, source_bytes, leaf.start_byte)
        position_to_graph[position] = graph_node
        identifier_positions.append((graph_node, position))
    if not identifier_positions:
        return MemberResolution((), token_spans)
    try:
        script = jedi.Script(
            source, path=_JEDI_SCRIPT_PATH, project=_JEDI_PROJECT,
        )
    except Exception:  # noqa: BLE001
        return MemberResolution((), token_spans)
    groups = _PythonResolver(
        script, _JEDI_SCRIPT_PATH, position_to_graph, identifier_positions,
    ).resolve()
    return MemberResolution(
        tuple(tuple(sorted(group)) for group in groups),
        token_spans,
    )


def resolve_members(
    source: str, syntax_tokens: Sequence[tuple[int, str]], language: str | None,
) -> MemberResolution:
    """Resolve member and symbol occurrences for supported languages."""
    if language == "python":
        return _resolve_python(source, syntax_tokens)
    if language != "cpp":
        return MemberResolution()
    aligned = _align_syntax_tokens(source, syntax_tokens, "cpp")
    if aligned is None:
        return MemberResolution()
    root, _items, token_spans = aligned
    start_to_graph = {
        start: graph_node
        for graph_node, (start, _end) in token_spans.items()
    }
    groups = _CppResolver(root, start_to_graph).resolve()
    return MemberResolution(
        tuple(tuple(sorted(group)) for group in groups),
        token_spans,
    )
