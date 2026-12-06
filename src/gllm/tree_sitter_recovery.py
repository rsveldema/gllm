"""Tree-sitter adapters for Python and Rust training sources."""

from functools import lru_cache

from lark import Token, Tree
from tree_sitter import Language, Node, Parser

from .parser import RelationEdge


@lru_cache(maxsize=2)
def _language(name: str) -> Language:
    if name == "python":
        import tree_sitter_python

        return Language(tree_sitter_python.language())
    if name == "rust":
        import tree_sitter_rust

        return Language(tree_sitter_rust.language())
    raise ValueError(f"unsupported Tree-sitter language: {name}")


_FIELD_RELATIONS = {
    "assignment": (("assigns", "left", "right"),),
    "augmented_assignment": (("assigns", "left", "right"),),
    "binary_operator": (("operand", "operator", "left"), ("operand", "operator", "right")),
    "call": (("calls", "function", "arguments"),),
    "call_expression": (("calls", "function", "arguments"),),
    "class_definition": (("has_body", "name", "body"),),
    "function_definition": (
        ("has_body", "name", "body"),
        ("takes_parameters", "name", "parameters"),
        ("returns_type", "name", "return_type"),
    ),
    "function_item": (
        ("has_body", "name", "body"),
        ("takes_parameters", "name", "parameters"),
        ("returns_type", "name", "return_type"),
    ),
    "for_statement": (
        ("iterates_over", "left", "right"),
        ("controls", "right", "body"),
    ),
    "for_expression": (
        ("iterates_over", "pattern", "value"),
        ("controls", "value", "body"),
    ),
    "if_statement": (
        ("controls", "condition", "consequence"),
        ("controls", "condition", "alternative"),
    ),
    "if_expression": (
        ("controls", "condition", "consequence"),
        ("controls", "condition", "alternative"),
    ),
    "while_statement": (("controls", "condition", "body"),),
    "while_expression": (("controls", "condition", "body"),),
}


def recover_source_tree(source: str, *, language: str) -> Tree:
    if language not in {"python", "rust"}:
        raise ValueError(f"unsupported Tree-sitter language: {language}")
    encoded = source.encode("utf-8")
    byte_offsets = None
    if not source.isascii():
        byte_offsets = [0] * (len(encoded) + 1)
        offset = 0
        for index, character in enumerate(source):
            byte_offsets[offset] = index
            offset += len(character.encode("utf-8"))
        byte_offsets[offset] = len(source)

    def convert(node: Node) -> Tree | Token:
        start, end = node.start_byte, node.end_byte
        if byte_offsets is not None:
            start, end = byte_offsets[start], byte_offsets[end]
        if node.is_missing:
            return Tree(f"{language}_missing", [])

        name = f"{language}_error" if node.is_error else f"{language}_{node.type}"
        if node.child_count == 0:
            token = Token(
                f"{language.upper()}_TOKEN",
                source[start:end],
                start_pos=start,
                end_pos=end,
            )
            return Tree(name, [token]) if node.is_named or node.is_error else token

        children = [convert(child) for child in node.children]
        fields = {}
        for index, child in enumerate(children):
            field = node.field_name_for_child(index)
            if field is not None:
                fields.setdefault(field, child)

        result = Tree(name, children)
        result.meta.relations = tuple(
            RelationEdge(relation, fields[left], fields[right])
            for relation, left, right in _FIELD_RELATIONS.get(node.type, ())
            if left in fields and right in fields
        )
        return result

    root = convert(Parser(_language(language)).parse(encoded).root_node)
    if not isinstance(root, Tree):
        raise ValueError(f"Tree-sitter returned no {language} syntax tree")
    return root
