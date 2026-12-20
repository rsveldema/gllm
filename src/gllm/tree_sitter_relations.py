"""Relations derived from visible named fields in Tree-sitter syntax trees."""

from collections.abc import Iterable

from lark import Token, Tree
from tree_sitter import Node

from .parser import RelationEdge

_COMMON_RULES = {
    "assignment": (("assigns", "left", "right"),),
    "assignment_expression": (("assigns", "left", "right"),),
    "augmented_assignment": (("assigns", "left", "right"),),
    "binary_expression": (("operand", "operator", "left"), ("operand", "operator", "right")),
    "binary_operator": (("operand", "operator", "left"), ("operand", "operator", "right")),
    "call": (("calls", "function", "arguments"),),
    "call_expression": (("calls", "function", "arguments"),),
    "class_definition": (("has_body", "name", "body"),),
    "for_expression": (("iterates_over", "pattern", "value"), ("controls", "value", "body")),
    "for_range_loop": (("iterates_over", "declarator", "right"), ("controls", "right", "body")),
    "if_statement": (("controls", "condition", "consequence"), ("controls", "condition", "alternative")),
    "if_expression": (("controls", "condition", "consequence"), ("controls", "condition", "alternative")),
    "while_statement": (("controls", "condition", "body"),),
    "while_expression": (("controls", "condition", "body"),),
}
_NAMED_FUNCTION = (
    ("has_body", "name", "body"),
    ("takes_parameters", "name", "parameters"),
    ("returns_type", "name", "return_type"),
)
_C_FOR = (("controls", "condition", "body"), ("updates", "update", "body"))
_C_FUNCTION = (("has_body", "symbol", "body"), ("returns_type", "symbol", "type"))
_LANGUAGE_RULES = {
    "c": {"for_statement": _C_FOR, "function_definition": _C_FUNCTION},
    "cpp": {"for_statement": _C_FOR, "function_definition": _C_FUNCTION},
    "python": {
        "for_statement": (("iterates_over", "left", "right"), ("controls", "right", "body")),
        "function_definition": _NAMED_FUNCTION,
        "subscript": (("indexes", "subscript", "value"),),
    },
    "rust": {"function_item": _NAMED_FUNCTION},
}
TREE_SITTER_RELATION_NAMES = frozenset(
    relation
    for rules in (_COMMON_RULES, *_LANGUAGE_RULES.values())
    for specifications in rules.values()
    for relation, _, _ in specifications
)

C_IDENTIFIER_NODES = frozenset({"identifier", "field_identifier", "namespace_identifier", "type_identifier"})
_C_DECLARATIONS = {
    "function_definition", "declaration", "field_declaration", "parameter_declaration",
    "namespace_definition", "class_specifier", "struct_specifier", "union_specifier", "enum_specifier",
}


def annotate_tree_sitter(
    node: Node, tree: Tree, language: str, children: Iterable[tuple[int, Tree | Token]],
) -> None:
    """Attach relations whose endpoints survived conversion and are visible."""
    language_rules = _LANGUAGE_RULES.get(language)
    if language_rules is None or node.is_missing or node.is_error:
        return
    specifications = language_rules.get(node.type, _COMMON_RULES.get(node.type, ()))
    c_family = language in {"c", "cpp"}
    if not specifications and not c_family:
        return
    fields = {}
    for index, value in children:
        raw = node.child(index)
        name = node.field_name_for_child(index)
        if name is not None and raw is not None and not raw.is_missing and not raw.is_error:
            fields.setdefault(name, value)

    if c_family:
        if node.type in C_IDENTIFIER_NODES and tree.children and isinstance(tree.children[0], Token):
            symbol = tree.children[0]
        else:
            declarator = fields.get("declarator", fields.get("name"))
            symbol = getattr(declarator.meta, "cpp_name", None) if isinstance(declarator, Tree) else None
        if symbol is not None:
            tree.meta.cpp_name = symbol
            fields["symbol"] = symbol
            if node.type in _C_DECLARATIONS:
                tree.meta.attributes = {"symbol": symbol}

    tree.meta.relations = tuple(
        RelationEdge(relation, fields[left], fields[right])
        for relation, left, right in specifications
        if left in fields and right in fields
    )
