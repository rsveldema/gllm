"""Tree-sitter adapter for C and C++ source with incomplete code."""

from functools import lru_cache

from lark import Token, Tree
from tree_sitter import Language, Node, Parser
import tree_sitter_c
import tree_sitter_cpp

from .parser import GrammarParser, RelationEdge, _parse_block_comment


_RULE_NAMES = {
    "compound_statement": "block",
    "field_declaration": "declaration",
    "class_specifier": "class_declaration",
    "struct_specifier": "class_declaration",
    "union_specifier": "class_declaration",
    "enum_specifier": "enum_declaration",
    "call_expression": "function_call",
    "number_literal": "number",
}
_IDENTIFIER_NODES = {"identifier", "field_identifier", "namespace_identifier", "type_identifier"}
_DECLARATIONS = {
    "function_definition", "declaration", "field_declaration", "parameter_declaration",
    "namespace_definition", "class_specifier", "struct_specifier", "union_specifier", "enum_specifier",
}
_FIELD_RELATIONS = {
    "call_expression": (("calls", "function", "arguments"),),
    "assignment_expression": (("assigns", "left", "right"),),
    "binary_expression": (("operand", "operator", "left"), ("operand", "operator", "right")),
    "if_statement": (("controls", "condition", "consequence"), ("controls", "condition", "alternative")),
    "while_statement": (("controls", "condition", "body"),),
    "for_statement": (("controls", "condition", "body"), ("updates", "update", "body")),
    "for_range_loop": (("iterates_over", "declarator", "right"), ("controls", "right", "body")),
}


@lru_cache(maxsize=2)
def _code_language(language: str) -> Language:
    if language == "c":
        return Language(tree_sitter_c.language())
    if language == "cpp":
        return Language(tree_sitter_cpp.language())
    raise ValueError(f"unsupported recovery language: {language}")


def recover_cpp_tree(source: str, english: GrammarParser | None, *, language: str) -> Tree:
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
        if node.is_missing:
            return Tree("cpp_missing", [])
        start, end = node.start_byte, node.end_byte
        if byte_offsets is not None:
            start, end = byte_offsets[start], byte_offsets[end]
        if node.type == "comment":
            token = Token("CPP_COMMENT", source[start:end], start_pos=start, end_pos=end)
            if english is not None and token.startswith("/*") and token.endswith("*/"):
                return Tree("comment", [_parse_block_comment(token, english, resolve_ambiguity=True)])
            return Tree("comment", [token])

        name = "cpp_error" if node.is_error else _RULE_NAMES.get(node.type, node.type)
        if node.type in _IDENTIFIER_NODES:
            token = Token("CPP_IDENTIFIER", source[start:end], start_pos=start, end_pos=end)
            identifier = Tree("identifier", [token])
            identifier.meta.cpp_name = token
            return identifier
        if node.child_count == 0:
            token = Token("CPP_TOKEN", source[start:end], start_pos=start, end_pos=end)
            return Tree(name, [token]) if node.is_named or node.is_error else token

        children = [convert(child) for child in node.children]
        fields = {}
        for index, child in enumerate(children):
            field = node.field_name_for_child(index)
            if field is not None:
                fields.setdefault(field, child)
        result = Tree(name, children)
        name_node = fields.get("declarator", fields.get("name"))
        symbol = getattr(name_node.meta, "cpp_name", None) if isinstance(name_node, Tree) else None
        if symbol is not None:
            result.meta.cpp_name = symbol
            if node.type in _DECLARATIONS:
                result.meta.attributes = {"symbol": symbol}

        edges = [
            RelationEdge(relation, fields[left], fields[right])
            for relation, left, right in _FIELD_RELATIONS.get(node.type, ())
            if left in fields and right in fields
        ]
        if symbol is not None and node.type == "function_definition":
            for relation, key in (("has_body", "body"), ("returns_type", "type")):
                if key in fields:
                    edges.append(RelationEdge(relation, symbol, fields[key]))
        result.meta.relations = tuple(edges)
        return result

    tree = Parser(_code_language(language)).parse(encoded)
    root = convert(tree.root_node)
    assert isinstance(root, Tree)
    return root if root.data == "translation_unit" else Tree("translation_unit", [root])
