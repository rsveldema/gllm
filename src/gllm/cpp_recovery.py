"""Tree-sitter adapter for C and C++ source with incomplete code."""

from functools import lru_cache

from lark import Token, Tree
from tree_sitter import Language, Node, Parser
import tree_sitter_c
import tree_sitter_cpp

from .parser import GrammarParser, _parse_block_comment
from .tree_sitter_relations import C_IDENTIFIER_NODES, annotate_tree_sitter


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
        if node.type in C_IDENTIFIER_NODES:
            token = Token("CPP_IDENTIFIER", source[start:end], start_pos=start, end_pos=end)
            identifier = Tree("identifier", [token])
            annotate_tree_sitter(node, identifier, language, ())
            return identifier
        if node.child_count == 0:
            token = Token("CPP_TOKEN", source[start:end], start_pos=start, end_pos=end)
            return Tree(name, [token]) if node.is_named or node.is_error else token

        children = [convert(child) for child in node.children]
        result = Tree(name, children)
        annotate_tree_sitter(node, result, language, enumerate(children))
        return result

    tree = Parser(_code_language(language)).parse(encoded)
    root = convert(tree.root_node)
    assert isinstance(root, Tree)
    return root if root.data == "translation_unit" else Tree("translation_unit", [root])
