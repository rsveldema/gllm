"""Tree-sitter adapters for Python and Rust training sources."""

from functools import lru_cache

from lark import Token, Tree
from tree_sitter import Language, Node, Parser

from .tree_sitter_relations import annotate_tree_sitter


@lru_cache(maxsize=2)
def _language(name: str) -> Language:
    if name == "python":
        import tree_sitter_python

        return Language(tree_sitter_python.language())
    if name == "rust":
        import tree_sitter_rust

        return Language(tree_sitter_rust.language())
    raise ValueError(f"unsupported Tree-sitter language: {name}")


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
        result = Tree(name, children)
        annotate_tree_sitter(node, result, language, enumerate(children))
        return result

    root = convert(Parser(_language(language)).parse(encoded).root_node)
    if not isinstance(root, Tree):
        raise ValueError(f"Tree-sitter returned no {language} syntax tree")
    return root
