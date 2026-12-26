"""Tree-sitter syntax features for JSONL completion records."""

from __future__ import annotations

import re
from functools import cache, lru_cache
from importlib import import_module
from pathlib import Path

from lark import Token, Tree
from tree_sitter import Language, Node, Parser

from .english_syntax import english_syntax, unfinished_english_syntax
from .parse_warnings import record_tree_sitter_fallback
from .parser import GrammarParser, ParseError
from .stack_trace import parse_stack_trace_tree
from .tree_sitter_relations import annotate_tree_sitter

_CODE_LANGUAGES = ("cpp", "c", "python", "rust", "java", "bash")
_MODULES = {name: f"tree_sitter_{name}" for name in (*_CODE_LANGUAGES, "json")}
_MODULES.update(prose="tree_sitter_markdown", prose_inline="tree_sitter_markdown")
_FENCE_LANGUAGES = {
    b"cpp": "cpp", b"c++": "cpp", b"cxx": "cpp",
    b"python": "python", b"py": "python",
    b"rust": "rust", b"rs": "rust",
}
CODE_LANGUAGES_BY_SUFFIX = {
    ".c": "c", ".h": "c", ".cpp": "cpp", ".hpp": "cpp", ".rs": "rust",
    ".py": "python", ".java": "java", ".sh": "bash",
}


@lru_cache(maxsize=1)
def _json_parser() -> GrammarParser:
    grammar = Path(__file__).resolve().parents[2] / "grammars" / "json.bnf"
    return GrammarParser.from_file(grammar)


@lru_cache(maxsize=1)
def _cpp_parser() -> GrammarParser:
    grammar = Path(__file__).resolve().parents[2] / "grammars" / "cpp_subset.bnf"
    return GrammarParser.from_file(grammar)


@cache
def _language(name: str) -> Language:
    module = import_module(_MODULES[name])
    return Language(module.inline_language() if name == "prose_inline" else module.language())


def _cpp_braced_default(node: Node) -> Node | None:
    # Tree-sitter represents a bare braced default as a compound literal
    # with a missing type. C++ allows the initializer list on its own here.
    if node.type != "compound_literal_expression" or not node.has_error:
        return None
    parent = node.parent
    if parent is None or parent.type != "optional_parameter_declaration":
        return None
    if parent.child_by_field_name("default_value") != node:
        return None
    literal_type = node.child_by_field_name("type")
    value = node.child_by_field_name("value")
    if (
        literal_type is not None
        and literal_type.is_missing
        and value is not None
        and value.type == "initializer_list"
        and all(child in (literal_type, value) or not child.has_error for child in node.children)
    ):
        return value
    return None


def _cpp_macro_statement(node: Node, source: str) -> bool:
    if node.type != "expression_statement" or not node.has_error:
        return False
    children = [child for child in node.children if child.type != "comment"]
    if len(children) != 2 or children[1].type != ";" or not children[1].is_missing:
        return False
    expression = children[0]
    function_like = expression.type == "call_expression"
    name = expression.child_by_field_name("function") if function_like else expression
    if expression.has_error or name is None or name.type != "identifier":
        return False
    identifier = re.escape(name.text.decode("utf-8"))
    suffix = r"\(" if function_like else r"(?=[ \t]|\r?$)"
    return re.search(rf"(?m)^[ \t]*#[ \t]*define[ \t]+{identifier}{suffix}", source) is not None


def _cpp_attributed_enum_name(node: Node) -> bool:
    if node.type != "type_identifier" or not node.is_missing:
        return False
    enum = node.parent
    if enum is None or enum.type != "enum_specifier" or enum.child_by_field_name("name") != node:
        return False
    declaration = enum.parent
    if declaration is None or declaration.type != "declaration":
        return False
    # Tree-sitter splits a scoped enum's leading attribute and body into
    # declaration children. Verify the enum shape with the attribute removed.
    prefix = re.match(rb"enum\s+(?:class|struct)\s+", declaration.text)
    if prefix is None:
        return False
    attributes = [child for child in declaration.named_children if child.type == "attribute_declaration"]
    if len(attributes) != 1 or attributes[0].start_byte != declaration.start_byte + prefix.end():
        return False
    end = attributes[0].end_byte - declaration.start_byte
    source = declaration.text[:prefix.end()] + declaration.text[end:]
    root = Parser(_language("cpp")).parse(source).root_node
    return (
        not root.has_error and len(root.named_children) == 1
        and root.named_children[0].type == "enum_specifier"
        and root.named_children[0].child_by_field_name("body") is not None
    )


def parse_tree(text: str, language: str) -> Node:
    root = Parser(_language(language)).parse(text.encode("utf-8")).root_node
    pending = [root]
    while pending:
        node = pending.pop()
        if language == "cpp" and _cpp_attributed_enum_name(node):
            continue
        if node.is_error or node.is_missing:
            row, column = node.start_point
            raise ParseError(f"invalid {language} syntax at line {row + 1}, column {column + 1}")
        if node.has_error:
            if language == "cpp" and _cpp_macro_statement(node, text):
                continue
            initializer = _cpp_braced_default(node) if language == "cpp" else None
            pending.extend([initializer] if initializer is not None else reversed(node.children))
    return root


def tool_payload(text: str) -> str:
    text = text.strip()
    if not text.startswith("<tool>") or not text.endswith("</tool>"):
        raise ParseError("expected one complete <tool> request")
    return text.removeprefix("<tool>").removesuffix("</tool>").strip()


TOOL_REPLY_START = "<reply>"
_REPLY_SECTIONS = re.compile(
    r"<reply><stdout>(?P<stdout>(?:(?!</stdout>).)*)</stdout>"
    r"<stderr>(?P<stderr>(?:(?!</stderr>).)*)</stderr><code>(?P<code>-?[0-9]+)</code></reply>",
    re.DOTALL,
)


def reply_sections(text: str) -> tuple[str, str, int]:
    """Split a tool reply envelope into stdout, stderr, and return code."""
    match = _REPLY_SECTIONS.fullmatch(text.strip())
    if match is None:
        raise ParseError(
            "expected one complete <reply> envelope with stdout, stderr, and code sections"
        )
    return match["stdout"], match["stderr"], int(match["code"])


def _reply_trees(text: str) -> tuple[Tree, ...]:
    stdout, stderr, return_code = reply_sections(text)
    sections = []
    for name, payload in (("stdout", stdout), ("stderr", stderr)):
        try:
            children: list[Tree | Token] = list(syntax_trees(payload, language="prose"))
        except ParseError:
            children = [Token("SYNTAX_TOKEN", payload)] if payload else []
        sections.append(Tree(f"reply_{name}", children))
    sections.append(Tree("reply_code", [Token("SYNTAX_TOKEN", str(return_code))]))
    return (Tree("reply_envelope", sections),)


_FORK_SEGMENT = re.compile(
    r"<fork>(?P<payload>(?:(?!</?fork>|<join>).)*)</fork>|(?P<join><join>)",
    re.DOTALL,
)


def _fork_trees(text: str) -> tuple[Tree, ...]:
    """Parse a fork/join envelope: fork branches hold JSON plans, the tail is prose."""
    branches: list[Tree] = []
    position = 0
    for match in _FORK_SEGMENT.finditer(text):
        if match.start() != position:
            raise ParseError(f"unexpected text between fork markers at offset {match.start()}")
        if match["join"]:
            tail = text[match.end():]
            try:
                tail_trees = list(syntax_trees(tail, language="prose")) if tail.strip() else []
            except ParseError as exc:
                raise ParseError(f"fork join tail: {exc}") from exc
            return (Tree("fork_envelope", [*branches, Tree("fork_join", tail_trees)]),)
        try:
            payload = syntax_trees(match["payload"], language="json")
        except ParseError as exc:
            raise ParseError(f"fork branch: {exc}") from exc
        branches.append(Tree("fork_branch", list(payload)))
        position = match.end()
    tail = text[position:]
    if tail.lstrip().startswith("<tool>"):
        return (Tree("fork_envelope", [*branches, *syntax_trees(tail)]),)
    raise ParseError("fork envelope must end with <join> or a <tool> request")


def code_language(text: str) -> str | None:
    if re.search(r"(?m)^\s*(?:async\s+def |def |from \S+ import |import \w+\s*$)", text):
        return "python"
    if re.search(
        r"(?m)^\s*class\s+\w+(?:\([^)]*\))?\s*:(?!\s*(?:public|private|protected)\b)",
        text,
    ):
        return "python"
    if re.search(r"\b(?:fn\s+\w+\s*\(|let\s+(?:mut\s+)?\w+\s*=)", text):
        return "rust"
    if re.search(r"(?m)^\s*(?:public\s+class |import\s+java\.)", text):
        return "java"
    if re.match(r"#![^\n]*\b(?:bash|sh)\b", text):
        return "bash"
    if re.search(r"(?m:^\s*#include\b)|\b(?:return|int|void|const|struct)\b[^\n]*[;{}]", text):
        return "cpp"
    if re.search(r"\b(?:class|struct)\s+\w+\s*(?::[^;{]*)?\{", text):
        return "cpp"
    return None


def _syntax_node(node: Node, language: str, source: str = "") -> Tree | Token:
    if language == "cpp":
        initializer = _cpp_braced_default(node)
        if initializer is not None:
            node = initializer
    macro_statement = language == "cpp" and _cpp_macro_statement(node, source)
    indexed_children = [
        (index, _syntax_node(child, language, source))
        for index, child in enumerate(node.children)
        if not (macro_statement and child.is_missing)
        and not (language == "cpp" and _cpp_attributed_enum_name(child))
    ]
    children = [child for _, child in indexed_children]
    if not children and node.type != "inline":
        token = Token("SYNTAX_TOKEN", node.text.decode("utf-8"))
        if not node.is_named:
            return token
        children.append(token)
    if language == "prose" and node.type == "inline":
        text = node.text.decode("utf-8")
        children.append(_syntax_node(parse_tree(text, "prose_inline"), "prose_inline"))
        children.extend(english_syntax(text))
    if language == "prose" and node.type == "fenced_code_block":
        info = node.child_by_field_name("info_string")
        tag = next((child for child in info.named_children if child.type == "language"), None) if info else None
        embedded_language = _FENCE_LANGUAGES.get(tag.text.lower()) if tag is not None else None
        if embedded_language is not None:
            content = next((child for child in node.named_children if child.type == "code_fence_content"), None)
            if content is not None:
                try:
                    children.extend(syntax_trees(content.text.decode("utf-8"), language=embedded_language))
                except ParseError:
                    # Incomplete snippets still have Markdown structure.
                    pass
    kind = "macro_expansion" if macro_statement else node.type
    tree = Tree(f"{language}_{kind}", children)
    annotate_tree_sitter(node, tree, language, indexed_children)
    return tree


@lru_cache(maxsize=2048)
def syntax_trees(text: str, *, language: str | None = None) -> tuple[Tree, ...]:
    if language == "json":
        return (_json_parser().parse(text).to_annotated_tree(),)
    if language == "stack_trace" or (
        language in {None, "code"}
        and "Traceback (most recent call last):" in text
    ):
        return (parse_stack_trace_tree(text),)
    if not text.strip():
        return ()
    if language == "cpp_excerpt":
        return (_cpp_parser().parse_cpp_excerpt(text),)
    if language == "c_excerpt":
        root = Parser(_language("c")).parse(text.encode("utf-8")).root_node
        return (_syntax_node(root, "c", text),)
    if language == "cpp_bnf":
        return (_cpp_parser().parse(text).to_annotated_tree(resolve_ambiguity=True),)
    if text.lstrip().startswith("<tool>"):
        root = parse_tree(tool_payload(text), "json")
        return (_syntax_node(root, "json"),)
    if text.lstrip().startswith(TOOL_REPLY_START):
        return _reply_trees(text)
    if text.lstrip().startswith("<fork>"):
        return _fork_trees(text)

    if language == "code":
        preferred = code_language(text)
        if preferred == "cpp":
            try:
                return syntax_trees(text, language="cpp_bnf")
            except ParseError as exc:
                record_tree_sitter_fallback(text, exc)
        if preferred is not None:
            return syntax_trees(text, language=preferred)
        for candidate in _CODE_LANGUAGES:
            try:
                return syntax_trees(text, language=candidate)
            except ParseError:
                continue
        raise ParseError(f"no code grammar matched {text.strip()[:100]!r}")

    if language is None:
        if re.fullmatch(r"[\w\s.+*/=()\-]+", text) and re.search(r"\d", text):
            try:
                return syntax_trees(text, language="python")
            except ParseError:
                pass
        if not any(character.isalnum() for character in text):
            raise ParseError(f"no prose grammar matched {text.strip()[:100]!r}")
        try:
            return (_syntax_node(parse_tree(text, "prose"), "prose", text),)
        except ParseError:
            routed = _non_prose_trees(text)
            if routed is not None:
                return routed
            raise
    return (_syntax_node(parse_tree(text, language), language, text),)


@lru_cache(maxsize=2048)
def unfinished_syntax_trees(
    text: str, *, language: str | None = None,
) -> tuple[Tree, ...]:
    """Parse a generated prefix, allowing only its final construct to be open."""
    if not text.strip():
        return ()
    selected = language
    if selected in {None, "prose"}:
        return unfinished_english_syntax(text)
    if selected == "code":
        selected = code_language(text)
        if selected is None:
            # Early code prefixes can be too short to identify.  Python's
            # recovery grammar gives identifiers and expressions useful
            # structure until a stronger language signal appears.
            selected = "python"
    if selected in {"cpp", "c", "cpp_bnf", "cpp_excerpt", "c_excerpt"}:
        return (_cpp_parser().parse_cpp_excerpt(
            text, language="c" if selected in {"c", "c_excerpt"} else "cpp",
        ),)
    if selected in {"python", "rust"}:
        return (_cpp_parser().parse_source_excerpt(text, language=selected),)
    if selected in _CODE_LANGUAGES:
        root = Parser(_language(selected)).parse(text.encode("utf-8")).root_node
        return (_syntax_node(root, selected, text),)
    # JSON and structured envelopes must stay strict: accepting a partial tool
    # request could turn incomplete output into an executable action.
    return syntax_trees(text, language=selected)


_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_SHELL_FLAG = re.compile(r"(?<!\S)--?[\w][\w=-]*")
_SYMBOLIC_EXPRESSION = re.compile(r"[\w\s.+*/=()\[\]^-]+")


def _non_prose_trees(text: str) -> tuple[Tree, ...] | None:
    """Route text that failed prose to code grammars when its shape is code.

    Each route is itself strict: the target grammar must fully accept the
    text, otherwise the original prose ParseError propagates.
    """
    stripped = text.strip()
    preferred = code_language(stripped)
    if preferred is not None:
        try:
            return syntax_trees(stripped, language=preferred)
        except ParseError:
            return None
    if _IDENTIFIER.fullmatch(stripped):
        try:
            return syntax_trees(stripped, language="code")
        except ParseError:
            return None
    if "\n" not in stripped and _SHELL_FLAG.search(stripped):
        try:
            return syntax_trees(stripped, language="bash")
        except ParseError:
            return None
    if (
        _SYMBOLIC_EXPRESSION.fullmatch(stripped)
        and re.search(r"\s[=*/^]\s|\w\s*=\s*\w", stripped)
    ):
        try:
            return syntax_trees(stripped, language="python")
        except ParseError:
            return None
    return None


def answer_language(question: str, answer: str) -> str | None:
    if question == "Complete the JSON.":
        return "json"
    if answer.lstrip().startswith(("<tool>", TOOL_REPLY_START)):
        return None
    if question == "Complete the code.":
        return "code"
    return code_language(answer)
