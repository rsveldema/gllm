"""Random identifier generation shared by synthetic coding-data generators.

Generated identifiers mix plain syllable names with snake_case, camelCase, and
PascalCase forms so epoch-by-epoch training varies naming styles and contained
types. Words rewritten by the prose patcher are excluded because the grammar
must see the original identifier unchanged.
"""

from __future__ import annotations

import random

from gllm.english_syntax import prose_patch_sources

LANGUAGE_KEYWORDS = frozenset({
    # C++ keywords, including alternative operator spellings.
    "alignas", "alignof", "and", "and_eq", "asm", "atomic_cancel",
    "atomic_commit", "atomic_noexcept", "auto", "bitand", "bitor", "bool",
    "break", "case", "catch", "char", "char8_t", "char16_t", "char32_t",
    "class", "co_await", "co_return", "co_yield", "compl", "concept",
    "const", "consteval", "constexpr", "constinit", "const_cast", "continue",
    "contract_assert", "decltype", "default", "delete", "do", "double",
    "dynamic_cast", "else", "enum", "explicit", "export", "extern", "false",
    "float", "for", "friend", "goto", "if", "inline", "int", "long",
    "mutable", "namespace", "new", "noexcept", "not", "not_eq", "nullptr",
    "operator", "or", "or_eq", "private", "protected", "public", "reflexpr",
    "register", "reinterpret_cast", "requires", "return", "short", "signed",
    "sizeof", "static", "static_assert", "static_cast", "struct", "switch",
    "synchronized", "template", "this", "thread_local", "throw", "true",
    "try", "typedef", "typeid", "typename", "union", "unsigned", "using",
    "virtual", "void", "volatile", "wchar_t", "while", "xor", "xor_eq",
    # Python keywords and soft keywords. Comparisons are case-insensitive below.
    "as", "assert", "async", "await", "def", "del", "elif", "except",
    "finally", "from", "global", "import", "in", "is", "lambda", "match",
    "none", "nonlocal", "pass", "raise", "self", "type", "with", "yield",
    "_",
})

_SYLLABLES = (
    "ba", "be", "bi", "bo", "ca", "ce", "co", "da", "de", "di", "do", "fa",
    "fe", "fi", "fo", "ga", "ge", "gi", "go", "ha", "he", "hi", "ho", "ka",
    "ke", "ki", "ko", "la", "le", "li", "lo", "ma", "me", "mi", "mo", "na",
    "ne", "ni", "no", "pa", "pe", "pi", "po", "ra", "re", "ri", "ro", "sa",
    "se", "si", "so", "ta", "te", "ti", "to", "va", "ve", "vi", "vo", "wa",
    "we", "wi", "wo", "za", "ze", "zi", "zo",
)
_LOWER_WORDS = (
    "value", "item", "items", "data", "key", "node", "list", "entry",
    "entries", "result", "state", "mode", "name", "text", "file", "index",
    "count", "record", "table", "buffer", "store", "handler", "reader",
    "writer", "parser", "builder", "manager", "service", "component",
    "strategy", "context", "proxy", "facade", "target", "source", "input",
    "output", "order", "root", "leaf", "label", "total", "header", "row",
    "column", "left", "right", "low", "high", "mid", "begin", "finish",
    "half", "goal", "place", "nearby", "done", "todo", "open", "close",
    "sort", "sorted", "search", "find", "insert", "lookup", "push", "pop",
    "peek", "contains", "graph", "scan", "samples", "scores", "side",
    "locate", "heap", "piece", "stream", "archive", "report", "write",
    "read", "append", "create", "empty", "path", "shape", "color", "theme",
    "status", "size", "measure", "describe", "run", "call", "build",
    "clone", "save", "restore", "handle", "transition", "execute",
    "request", "select", "selected", "current", "next", "initial",
    "visitor", "decorator", "adaptee", "subject", "product", "factory",
    "object", "owner", "config", "content", "report", "source", "target",
)
_CLASS_WORDS = (
    "Node", "Store", "Tree", "Map", "Set", "Queue", "Stack", "Deque",
    "Handler", "Context", "Value", "Item", "Manager", "Factory", "Builder",
    "Service", "Component", "Strategy", "State", "Proxy", "Facade", "Reader",
    "Writer", "Parser", "Record", "Result", "Buffer", "Table", "Product",
    "Visitor", "Decorator", "Adapter", "Subject", "Builder", "Memento",
)
_PROSE_SOURCES = prose_patch_sources()
_SAFE_LOWER_WORDS = tuple(word for word in _LOWER_WORDS if word not in _PROSE_SOURCES)


def _syllable_word(rng: random.Random) -> str:
    while True:
        count = rng.choice((2, 2, 3))
        word = "".join(rng.choice(_SYLLABLES) for _ in range(count))
        if word not in _PROSE_SOURCES:
            return word


def _pascal_syllable_word(rng: random.Random) -> str:
    count = rng.choice((2, 2, 3))
    return "".join(rng.choice(_SYLLABLES).capitalize() for _ in range(count))


def random_identifier(
    rng: random.Random,
    used: set[str],
    *,
    pascal: bool = False,
    reserved: frozenset[str] = frozenset(),
) -> str:
    while True:
        style = rng.random()
        if pascal:
            name = _pascal_syllable_word(rng)
            if style < 0.35:
                name += rng.choice(_CLASS_WORDS)
            elif style < 0.60:
                name = rng.choice(_CLASS_WORDS) + name
        else:
            word = _syllable_word(rng)
            if style < 0.25:
                name = word
            elif style < 0.45:
                name = f"{word}_{rng.choice(_SAFE_LOWER_WORDS)}"
            elif style < 0.62:
                name = f"{rng.choice(_SAFE_LOWER_WORDS)}_{word}"
            elif style < 0.80:
                second = _syllable_word(rng)
                name = f"{word}_{second}"
            elif style < 0.90:
                name = f"{rng.choice(_SAFE_LOWER_WORDS)}_{_syllable_word(rng)}"
            else:
                second = _syllable_word(rng).capitalize()
                name = f"{word}{second}"
        folded = name.casefold()
        if (
            folded not in used
            and folded not in LANGUAGE_KEYWORDS
            and folded not in reserved
        ):
            used.add(folded)
            return name
