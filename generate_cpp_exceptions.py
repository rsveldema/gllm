"""Generate C++ try/catch/throw examples from Jinja2 templates."""

from __future__ import annotations

import random
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from generator_names import random_identifier

ROOT = Path(__file__).resolve().parent
_ENV = Environment(
    loader=FileSystemLoader(ROOT / "templates" / "cpp_exceptions"),
    undefined=StrictUndefined,
    keep_trailing_newline=True,
    autoescape=False,
)
FAMILIES = ("try_catch",)
_RESERVED = frozenset({
    "alignas", "alignof", "and", "and_eq", "asm", "auto", "bitand", "bitor",
    "bool", "break", "case", "catch", "char", "char16_t", "char32_t", "class",
    "compl", "concept", "const", "consteval", "constexpr", "constinit",
    "const_cast", "continue", "co_await", "co_return", "co_yield", "decltype",
    "default", "delete", "do", "double", "dynamic_cast", "else", "enum",
    "explicit", "export", "extern", "false", "float", "for", "friend", "goto",
    "if", "inline", "int", "long", "mutable", "namespace", "new", "noexcept",
    "not", "not_eq", "nullptr", "operator", "or", "or_eq", "private",
    "protected", "public", "register", "reinterpret_cast", "requires", "return",
    "short", "signed", "sizeof", "static", "static_assert", "static_cast",
    "struct", "switch", "template", "this", "thread_local", "throw", "true",
    "try", "typedef", "typeid", "typename", "union", "unsigned", "using",
    "virtual", "void", "volatile", "wchar_t", "while", "xor", "xor_eq", "as",
    "assert", "async", "await", "def", "del", "elif", "except", "finally",
    "from", "global", "import", "in", "is", "lambda", "none", "nonlocal",
    "pass", "raise", "self", "with", "yield",
})
_CALL_NAMES = (
    "foo", "bar", "zoo", "dummy", "alpha", "beta", "gamma", "delta",
    "helper", "worker",
)
_EXCEPTION_TYPES = (
    "std::runtime_error", "std::logic_error", "std::invalid_argument",
    "std::out_of_range", "std::domain_error", "std::range_error",
    "std::overflow_error", "std::underflow_error",
)


def _name(rng: random.Random, used: set[str]) -> str:
    return random_identifier(rng, used, reserved=_RESERVED)


def _try_catch_variant(rng: random.Random, used: set[str]) -> dict[str, object]:
    count = rng.randint(2, 4)
    calls = rng.sample(_CALL_NAMES, count)
    caught, raised = rng.sample(_EXCEPTION_TYPES, 2)
    return {
        "fn": _name(rng, used),
        "param": _name(rng, used),
        "local": _name(rng, used),
        "error_local": _name(rng, used),
        "calls": calls,
        "caught_exception": caught,
        "raised_exception": raised,
    }


def random_variants(
    seed: int, variants_per_family: int = 3,
) -> dict[str, list[dict[str, object]]]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set(_RESERVED)
    return {
        family: [_try_catch_variant(rng, used) for _ in range(variants_per_family)]
        for family in FAMILIES
    }


def _render_records(
    variants: dict[str, list[dict[str, object]]],
) -> list[dict[str, object]]:
    question_template = _ENV.get_template("try_catch.question.j2")
    answer_template = _ENV.get_template("try_catch.cpp.j2")
    output: list[dict[str, object]] = []
    for family_variants in variants.values():
        for variant in family_variants:
            output.append({
                "context": [],
                "question": question_template.render(**variant),
                "answer": answer_template.render(**variant),
                "epoch": -1,
                "output_type": "code",
            })
    return output


def random_records(
    seed: int, variants_per_family: int = 3,
) -> list[dict[str, object]]:
    return _render_records(random_variants(seed, variants_per_family))
