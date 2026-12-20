"""Generate Python try/except/raise examples from Jinja2 templates."""

from __future__ import annotations

import random
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from generator_names import random_identifier

ROOT = Path(__file__).resolve().parent
_ENV = Environment(
    loader=FileSystemLoader(ROOT / "templates" / "python_exceptions"),
    undefined=StrictUndefined,
    keep_trailing_newline=True,
    autoescape=False,
)
FAMILIES = ("try_except",)
_RESERVED = frozenset({
    "and", "as", "assert", "async", "await", "break", "class", "continue",
    "def", "del", "elif", "else", "except", "false", "finally", "for",
    "from", "global", "if", "import", "in", "is", "lambda", "none",
    "nonlocal", "not", "or", "pass", "raise", "return", "self", "true",
    "try", "while", "with", "yield",
})
_CALL_NAMES = (
    "foo", "bar", "zoo", "dummy", "alpha", "beta", "gamma", "delta",
    "helper", "worker",
)
_EXCEPTION_TYPES = (
    "ValueError", "TypeError", "KeyError", "IndexError", "RuntimeError",
    "ZeroDivisionError", "LookupError", "AttributeError", "OSError",
)


def _name(rng: random.Random, used: set[str]) -> str:
    return random_identifier(rng, used, reserved=_RESERVED)


def _try_except_variant(rng: random.Random, used: set[str]) -> dict[str, object]:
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
        family: [_try_except_variant(rng, used) for _ in range(variants_per_family)]
        for family in FAMILIES
    }


def _render_records(
    variants: dict[str, list[dict[str, object]]],
) -> list[dict[str, object]]:
    question_template = _ENV.get_template("try_except.question.j2")
    answer_template = _ENV.get_template("try_except.py.j2")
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
