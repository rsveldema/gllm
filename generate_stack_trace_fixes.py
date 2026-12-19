"""Generate Python stack-trace bug-fix QA records from Jinja2 templates."""

from __future__ import annotations

import random
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from generator_names import random_identifier

ROOT = Path(__file__).resolve().parent
_ENV = Environment(
    loader=FileSystemLoader(ROOT / "templates" / "stack_trace_fixes"),
    undefined=StrictUndefined,
    keep_trailing_newline=True,
    autoescape=False,
)
FAMILIES = ("key_error",)
_RESERVED = frozenset({
    "and", "as", "assert", "break", "class", "continue", "def", "del",
    "elif", "else", "except", "false", "finally", "for", "from", "global",
    "if", "import", "in", "is", "lambda", "none", "nonlocal", "not", "or",
    "pass", "raise", "return", "self", "true", "try", "while", "with",
    "yield",
})


def _name(rng: random.Random, used: set[str]) -> str:
    return random_identifier(rng, used, reserved=_RESERVED)


def _key_error_variant(rng: random.Random, used: set[str]) -> dict[str, str]:
    filename = f"{_name(rng, used)}.py"
    return {
        "fn": _name(rng, used),
        "caller": _name(rng, used),
        "data": _name(rng, used),
        "key": _name(rng, used),
        "missing": _name(rng, used),
        "filename": filename,
    }


def random_variants(
    seed: int, variants_per_family: int = 3,
) -> dict[str, list[dict[str, str]]]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set(_RESERVED)
    return {
        family: [_key_error_variant(rng, used) for _ in range(variants_per_family)]
        for family in FAMILIES
    }


def _render_records(
    variants: dict[str, list[dict[str, str]]],
) -> list[dict[str, object]]:
    question = _ENV.get_template("key_error.question.j2")
    traceback_template = _ENV.get_template("key_error.traceback.j2")
    answer_template = _ENV.get_template("key_error.answer.py.j2")
    output: list[dict[str, object]] = []
    for family_variants in variants.values():
        for variant in family_variants:
            output.append({
                "context": [{
                    "type": "stack_trace",
                    "text": traceback_template.render(**variant),
                }],
                "question": question.render().strip(),
                "answer": answer_template.render(**variant),
                "epoch": -1,
                "output_type": "code",
            })
    return output


def random_records(
    seed: int, variants_per_family: int = 3,
) -> list[dict[str, object]]:
    return _render_records(random_variants(seed, variants_per_family))
