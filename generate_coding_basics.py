"""Generate Python/C++ basic-value QA records from Jinja2 templates."""

from __future__ import annotations

import json
import random
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from generator_names import random_identifier

ROOT = Path(__file__).resolve().parent
_ENV = Environment(
    loader=FileSystemLoader(ROOT / "templates" / "coding_basics"),
    undefined=StrictUndefined,
    keep_trailing_newline=True,
    autoescape=False,
)
FAMILIES = ("len", "index", "range_count", "cpp_return")
_RESERVED = frozenset({
    "and", "as", "assert", "break", "class", "continue", "def", "del",
    "elif", "else", "except", "false", "finally", "for", "from", "global",
    "if", "import", "in", "int", "is", "lambda", "none", "nonlocal", "not",
    "or", "pass", "raise", "return", "self", "true", "try", "while", "with",
    "yield",
})


def _values(rng: random.Random, *, minimum: int = 1, maximum: int = 7) -> list[int]:
    size = rng.randint(minimum, maximum)
    return rng.sample(range(100), size)


def _len_variant(rng: random.Random) -> dict[str, object]:
    values = _values(rng)
    return {
        "values": values,
        "expression": f"len({values})",
        "answer": str(len(values)),
    }


def _index_variant(rng: random.Random) -> dict[str, object]:
    values = _values(rng, minimum=2, maximum=7)
    index = rng.randrange(len(values))
    return {
        "values": values,
        "index": index,
        "expression": f"{values}[{index}]",
        "answer": str(values[index]),
    }


def _range_count_variant(rng: random.Random) -> dict[str, object]:
    start = rng.randint(0, 5)
    stop = rng.randint(start + 1, 14)
    if rng.random() < 0.5:
        step = rng.randint(1, 4)
        count = max(0, (stop - start + step - 1) // step)
        arguments = f"{start}, {stop}, {step}"
    else:
        count = max(0, stop - start)
        arguments = f"{start}, {stop}"
    return {
        "range_arguments": arguments,
        "expression": f"len(range({arguments}))",
        "answer": str(count),
    }


def _cpp_return_variant(rng: random.Random, used: set[str]) -> dict[str, object]:
    left = rng.randint(1, 20)
    right = rng.randint(1, 20)
    return {
        "fn": random_identifier(rng, used, reserved=_RESERVED),
        "local": random_identifier(rng, used, reserved=_RESERVED),
        "left": left,
        "right": right,
        "expression": f"{left} + {right}",
        "answer": str(left + right),
    }


def random_variants(
    seed: int, variants_per_family: int = 3,
) -> dict[str, list[dict[str, object]]]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set(_RESERVED)
    output: dict[str, list[dict[str, object]]] = {
        family: [] for family in FAMILIES
    }
    for family in FAMILIES:
        for _ in range(variants_per_family):
            if family == "len":
                variant = _len_variant(rng)
                variant["question"] = _ENV.get_template("len.question.j2").render(**variant).strip()
            elif family == "index":
                variant = _index_variant(rng)
                variant["question"] = _ENV.get_template("index.question.j2").render(**variant).strip()
            elif family == "range_count":
                variant = _range_count_variant(rng)
                variant["question"] = _ENV.get_template("range_count.question.j2").render(**variant).strip()
            elif family == "cpp_return":
                variant = _cpp_return_variant(rng, used)
                variant["question"] = _ENV.get_template("cpp_return.question.j2").render(**variant).strip()
            else:
                raise ValueError(f"unknown coding basics family: {family}")
            output[family].append(variant)
    return output


def _tool_call(expression: str) -> str:
    payload = json.dumps(
        {"name": "calculate", "arguments": {"expression": expression}},
        separators=(",", ":"),
    )
    return f"<tool>{payload}</tool>"


def _records_for_variant(variant: dict[str, object]) -> list[dict[str, object]]:
    reply = (
        f"<reply><stdout>{variant['answer']}</stdout>"
        "<stderr></stderr><code>0</code></reply>"
    )
    return [
        {
            "context": [],
            "question": variant["question"],
            "answer": _tool_call(str(variant["expression"])),
            "epoch": -1,
            "output_type": "code",
        },
        {
            "context": [{"type": "tool_reply", "text": reply}],
            "question": variant["question"],
            "answer": str(variant["answer"]),
            "epoch": -1,
            "output_type": "prose",
        },
    ]


def random_records(
    seed: int, variants_per_family: int = 3,
) -> list[dict[str, object]]:
    variants = random_variants(seed, variants_per_family)
    return [
        record
        for family_variants in variants.values()
        for variant in family_variants
        for record in _records_for_variant(variant)
    ]
