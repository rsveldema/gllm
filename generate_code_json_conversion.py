#!/usr/bin/env python3
"""Render Python and C++ JSON serialization examples with fresh data."""

from __future__ import annotations

import json
import random
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

ROOT = Path(__file__).resolve().parent
ENV = Environment(
    loader=FileSystemLoader(ROOT / "templates" / "code_json_conversion"),
    undefined=StrictUndefined,
    autoescape=False,
    keep_trailing_newline=False,
)
KINDS = ("integer", "list", "float", "string", "object")
WORDS = ("amber", "birch", "cedar", "delta", "ember", "forest", "granite", "harbor")
KEYS = ("count", "items", "ratio", "label", "total", "values", "weight", "title")


def _values(rng: random.Random, kind: str) -> dict[str, object]:
    integer_value = rng.randint(-999, 999)
    list_value = [rng.randint(-50, 50) for _ in range(rng.randint(2, 6))]
    float_value = rng.randint(-999, 999) / 10
    string_value = f"{rng.choice(WORDS)} {rng.choice(WORDS)}"
    integer_key, list_key, float_key, string_key = rng.sample(KEYS, 4)
    if kind == "integer":
        value: object = integer_value
    elif kind == "list":
        value = list_value
    elif kind == "float":
        value = float_value
    elif kind == "string":
        value = string_value
    else:
        value = {
            integer_key: integer_value,
            list_key: list_value,
            float_key: float_value,
            string_key: string_value,
        }
    json_text = json.dumps(value, separators=(",", ":"))
    display = json.dumps(value)
    descriptions = {
        "integer": f"the integer `{display}`",
        "list": f"the integer list `{display}`",
        "float": f"the floating-point number `{display}`",
        "string": f"the string `{display}`",
        "object": f"the object `{display}`",
    }
    cpp_literals = {
        "integer": str(integer_value),
        "list": f"std::vector<int>{{ {', '.join(map(str, list_value))} }}",
        "float": str(float_value),
        "string": f'"{string_value}"',
        "object": "",
    }
    return {
        "kind": kind,
        "value": value,
        "description": descriptions[kind],
        "json_text": json_text,
        "python_literal": repr(value),
        "python_json_literal": repr(json_text),
        "cpp_literal": cpp_literals[kind],
        "integer_value": integer_value,
        "list_values": ", ".join(map(str, list_value)),
        "float_value": float_value,
        "string_value": string_value,
        "integer_key": integer_key,
        "list_key": list_key,
        "float_key": float_key,
        "string_key": string_key,
    }


def _record(language: str, direction: str, values: dict[str, object]) -> dict[str, object]:
    language_key = "python" if language == "Python" else "cpp"
    suffix = "py" if language == "Python" else "cpp"
    question = ENV.get_template(f"{direction}.question.j2").render(
        language=language,
        **values,
    )
    answer = ENV.get_template(f"{language_key}_{direction}.{suffix}.j2").render(
        **values,
    )
    return {
        "context": [],
        "question": question,
        "answer": answer,
        "epoch": -1,
        "output_type": "code",
    }


def random_records(seed: int, variants_per_family: int = 3) -> list[dict[str, object]]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    rows = []
    for _ in range(variants_per_family):
        for language in ("Python", "C++"):
            for direction in ("serialize", "deserialize"):
                for kind in KINDS:
                    rows.append(_record(language, direction, _values(rng, kind)))
    return rows
