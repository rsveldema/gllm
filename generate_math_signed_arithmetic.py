#!/usr/bin/env python3
"""Render signed addition and multiplication examples with varied expressions."""

from __future__ import annotations

import random
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

ROOT = Path(__file__).resolve().parent
ENV = Environment(
    loader=FileSystemLoader(ROOT / "templates" / "math_signed_arithmetic"),
    undefined=StrictUndefined,
    autoescape=False,
    trim_blocks=True,
    lstrip_blocks=True,
)


def _signed_value(rng: random.Random) -> int:
    magnitude = rng.randint(1, 100)
    return magnitude if rng.choice((True, False)) else -magnitude


def _addition_expression(terms: list[int]) -> str:
    expression = str(terms[0])
    for term in terms[1:]:
        expression += f" + {term}" if term > 0 else f" - {abs(term)}"
    return expression


def _record(rng: random.Random, expression: str, result: int) -> list[dict[str, object]]:
    question = ENV.get_template("expression.question.j2").render(
        wording=rng.randrange(5),
        expression=expression,
    )
    return [
        {
            "context": [],
            "question": question,
            "answer": f'<tool>{{"name":"calculate","arguments":{{"expression":"{expression}"}}}}</tool>',
            "epoch": -1,
            "output_type": "code",
        },
        {
            "context": [{
                "type": "tool_reply",
                "text": f"<reply><stdout>{result}</stdout><stderr></stderr><code>0</code></reply>",
            }],
            "question": question,
            "answer": str(result),
            "epoch": -1,
            "output_type": "prose",
        },
    ]


def _mixed_signs(values: list[int]) -> bool:
    return any(value < 0 for value in values) and any(value > 0 for value in values)


def _addition_record(rng: random.Random) -> list[dict[str, object]]:
    while True:
        terms = [_signed_value(rng) for _ in range(rng.randint(2, 5))]
        if _mixed_signs(terms):
            break
    return _record(rng, _addition_expression(terms), sum(terms))


def _multiplication_record(rng: random.Random) -> list[dict[str, object]]:
    left = rng.randint(1, 30)
    right = -rng.randint(1, 30)
    if rng.choice((True, False)):
        left, right = right, left
    return _record(rng, f"{left} * {right}", left * right)


def _mixed_record(rng: random.Random) -> list[dict[str, object]]:
    while True:
        left = _signed_value(rng)
        right = _signed_value(rng)
        additions = [_signed_value(rng) for _ in range(rng.randint(1, 4))]
        if _mixed_signs([left, right, *additions]):
            break
    expression = _addition_expression([left * right, *additions])
    expression = expression.replace(str(left * right), f"{left} * {right}", 1)
    return _record(rng, expression, left * right + sum(additions))


def random_records(seed: int, variants_per_family: int = 3) -> list[dict[str, object]]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    rows = []
    seen = set()
    builders = (
        lambda: _addition_record(rng),
        lambda: _multiplication_record(rng),
        lambda: _mixed_record(rng),
    )
    for _ in range(variants_per_family):
        for builder in builders:
            while True:
                records = builder()
                if records[0]["question"] not in seen:
                    break
            seen.add(records[0]["question"])
            rows.extend(records)
    return rows
