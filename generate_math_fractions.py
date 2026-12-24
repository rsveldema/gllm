#!/usr/bin/env python3
"""Render exact fraction arithmetic examples with fresh values each epoch."""

from __future__ import annotations

import math
import random
from fractions import Fraction
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

ROOT = Path(__file__).resolve().parent
ENV = Environment(
    loader=FileSystemLoader(ROOT / "templates" / "math_fractions"),
    undefined=StrictUndefined,
    autoescape=False,
)


def _record(question: str, result: Fraction) -> list[dict[str, object]]:
    answer = ENV.get_template("answer.j2").render(
        numerator=result.numerator,
        denominator=result.denominator,
    )
    return [{
        "context": [],
        "question": question,
        "answer": answer,
        "epoch": -1,
        "output_type": "prose",
    }]


def _proper_fraction(rng: random.Random) -> Fraction:
    denominator = rng.randint(3, 20)
    numerator = rng.randint(1, denominator - 1)
    return Fraction(numerator, denominator)


def _operation_record(rng: random.Random, operator: str) -> list[dict[str, object]]:
    template = ENV.get_template("operation.question.j2")
    while True:
        left = _proper_fraction(rng)
        right = _proper_fraction(rng)
        if left.denominator == right.denominator:
            continue
        if operator == "+":
            result = left + right
        else:
            if left <= right:
                left, right = right, left
            result = left - right
        if result.denominator != 1:
            break
    question = template.render(
        left_numerator=left.numerator,
        left_denominator=left.denominator,
        operator=operator,
        right_numerator=right.numerator,
        right_denominator=right.denominator,
    )
    return _record(question, result)


def _simplification_record(rng: random.Random) -> list[dict[str, object]]:
    template = ENV.get_template("simplify.question.j2")
    while True:
        denominator = rng.randint(3, 20)
        numerator = rng.randint(1, denominator - 1)
        if math.gcd(numerator, denominator) == 1:
            break
    result = Fraction(numerator, denominator)
    scale = rng.randint(2, 12)
    question = template.render(
        numerator=numerator * scale,
        denominator=denominator * scale,
    )
    return _record(question, result)


def _decimal_record(rng: random.Random) -> list[dict[str, object]]:
    question_template = ENV.get_template("decimal.question.j2")
    denominator = rng.choice((10, 100, 1000, 10000))
    while True:
        numerator = rng.randint(1, denominator - 1)
        if numerator % 10:
            break
    question = question_template.render(
        numerator=numerator,
        denominator=denominator,
    )
    expression = f"{numerator} / {denominator}"
    result = repr(numerator / denominator)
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
            "answer": result,
            "epoch": -1,
            "output_type": "prose",
        },
    ]


def random_records(seed: int, variants_per_family: int = 3) -> list[dict[str, object]]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    rows = []
    seen = set()
    builders = (
        lambda: _operation_record(rng, "+"),
        lambda: _operation_record(rng, "-"),
        lambda: _simplification_record(rng),
        lambda: _decimal_record(rng),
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
