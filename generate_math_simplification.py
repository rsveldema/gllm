#!/usr/bin/env python3
"""Render simplification rule examples with fresh letter values each epoch.

Each rule is presented as a question asking for the simplified form of an
expression and an answer giving the rule's result. Every letter renders
either as its symbol or as a concrete integer, independently per record, so
the model sees each rule in symbolic, numeric, and mixed forms.
"""

from __future__ import annotations

import random
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

ROOT = Path(__file__).resolve().parent
ENV = Environment(
    loader=FileSystemLoader(ROOT / "templates" / "math_simplification"),
    undefined=StrictUndefined,
    autoescape=False,
)


def _letter(rng: random.Random, symbol: str, low: int, high: int) -> str:
    """Render a letter as its symbol or as a concrete integer in [low, high]."""
    if rng.choice((True, False)):
        return symbol
    return str(rng.randint(low, high))


def _add_same_denominator(rng: random.Random) -> tuple[str, str]:
    a = _letter(rng, "a", 1, 9)
    b = _letter(rng, "b", 2, 9)
    c = _letter(rng, "c", 1, 9)
    return f"{a}/{b} + {c}/{b}", f"({a} + {c})/{b}"


def _subtract_same_denominator(rng: random.Random) -> tuple[str, str]:
    a = _letter(rng, "a", 1, 9)
    b = _letter(rng, "b", 2, 9)
    c = _letter(rng, "c", 1, 9)
    if a.isdigit() and c.isdigit() and int(a) < int(c):
        a, c = c, a
    return f"{a}/{b} - {c}/{b}", f"({a} - {c})/{b}"


def _different_denominators(rng: random.Random) -> tuple[str, str, str, str]:
    a = _letter(rng, "a", 1, 9)
    b = _letter(rng, "b", 2, 9)
    c = _letter(rng, "c", 1, 9)
    while True:
        d = _letter(rng, "d", 2, 9)
        if not (b.isdigit() and b == d):
            break
    return a, b, c, d


def _add_different_denominators(rng: random.Random) -> tuple[str, str]:
    a, b, c, d = _different_denominators(rng)
    return f"{a}/{b} + {c}/{d}", f"({a} * {d} + {c} * {b})/({b} * {d})"


def _subtract_different_denominators(rng: random.Random) -> tuple[str, str]:
    a, b, c, d = _different_denominators(rng)
    return f"{a}/{b} - {c}/{d}", f"({a} * {d} - {c} * {b})/({b} * {d})"


def _multiply_fractions(rng: random.Random) -> tuple[str, str]:
    a = _letter(rng, "a", 1, 9)
    b = _letter(rng, "b", 2, 9)
    c = _letter(rng, "c", 1, 9)
    d = _letter(rng, "d", 2, 9)
    return f"{a}/{b} * {c}/{d}", f"({a} * {c})/({b} * {d})"


def _factor_common_term(rng: random.Random) -> tuple[str, str]:
    x = _letter(rng, "x", 2, 9)
    operator = rng.choice(("+", "-"))
    return f"{x}^2 {operator} {x}", f"{x}*({x} {operator} 1)"


FAMILIES = (
    _add_same_denominator,
    _subtract_same_denominator,
    _add_different_denominators,
    _subtract_different_denominators,
    _multiply_fractions,
    _factor_common_term,
)


def _record(rng: random.Random, expression: str, result: str) -> dict[str, object]:
    question = ENV.get_template("question.j2").render(
        wording=rng.randrange(4),
        expression=expression,
    )
    answer = ENV.get_template("answer.j2").render(
        wording=rng.randrange(2),
        result=result,
    )
    return {
        "context": [],
        "question": question,
        "answer": answer,
        "epoch": -1,
        "output_type": "prose",
    }


def random_records(seed: int, variants_per_family: int = 3) -> list[dict[str, object]]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    rows = []
    seen = set()
    for _ in range(variants_per_family):
        for family in FAMILIES:
            while True:
                expression, result = family(rng)
                record = _record(rng, expression, result)
                if record["question"] not in seen:
                    break
            seen.add(record["question"])
            rows.append(record)
    return rows
