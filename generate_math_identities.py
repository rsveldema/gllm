#!/usr/bin/env python3
"""Render scalar and matrix identity examples with fresh values each epoch."""

from __future__ import annotations

import random
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

ROOT = Path(__file__).resolve().parent
ENV = Environment(
    loader=FileSystemLoader(ROOT / "templates" / "math_identities"),
    undefined=StrictUndefined,
    autoescape=False,
)

SCALAR_RULES = (
    ("zero_plus", lambda x: (0, "+", x, x)),
    ("plus_zero", lambda x: (x, "+", 0, x)),
    ("zero_minus", lambda x: (0, "-", x, -x)),
    ("minus_zero", lambda x: (x, "-", 0, x)),
    ("one_times", lambda x: (1, "*", x, x)),
    ("times_one", lambda x: (x, "*", 1, x)),
    ("divide_one", lambda x: (x, "/", 1, x)),
    ("times_zero", lambda x: (x, "*", 0, 0)),
    ("zero_times", lambda x: (0, "*", x, 0)),
)


def _record(question: str, answer: str) -> dict[str, object]:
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
    scalar_question = ENV.get_template("scalar.question.j2")
    scalar_answer = ENV.get_template("scalar.answer.j2")
    matrix_question = ENV.get_template("matrix.question.j2")
    matrix_answer = ENV.get_template("matrix.answer.j2")
    rows = []
    for _ in range(variants_per_family):
        values = rng.sample(range(2, 100), len(SCALAR_RULES))
        for (_, rule), x in zip(SCALAR_RULES, values, strict=True):
            left, operator, right, result = rule(x)
            rows.append(_record(
                scalar_question.render(left=left, operator=operator, right=right),
                scalar_answer.render(
                    negative=result < 0,
                    magnitude=abs(result),
                ),
            ))
        entries = rng.sample(range(2, 100), 4)
        matrix_values = dict(zip(("a", "b", "c", "d"), entries, strict=True))
        for identity_first in (True, False):
            rows.append(_record(
                matrix_question.render(
                    identity_first=identity_first,
                    **matrix_values,
                ),
                matrix_answer.render(),
            ))
    return rows
