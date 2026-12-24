#!/usr/bin/env python3
"""Generate physics practice questions from Jinja2 templates."""

from __future__ import annotations

import random
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

ROOT = Path(__file__).resolve().parent
_ENV = Environment(
    loader=FileSystemLoader(ROOT / "templates" / "physics_practice"),
    undefined=StrictUndefined,
    keep_trailing_newline=True,
    autoescape=False,
)


def _sample(rng: random.Random, low: int, high: int, count: int) -> list[int]:
    values = list(range(low, high + 1))
    if count > len(values):
        raise ValueError(f"cannot draw {count} distinct values from {low}..{high}")
    return rng.sample(values, count)


def _record(family: str, answer: int, **values: int) -> dict:
    question = _ENV.get_template(f"{family}.question.j2").render(**values).strip()
    answer_text = _ENV.get_template("answer.j2").render(answer=answer).strip()
    return {
        "context": [],
        "question": question,
        "answer": answer_text,
        "epoch": -1,
        "output_type": "prose",
    }


def random_records(seed: int, variants_per_family: int = 3) -> list[dict]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    rows = []

    for speed in _sample(rng, 2, 50, variants_per_family):
        time = rng.randint(2, 20)
        rows.append(_record("distance", speed * time, speed=speed, time=time))

    for mass in _sample(rng, 2, 50, variants_per_family):
        acceleration = rng.randint(2, 12)
        rows.append(_record(
            "force", mass * acceleration, mass=mass, acceleration=acceleration,
        ))

    for power in _sample(rng, 10, 200, variants_per_family):
        time = rng.randint(2, 30)
        rows.append(_record("energy", power * time, power=power, time=time))

    for resistance in _sample(rng, 2, 50, variants_per_family):
        current = rng.randint(1, 20)
        rows.append(_record(
            "voltage", resistance * current, resistance=resistance, current=current,
        ))

    for mass in _sample(rng, 2, 50, variants_per_family):
        speed = 2 * rng.randint(1, 15)
        rows.append(_record(
            "kinetic", mass * speed * speed // 2, mass=mass, speed=speed,
        ))

    return rows
