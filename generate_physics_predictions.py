#!/usr/bin/env python3
"""Generate physics prediction word problems from Jinja2 templates."""

from __future__ import annotations

import random
from fractions import Fraction
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

ROOT = Path(__file__).resolve().parent
_ENV = Environment(
    loader=FileSystemLoader(ROOT / "templates" / "physics_predictions"),
    undefined=StrictUndefined,
    keep_trailing_newline=True,
    autoescape=False,
)
FAMILIES = ("position", "acceleration", "fall", "braking", "collision")
_ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
)
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


def _number_word(value: int | Fraction) -> str:
    if value < 0:
        return f"negative {_number_word(-value)}"
    if isinstance(value, Fraction):
        if value.denominator == 1:
            value = value.numerator
        elif value.denominator == 2:
            whole = value.numerator // 2
            return f"{_number_word(whole)} point five"
        else:
            raise ValueError(f"only integer and half-integer answers are supported: {value}")
    if value < 20:
        return _ONES[value]
    if value < 100:
        tens, ones = divmod(value, 10)
        return _TENS[tens] + (f"-{_ONES[ones]}" if ones else "")
    if value < 1000:
        hundreds, remainder = divmod(value, 100)
        text = f"{_ONES[hundreds]} hundred"
        return text + (f" {_number_word(remainder)}" if remainder else "")
    raise ValueError(f"number word support is limited to 999: {value}")


def _render(template: str, **values: object) -> str:
    return _ENV.get_template(template).render(**values).strip()


def _record(family: str, **values: int | Fraction) -> dict:
    words = {f"{key}_word": _number_word(value) for key, value in values.items()}
    values = {**values, **words}
    return {
        "context": [],
        "question": _render("question.j2", family=family, **values),
        "answer": _render("answer.j2", family=family, **values),
        "epoch": -1,
        "output_type": "prose",
    }


def _make_record(family: str, rng: random.Random) -> dict:
    if family == "position":
        while True:
            initial = rng.randint(12, 40)
            speed = rng.randint(2, 6)
            time = rng.randint(2, 5)
            distance = speed * time
            final = initial - distance
            if final > 0:
                return _record(
                    family, initial=initial, speed=speed, time=time,
                    distance=distance, final=final,
                )
    if family == "acceleration":
        acceleration = rng.randint(2, 6)
        time = rng.randint(2, 6)
        return _record(
            family, acceleration=acceleration, time=time, speed=acceleration * time,
        )
    if family == "fall":
        acceleration = 2 * rng.randint(4, 6)
        time = rng.randint(2, 5)
        final_speed = acceleration * time
        return _record(
            family, acceleration=acceleration, time=time, final_speed=final_speed,
            average_speed=final_speed // 2, distance=acceleration * time * time // 2,
        )
    if family == "braking":
        deceleration = rng.randint(2, 6)
        stop_time = rng.randint(1, 6)
        initial_speed = deceleration * stop_time
        average_speed = Fraction(initial_speed, 2)
        return _record(
            family, deceleration=deceleration, stop_time=stop_time,
            initial_speed=initial_speed, average_speed=average_speed,
            distance=average_speed * stop_time,
        )
    if family == "collision":
        while True:
            mass = rng.randint(2, 6)
            other_mass = rng.randint(1, 5)
            speed = rng.randint(2, 10)
            combined_mass = mass + other_mass
            momentum = mass * speed
            if momentum % combined_mass == 0:
                return _record(
                    family, mass=mass, other_mass=other_mass, speed=speed,
                    momentum=momentum, combined_mass=combined_mass,
                    shared_speed=momentum // combined_mass,
                )
    raise ValueError(f"unknown prediction family: {family}")


def random_records(seed: int, variants_per_family: int = 1) -> list[dict]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    rows = []
    seen = set()
    for _ in range(variants_per_family):
        for family in FAMILIES:
            while True:
                record = _make_record(family, rng)
                if record["question"] not in seen:
                    break
            seen.add(record["question"])
            rows.append(record)
    return rows
