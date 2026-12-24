#!/usr/bin/env python3
"""Generate mechanics formula and numeric examples from Jinja2 templates."""

from __future__ import annotations

import random
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

ROOT = Path(__file__).resolve().parent
_ENV = Environment(
    loader=FileSystemLoader(ROOT / "templates" / "physics_mechanics"),
    undefined=StrictUndefined,
    keep_trailing_newline=True,
    autoescape=False,
)
FAMILIES = (
    "displacement", "position", "west_displacement", "velocity", "final_velocity",
    "displacement_acceleration", "rest_final_speed", "braking_final_speed",
    "final_position", "rest_displacement", "kinematic_relation",
    "accelerated_final_speed", "force", "momentum", "momentum_numeric", "impulse",
    "work", "kinetic_energy", "potential_energy", "potential_numeric",
)
SYMBOLIC_FAMILIES = frozenset({
    "displacement", "position", "velocity", "final_velocity",
    "displacement_acceleration", "kinematic_relation", "force", "momentum",
    "impulse", "kinetic_energy", "potential_energy",
})


def _render(template: str, **values: object) -> str:
    return _ENV.get_template(template).render(**values).strip()


def _record(family: str, answer: int, **values: int) -> dict:
    return {
        "context": [],
        "question": _render("numeric.question.j2", family=family, **values),
        "answer": _render("answer.j2", answer=answer),
        "epoch": -1,
        "output_type": "prose",
    }


def _symbolic_record(family: str) -> dict:
    return {
        "context": [],
        "question": _render("symbolic.question.j2", family=family),
        "answer": _render("symbolic.answer.j2", family=family),
        "epoch": -1,
        "output_type": "code",
    }


def _numeric_record(family: str, rng: random.Random) -> dict:
    if family == "west_displacement":
        speed = rng.randint(2, 15)
        time = rng.randint(2, 12)
        return _record(family, -speed * time, speed=speed, time=time)
    if family == "rest_final_speed":
        acceleration = rng.randint(2, 6)
        time = rng.randint(2, 10)
        return _record(family, acceleration * time, acceleration=acceleration, time=time)
    if family == "braking_final_speed":
        while True:
            initial_speed = rng.randint(10, 25)
            deceleration = rng.randint(2, 6)
            time = rng.randint(2, 6)
            final_speed = initial_speed - deceleration * time
            if final_speed >= 0:
                return _record(
                    family, final_speed, initial_speed=initial_speed,
                    deceleration=deceleration, time=time,
                )
    if family == "final_position":
        initial_position = rng.randint(2, 15)
        velocity = rng.randint(2, 8)
        time = rng.randint(2, 10)
        return _record(
            family, initial_position + velocity * time,
            initial_position=initial_position, velocity=velocity, time=time,
        )
    if family == "rest_displacement":
        acceleration = 2 * rng.randint(1, 6)
        time = rng.randint(2, 10)
        return _record(
            family, acceleration * time * time // 2,
            acceleration=acceleration, time=time,
        )
    if family == "accelerated_final_speed":
        while True:
            initial_speed = rng.randint(2, 6)
            acceleration = rng.randint(1, 4)
            final_speed = rng.randint(initial_speed + 1, initial_speed + 12)
            numerator = final_speed * final_speed - initial_speed * initial_speed
            denominator = 2 * acceleration
            if numerator % denominator == 0 and numerator > 0:
                distance = numerator // denominator
                return _record(
                    family, final_speed, initial_speed=initial_speed,
                    acceleration=acceleration, distance=distance,
                )
    if family == "momentum_numeric":
        mass = rng.randint(2, 12)
        velocity = rng.randint(2, 8)
        return _record(family, mass * velocity, mass=mass, velocity=velocity)
    if family == "work":
        force = rng.randint(5, 20)
        distance = rng.randint(2, 12)
        return _record(family, force * distance, force=force, distance=distance)
    if family == "potential_numeric":
        mass = rng.randint(2, 8)
        height = rng.randint(2, 10)
        gravity = 2 * rng.randint(3, 6)
        return _record(
            family, mass * gravity * height,
            mass=mass, height=height, gravity=gravity,
        )
    raise ValueError(f"unknown numeric mechanics family: {family}")


def random_records(seed: int, variants_per_family: int = 1) -> list[dict]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    rows = []
    seen = set()
    for family in FAMILIES:
        if family in SYMBOLIC_FAMILIES:
            record = _symbolic_record(family)
            seen.add(record["question"])
            rows.append(record)
            continue
        for _ in range(variants_per_family):
            while True:
                record = _numeric_record(family, rng)
                if record["question"] not in seen:
                    break
            seen.add(record["question"])
            rows.append(record)
    return rows
