#!/usr/bin/env python3
"""Generate narrative physics structures with disjoint numeric holdouts."""

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TRAIN_SUBJECTS = ("cart", "train", "runner", "sled", "drone")
VALIDATION_SUBJECTS = ("wagon", "tram", "robot", "skater", "probe")
EXTRA_SUBJECTS = (
    "bicycle", "bus", "truck", "boat", "kart", "van", "cyclist", "rover",
    "shuttle", "skier", "glider", "ferry", "tramcar", "locomotive",
)
GENERATED_SUBJECTS = (*TRAIN_SUBJECTS, *EXTRA_SUBJECTS)


def numerical(start: int, count: int, epoch: int, subjects: tuple[str, ...]) -> list[dict]:
    rows = []
    for offset in range(count):
        value = start + offset
        other = 2 + offset % 8
        subject = subjects[offset % len(subjects)]
        cases = (
            (f"A {subject} travels {value * other} meters in {other} seconds at a constant speed. What is its speed in meters per second? Reply with just the number.", value),
            (f"A {subject} of mass {value} kilograms accelerates at {other} meters per second squared. What is the net force in newtons? Reply with just the number.", value * other),
            (f"A {subject} has a mass of {value} kilograms. What is its mass in grams? Reply with just the number.", value * 1000),
            (f"A {subject} speeds up from {value} to {value + other * 3} meters per second over {other} seconds. What is its average acceleration in meters per second squared? Reply with just the number.", 3),
        )
        rows.extend({"context": [], "question": question, "answer": str(answer), "epoch": epoch}
                    for question, answer in cases)
    return rows


def random_records(seed: int, variants_per_family: int = 3) -> list[dict]:
    rng = random.Random(seed)
    holdout = set(range(211, 231))
    values = [value for value in range(102, 1000) if value not in holdout]
    selected = rng.sample(values, min(len(values), variants_per_family))
    rows = []
    for value in selected:
        other = rng.randint(2, 12)
        subject = GENERATED_SUBJECTS[rng.randrange(len(GENERATED_SUBJECTS))]
        cases = (
            (f"A {subject} travels {value * other} meters in {other} seconds at a constant speed. What is its speed in meters per second? Reply with just the number.", value),
            (f"A {subject} of mass {value} kilograms accelerates at {other} meters per second squared. What is the net force in newtons? Reply with just the number.", value * other),
            (f"A {subject} has a mass of {value} kilograms. What is its mass in grams? Reply with just the number.", value * 1000),
            (f"A {subject} speeds up from {value} to {value + other * 3} meters per second over {other} seconds. What is its average acceleration in meters per second squared? Reply with just the number.", 3),
        )
        rows.extend({
            "context": [], "question": question, "answer": str(answer),
            "output_type": "prose", "epoch": -1,
        } for question, answer in cases)
    return rows


def units(epoch: int) -> list[dict]:
    cases = (
        (("time", "second", "kilogram", "second"),
         ("mass", "kilogram", "second", "kilogram"),
         ("length", "meter", "kilogram", "meter"))
        if epoch == 0 else
        (("time", "meter", "second", "second"),
         ("mass", "meter", "kilogram", "kilogram"),
         ("length", "second", "meter", "meter"))
    )
    return [{
        "context": [],
        "question": f"Which SI base unit measures {kind}, {first} or {second}? Reply with just the unit name.",
        "answer": answer,
        "output_type": "prose",
        "epoch": epoch,
    } for kind, first, second, answer in cases]


def write(name: str, rows: list[dict]) -> None:
    (ROOT / "curriculum_qa" / name).write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8",
    )


if __name__ == "__main__":
    write("physics_narrative_train.jsonl", numerical(3, 100, 0, TRAIN_SUBJECTS) + units(0))
    write("physics_narrative_validation.jsonl", numerical(211, 20, -1, VALIDATION_SUBJECTS) + units(-1))
