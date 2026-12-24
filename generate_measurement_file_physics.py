#!/usr/bin/env python3
"""Generate file-read physics questions and structured tool replies."""

import json
import random
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

ROOT = Path(__file__).resolve().parent
_ENV = Environment(
    loader=FileSystemLoader(ROOT / "templates" / "physics_file_measurements"),
    undefined=StrictUndefined,
    keep_trailing_newline=True,
    autoescape=False,
)
FAMILIES = (
    ("distance", "speed", "time", "times"),
    ("displacement", "velocity", "time", "times"),
    ("weight", "mass", "gravitational acceleration", "times"),
    ("speed", "distance", "elapsed time", "divided by"),
    ("acceleration", "change in velocity", "elapsed time", "divided by"),
)


def _render(template: str, **values: object) -> str:
    return _ENV.get_template(template).render(**values).strip()


def _pair(
    family: int, result: str, left: str, right: str, operator: str,
    value: int, divisor: int, path: str, epoch: int,
) -> tuple[dict, dict]:
    if operator == "times":
        first, second, answer = value, divisor, value * divisor
    else:
        first, second, answer = value * divisor, divisor, value
    question = _render("question.j2", path=path, result=result)
    document = _render(
        "document.j2", left=left, right=right, result=result,
        first=first, second=second, operator=operator,
    )
    return (
        {
            "context": [], "question": question,
            "answer": _render("request.j2", path=path),
            "epoch": epoch, "output_type": "code",
        },
        {
            "context": [{"type": "tool_reply", "text": _render("reply.j2", document=document)}],
            "question": question, "answer": _render("answer.j2", answer=answer),
            "epoch": epoch, "output_type": "prose",
        },
    )


def examples(start: int, count: int, epoch: int) -> list[dict]:
    rows = []
    for family, (result, left, right, operator) in enumerate(FAMILIES):
        for offset in range(count):
            value = start + offset
            divisor = 2 + (offset % 7)
            path = f"measurements/case-{family}-{value}.txt"
            rows.extend(_pair(
                family, result, left, right, operator, value, divisor, path, epoch,
            ))
    return rows


def random_records(seed: int, variants_per_family: int = 3) -> list[dict]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    holdout = set(range(101, 106))
    candidates = [value for value in range(23, 1000) if value not in holdout]
    values = rng.sample(candidates, min(len(candidates), variants_per_family))
    rows = []
    for family, (result, left, right, operator) in enumerate(FAMILIES):
        for value in values:
            divisor = rng.randint(2, 12)
            folder = rng.choice(("measurements", "samples", "records"))
            path = f"{folder}/case-{family}-{value}.txt"
            rows.extend(_pair(
                family, result, left, right, operator, value, divisor, path, -1,
            ))
    return rows


def write(name: str, rows: list[dict]) -> None:
    (ROOT / "curriculum_qa" / name).write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8",
    )


if __name__ == "__main__":
    write("physics_file_measurements_validation.jsonl", examples(101, 5, -1))
