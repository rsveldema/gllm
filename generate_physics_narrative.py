#!/usr/bin/env python3
"""Generate narrative physics examples from Jinja2 templates."""

import json
import random
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

ROOT = Path(__file__).resolve().parent
_ENV = Environment(
    loader=FileSystemLoader(ROOT / "templates" / "physics_narrative"),
    undefined=StrictUndefined,
    keep_trailing_newline=True,
    autoescape=False,
)
TRAIN_SUBJECTS = ("cart", "train", "runner", "sled", "drone")
VALIDATION_SUBJECTS = ("wagon", "tram", "robot", "skater", "probe")
EXTRA_SUBJECTS = (
    "bicycle", "bus", "truck", "boat", "kart", "van", "cyclist", "rover",
    "shuttle", "skier", "glider", "ferry", "tramcar", "locomotive",
)
GENERATED_SUBJECTS = (*TRAIN_SUBJECTS, *EXTRA_SUBJECTS)


def _render(template: str, **values: object) -> str:
    return _ENV.get_template(template).render(**values).strip()


def _record(family: str, answer: object, epoch: int, **values: object) -> dict:
    return {
        "context": [],
        "question": _render(f"{family}.question.j2", **values),
        "answer": _render("answer.j2", answer=answer),
        "epoch": epoch,
        "output_type": "prose",
    }


def _tool_records(question: str, expression: str, result: int, epoch: int) -> list[dict]:
    """Emit a calculate tool call plus the reply record carrying its result."""
    return [
        {
            "context": [], "question": question,
            "answer": f'<tool>{{"name":"calculate","arguments":{{"expression":"{expression}"}}}}</tool>',
            "epoch": epoch, "output_type": "code",
        },
        {
            "context": [{
                "type": "tool_reply",
                "text": f"<reply><stdout>{result}</stdout><stderr></stderr><code>0</code></reply>",
            }],
            "question": question, "answer": str(result),
            "epoch": epoch, "output_type": "prose",
        },
    ]


def _numerical_cases(value: int, other: int, subject: str, epoch: int) -> tuple[dict, ...]:
    rows = []
    rows.extend(_tool_records(
        _render("speed.question.j2", subject=subject, distance=value * other, time=other),
        f"{value * other} // {other}", value, epoch,
    ))
    rows.extend(_tool_records(
        _render("force.question.j2", subject=subject, mass=value, acceleration=other),
        f"{value} * {other}", value * other, epoch,
    ))
    rows.extend(_tool_records(
        _render("conversion.question.j2", subject=subject, mass=value),
        f"{value} * 1000", value * 1000, epoch,
    ))
    rows.extend(_tool_records(
        _render(
            "acceleration.question.j2", subject=subject,
            initial=value, final=value + other * 3, time=other,
        ),
        f"({value + other * 3} - {value}) // {other}", 3, epoch,
    ))
    return tuple(rows)


def numerical(start: int, count: int, epoch: int, subjects: tuple[str, ...]) -> list[dict]:
    rows = []
    for offset in range(count):
        value = start + offset
        other = 2 + offset % 8
        subject = subjects[offset % len(subjects)]
        rows.extend(_numerical_cases(value, other, subject, epoch))
    return rows


def random_records(seed: int, variants_per_family: int = 3) -> list[dict]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    holdout = set(range(211, 231))
    values = [value for value in range(102, 1000) if value not in holdout]
    selected = rng.sample(values, min(len(values), variants_per_family))
    rows = []
    for value in selected:
        other = rng.randint(2, 12)
        subject = GENERATED_SUBJECTS[rng.randrange(len(GENERATED_SUBJECTS))]
        rows.extend(_numerical_cases(value, other, subject, -1))
    # Keep the training phrasing distinct from the validation knowledge records.
    rows.extend({**record, "epoch": -1} for record in units(0))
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
    return [
        _record("unit", answer, epoch, kind=kind, first=first, second=second)
        for kind, first, second, answer in cases
    ]


def write(name: str, rows: list[dict]) -> None:
    (ROOT / "curriculum_qa" / name).write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8",
    )


if __name__ == "__main__":
    write("physics_narrative_validation.jsonl", numerical(211, 20, -1, VALIDATION_SUBJECTS) + units(-1))
