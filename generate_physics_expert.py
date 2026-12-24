#!/usr/bin/env python3
"""Generate physics formula examples from Jinja2 templates."""

import json
import random
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

ROOT = Path(__file__).resolve().parent
_ENV = Environment(
    loader=FileSystemLoader(ROOT / "templates" / "physics_expert"),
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

FORMULA_KNOWLEDGE = (
    ("Mass-energy equivalence states that energy equals mass times the speed of light squared.",
     "Which formula expresses mass-energy equivalence?", "E = mc^2"),
    ("For an isolated system, total energy is conserved: its total amount remains constant although energy can change form.",
     "What remains constant in an isolated system?", "Total energy"),
    ("Newton's second law states that force equals mass times acceleration.",
     "Which formula is Newton's second law?", "F = ma"),
    ("Linear momentum equals mass times velocity.",
     "Which formula defines linear momentum?", "p = mv"),
    ("Kinetic energy equals one half times mass times velocity squared.",
     "Which formula defines kinetic energy?", "K = 1/2 * m * v^2"),
    ("Gravitational potential energy near Earth's surface equals mass times gravitational acceleration times height.",
     "Which formula gives near-surface gravitational potential energy?", "U = mgh"),
    ("Planck's relation states that photon energy equals Planck's constant times frequency.",
     "Which formula is Planck's relation?", "E = hf"),
)


def _render(template: str, **values: object) -> str:
    return _ENV.get_template(template).render(**values).strip()


def _record(context: str, question: str, answer: str, epoch: int) -> dict:
    return {
        "context": [{"type": "text", "text": context}],
        "question": question,
        "answer": answer,
        "epoch": epoch,
        "output_type": "prose",
    }


def _tool_records(
    context: str, question: str, expression: str, answer: str, epoch: int,
) -> list[dict]:
    """Emit a calculate tool call plus the reply record carrying its result."""
    return [
        {
            "context": [{"type": "text", "text": context}],
            "question": question,
            "answer": f'<tool>{{"name":"calculate","arguments":{{"expression":"{expression}"}}}}</tool>',
            "epoch": epoch,
            "output_type": "code",
        },
        {
            "context": [
                {"type": "text", "text": context},
                {
                    "type": "tool_reply",
                    "text": f"<reply><stdout>{answer}</stdout><stderr></stderr><code>0</code></reply>",
                },
            ],
            "question": question,
            "answer": answer,
            "epoch": epoch,
            "output_type": "prose",
        },
    ]


def _numeric_records(
    result: str, left: str, right: str, operator: str,
    first: int, second: int, answer: int, epoch: int,
) -> list[dict]:
    values = {
        "result": result, "left": left, "right": right, "operator": operator,
        "first": first, "second": second, "answer": answer,
    }
    expression = (
        f"{first} * {second}" if operator == "times" else f"{first} // {second}"
    )
    return _tool_records(
        _render("numeric/context.j2", **values),
        _render("numeric/question.j2", **values),
        expression,
        _render("numeric/answer.j2", **values),
        epoch,
    )


def records(start: int, count: int, epoch: int) -> list[dict]:
    output = []
    for result, left, right, operator in FAMILIES:
        for offset in range(count):
            a = start + offset
            b = 2 + offset % 9
            if operator == "times":
                first, second, answer = a, b, a * b
            else:
                first, second, answer = a * b, b, a
            output.extend(_numeric_records(
                result, left, right, operator, first, second, answer, epoch,
            ))
    return output


def random_records(seed: int, variants_per_family: int = 3) -> list[dict]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    holdout = set(range(211, 231))
    values = [value for value in range(102, 1000) if value not in holdout]
    sampled = rng.sample(values, min(len(values), variants_per_family * len(FAMILIES)))
    rows = []
    index = 0
    for result, left, right, operator in FAMILIES:
        for _ in range(variants_per_family):
            a = sampled[index % len(sampled)]
            index += 1
            b = rng.randint(2, 12)
            if operator == "times":
                first, second, answer = a, b, a * b
            else:
                first, second, answer = a * b, b, a
            rows.extend(_numeric_records(
                result, left, right, operator, first, second, answer, -1,
            ))
    # Keep the training phrasing distinct from the validation knowledge records.
    rows.extend({**record, "epoch": -1} for record in knowledge_records(0))
    return rows


def knowledge_records(epoch: int) -> list[dict]:
    rows = []
    for context, question, answer in FORMULA_KNOWLEDGE:
        if epoch != 0:
            question = f"According to the statement, {question[0].lower() + question[1:]}"
        rows.append(_record(
            _render("knowledge/context.j2", context=context),
            _render("knowledge/question.j2", question=question),
            _render("knowledge/answer.j2", answer=answer),
            epoch,
        ))
    return rows


def write(name: str, rows: list[dict]) -> None:
    path = ROOT / "curriculum_qa" / name
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


if __name__ == "__main__":
    write("physics_expert_validation.jsonl", records(211, 20, -1) + knowledge_records(-1))
