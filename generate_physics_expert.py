#!/usr/bin/env python3
"""Generate grouped physics formula examples with disjoint held-out values."""

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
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
            output.append({
                "context": [{"type": "text", "text": f"{result} equals {left} {operator} {right}."}],
                "question": f"Given {left} is {first} and {right} is {second}, what is {result}?",
                "answer": str(answer),
                "output_type": "prose",
                "epoch": epoch,
            })
    return output


def random_records(seed: int, variants_per_family: int = 3) -> list[dict]:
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
            rows.append({
                "context": [{"type": "text", "text": f"{result} equals {left} {operator} {right}."}],
                "question": f"Given {left} is {first} and {right} is {second}, what is {result}?",
                "answer": str(answer),
                "output_type": "prose",
                "epoch": -1,
            })
    return rows


def knowledge_records(epoch: int) -> list[dict]:
    rows = []
    for context, question, answer in FORMULA_KNOWLEDGE:
        rows.append({
            "context": [{"type": "text", "text": context}],
            "question": question if epoch == 0 else f"According to the statement, {question[0].lower() + question[1:]}",
            "answer": answer,
            "output_type": "prose",
            "epoch": epoch,
        })
    return rows


def write(name: str, rows: list[dict]) -> None:
    path = ROOT / "curriculum_qa" / name
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


if __name__ == "__main__":
    write("physics_expert_train.jsonl", records(2, 100, 0) + knowledge_records(0))
    write("physics_expert_validation.jsonl", records(211, 20, -1) + knowledge_records(-1))
