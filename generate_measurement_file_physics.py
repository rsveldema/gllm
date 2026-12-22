#!/usr/bin/env python3
"""Generate file-read physics questions and structured tool replies."""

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


def examples(start: int, count: int, epoch: int) -> list[dict]:
    rows = []
    for family, (result, left, right, operator) in enumerate(FAMILIES):
        for offset in range(count):
            value = start + offset
            divisor = 2 + (offset % 7)
            if operator == "times":
                first, second, answer = value, divisor, value * divisor
            else:
                first, second, answer = value * divisor, divisor, value
            path = f"measurements/case-{family}-{start + offset}.txt"
            question = f"Read {path} and determine {result}."
            document = f"{left} is {first}\n{right} is {second}\n{result} equals {left} {operator} {right}."
            rows.extend((
                {
                    "context": [], "question": question,
                    "answer": f'<tool>{{"name":"cat","arguments":{{"path":"{path}"}}}}</tool>',
                    "output_type": "prose",
                    "epoch": epoch,
                },
                {
                    "context": [{"type": "tool_reply", "text": f"<reply><stdout>{document}</stdout><stderr></stderr><code>0</code></reply>"}],
                    "question": question, "answer": str(answer), "epoch": epoch,
                },
            ))
    return rows


def random_records(seed: int, variants_per_family: int = 3) -> list[dict]:
    rng = random.Random(seed)
    holdout = set(range(101, 106))
    candidates = [value for value in range(23, 1000) if value not in holdout]
    values = rng.sample(candidates, min(len(candidates), variants_per_family))
    rows = []
    for family, (result, left, right, operator) in enumerate(FAMILIES):
        for value in values:
            divisor = rng.randint(2, 12)
            if operator == "times":
                first, second, answer = value, divisor, value * divisor
            else:
                first, second, answer = value * divisor, divisor, value
            folder = rng.choice(("measurements", "samples", "records"))
            path = f"{folder}/case-{family}-{value}.txt"
            question = f"Read {path} and determine {result}."
            document = f"{left} is {first}\n{right} is {second}\n{result} equals {left} {operator} {right}."
            rows.extend((
                {
                    "context": [], "question": question,
                    "answer": f'<tool>{{"name":"cat","arguments":{{"path":"{path}"}}}}</tool>',
                    "output_type": "code",
                    "epoch": -1,
                },
                {
                    "context": [{"type": "tool_reply", "text": f"<reply><stdout>{document}</stdout><stderr></stderr><code>0</code></reply>"}],
                    "question": question, "answer": str(answer),
                    "output_type": "prose", "epoch": -1,
                },
            ))
    return rows


def write(name: str, rows: list[dict]) -> None:
    (ROOT / "curriculum_qa" / name).write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8",
    )


if __name__ == "__main__":
    write("physics_file_measurements_train.jsonl", examples(3, 20, 0))
    write("physics_file_measurements_validation.jsonl", examples(101, 5, -1))
