#!/usr/bin/env python3
"""Generate balanced calculator examples for multi-digit addition."""

from __future__ import annotations

import json
import random
from pathlib import Path


OUTPUT = Path(__file__).parent / "curriculum_qa" / "arithmetic_multidigit_addition.jsonl"

# These operand pairs belong exclusively to tests/score_questions.jsonl.  The
# generator covers the same shapes without leaking the held-out questions.
HELD_OUT = {
    (34, 56), (76, 45), (83, 27), (19, 63), (55, 38),
    (142, 39), (67, 58), (30, 75), (88, 13), (244, 68),
}


def calculator_pair(question: str, left: int, right: int) -> list[dict]:
    expression = f"{left} + {right}"
    call = (
        '<tool>{"name":"calculate","arguments":'
        f'{{"expression":"{expression}"}}}}</tool>'
    )
    reply = f"<reply><stdout>{left + right}</stdout><stderr></stderr><code>0</code></reply>"
    return [
        {"context": [], "question": question, "answer": call, "epoch": -1},
        {
            "context": [
                {"type": "tool_reply", "text": reply},
            ],
            "question": question,
            "answer": str(left + right),
            "output_type": "prose",
            "epoch": -1,
        },
    ]


def main() -> None:
    rng = random.Random(20261213)
    records: list[dict] = []
    shapes = ((10, 99, 1, 9), (10, 99, 10, 99),
              (100, 999, 10, 99), (100, 999, 100, 999))
    for shape_index, (left_min, left_max, right_min, right_max) in enumerate(shapes):
        pairs: set[tuple[int, int]] = set()
        while len(pairs) < 200:
            pair = (rng.randint(left_min, left_max), rng.randint(right_min, right_max))
            if pair not in HELD_OUT:
                pairs.add(pair)
        for index, (left, right) in enumerate(sorted(pairs)):
            question = (
                f"What is {left} + {right}?"
                if (index + shape_index) % 2 == 0
                else f"What is {left} plus {right}?"
            )
            records.extend(calculator_pair(question, left, right))

    OUTPUT.write_text(
        "".join(json.dumps(item, separators=(",", ":")) + "\n" for item in records),
        encoding="utf-8",
    )
    print(f"wrote {len(records)} examples to {OUTPUT}")


if __name__ == "__main__":
    main()
