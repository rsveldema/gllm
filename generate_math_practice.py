#!/usr/bin/env python3
"""Generate short arithmetic practice problems with varied operands."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "curriculum_qa" / "math_practice.jsonl"


def _records(question: str, expression: str, result: int) -> list[dict]:
    """Emit a calculate tool call plus the reply record carrying its result."""
    return [
        {
            "context": [], "question": question,
            "answer": f'<tool>{{"name":"calculate","arguments":{{"expression":"{expression}"}}}}</tool>',
            "epoch": -1, "output_type": "code",
        },
        {
            "context": [{
                "type": "tool_reply",
                "text": f"<reply><stdout>{result}</stdout><stderr></stderr><code>0</code></reply>",
            }],
            "question": question, "answer": str(result),
            "epoch": -1, "output_type": "prose",
        },
    ]


def original_records() -> list[dict]:
    rows = []
    for index in range(10):
        left = 320 + 57 * index
        right = 170 + 29 * index
        rows.extend(_records(f"What is {left} + {right}?", f"{left} + {right}", left + right))

        offset = index % 4
        numerator = 2 + offset
        denominator = numerator + 3
        value = (21 + 4 * (index // 4) + offset) * denominator
        rows.extend(_records(
            f"What is {numerator}/{denominator} of {value}? Give the result as a number.",
            f"{numerator} * {value} // {denominator}",
            numerator * (value // denominator),
        ))

        coefficient = 3 + index % 5
        x = 11 + index
        constant = 4 + index
        rows.extend(_records(
            f"Solve {coefficient} * x + {constant} = {coefficient * x + constant}. Give only the value of x.",
            f"({coefficient * x + constant} - {constant}) // {coefficient}",
            x,
        ))

        value = 200 + 100 * index
        percentage = 10 + 5 * index
        rows.extend(_records(
            f"An amount of {value} is reduced by {percentage} percent. What is the new amount?",
            f"{value} - {percentage} * {value} // 100",
            value - percentage * value // 100,
        ))

        length = 22 + index
        width = 7 + index
        rows.extend(_records(
            f"A rectangular mat is {length} centimeters long and {width} centimeters wide. What is its perimeter in centimeters?",
            f"2 * ({length} + {width})",
            2 * (length + width),
        ))
    return rows


def random_records(seed: int, variants_per_family: int = 3) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    seen = {row["question"] for row in original_records()}

    def append(builder) -> None:
        while True:
            question, expression, result = builder()
            if question not in seen:
                break
        seen.add(question)
        rows.extend(_records(question, expression, result))

    def addition() -> tuple[str, str, int]:
        left = rng.randint(100, 999)
        right = rng.randint(100, 999)
        return f"What is {left} + {right}?", f"{left} + {right}", left + right

    def fraction() -> tuple[str, str, int]:
        numerator = rng.randint(1, 9)
        denominator = rng.randint(numerator + 1, 12)
        whole = rng.randint(10, 150)
        value = denominator * whole
        return (
            f"What is {numerator}/{denominator} of {value}? Give the result as a number.",
            f"{numerator} * {value} // {denominator}",
            numerator * whole,
        )

    def equation() -> tuple[str, str, int]:
        coefficient = rng.randint(2, 9)
        x = rng.randint(5, 100)
        constant = rng.randint(1, 25)
        return (
            f"Solve {coefficient} * x + {constant} = {coefficient * x + constant}. Give only the value of x.",
            f"({coefficient * x + constant} - {constant}) // {coefficient}",
            x,
        )

    def percentage() -> tuple[str, str, int]:
        percent = rng.randint(1, 99)
        denominator = 100 // math.gcd(percent, 100)
        low = max(1, (100 + denominator - 1) // denominator)
        high = 999 // denominator
        value = denominator * rng.randint(low, high)
        return (
            f"An amount of {value} is reduced by {percent} percent. What is the new amount?",
            f"{value} - {percent} * {value} // 100",
            value - percent * value // 100,
        )

    def rectangle() -> tuple[str, str, int]:
        length = rng.randint(10, 99)
        width = rng.randint(3, 50)
        return (
            f"A rectangular mat is {length} centimeters long and {width} centimeters wide. What is its perimeter in centimeters?",
            f"2 * ({length} + {width})",
            2 * (length + width),
        )

    for _ in range(variants_per_family):
        for builder in (addition, fraction, equation, percentage, rectangle):
            append(builder)
    return rows


def records(seed: int = 20261213, per_family: int = 50) -> list[dict]:
    return original_records() + random_records(seed, per_family)


def main() -> None:
    rows = records()
    OUTPUT.write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )
    print(f"wrote {len(rows)} examples to {OUTPUT}")


if __name__ == "__main__":
    main()
