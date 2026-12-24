#!/usr/bin/env python3
"""Render mean, average, and median questions with fresh sets each epoch."""

from __future__ import annotations

import random
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

ROOT = Path(__file__).resolve().parent
ENV = Environment(
    loader=FileSystemLoader(ROOT / "templates" / "math_statistics"),
    undefined=StrictUndefined,
    autoescape=False,
    trim_blocks=True,
    lstrip_blocks=True,
)


def _record(
    rng: random.Random, statistic: str, values: list[int], result: int,
) -> list[dict[str, object]]:
    question = ENV.get_template("question.j2").render(
        wording=rng.randrange(2),
        statistic=statistic,
        noun=rng.choice(("numbers", "values")),
        values=", ".join(map(str, values)),
    )
    listed = ", ".join(map(str, values))
    if statistic in {"mean", "average"}:
        expression = f"({' + '.join(map(str, values))}) / {len(values)}"
    else:
        middle = len(values) // 2
        if len(values) % 2:
            expression = f"sorted([{listed}])[{middle}]"
        else:
            expression = (
                f"(sorted([{listed}])[{middle - 1}] + sorted([{listed}])[{middle}]) / 2"
            )
    return [
        {
            "context": [],
            "question": question,
            "answer": f'<tool>{{"name":"calculate","arguments":{{"expression":"{expression}"}}}}</tool>',
            "epoch": -1,
            "output_type": "code",
        },
        {
            "context": [{
                "type": "tool_reply",
                "text": f"<reply><stdout>{result}</stdout><stderr></stderr><code>0</code></reply>",
            }],
            "question": question,
            "answer": str(result),
            "epoch": -1,
            "output_type": "prose",
        },
    ]


def _mean_record(rng: random.Random, statistic: str) -> list[dict[str, object]]:
    while True:
        count = rng.randint(3, 10)
        target = rng.randint(12, 88)
        deviations = [rng.randint(-10, 10) for _ in range(count - 1)]
        deviations.append(-sum(deviations))
        values = [target + deviation for deviation in deviations]
        if min(values) >= 0 and max(values) <= 100 and len(set(values)) > 1:
            break
    rng.shuffle(values)
    assert sum(values) == target * count
    return _record(rng, statistic, values, target)


def _median_record(rng: random.Random) -> list[dict[str, object]]:
    while True:
        count = rng.randint(3, 10)
        values = sorted(rng.sample(range(0, 101), count))
        middle = count // 2
        if count % 2:
            result = values[middle]
            break
        if (values[middle - 1] + values[middle]) % 2 == 0:
            result = (values[middle - 1] + values[middle]) // 2
            break
    rng.shuffle(values)
    return _record(rng, "median", values, result)


def random_records(seed: int, variants_per_family: int = 3) -> list[dict[str, object]]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    rows = []
    seen = set()
    builders = (
        lambda: _mean_record(rng, "mean"),
        lambda: _mean_record(rng, "average"),
        lambda: _median_record(rng),
    )
    for _ in range(variants_per_family):
        for builder in builders:
            while True:
                records = builder()
                if records[0]["question"] not in seen:
                    break
            seen.add(records[0]["question"])
            rows.extend(records)
    return rows
