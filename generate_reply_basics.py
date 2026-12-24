"""Generate tool-reply prose QA records from Jinja2 templates.

File and directory names are resampled every epoch; the reply envelope, tool
names, flags, and numeric constants stay fixed so each record keeps its
original semantics. The tool_reply context text is rendered from its own
template and is not stripped.
"""

from __future__ import annotations

import random

from generate_unix_common import ENV, bare_name, file_name

KINDS = (
    "count_lines",
    "count_lines_empty",
    "byte_count",
    "word_count",
    "wc_totals",
    "tail_lines",
    "tail_missing",
    "head_is_directory",
)


def _file(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"file_a": file_name(rng, used)}


def _pair(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"file_a": file_name(rng, used), "file_b": file_name(rng, used)}


def _nested(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {
        "dir_a": bare_name(rng, used),
        "dir_b": bare_name(rng, used),
        "file_a": file_name(rng, used),
    }


def _dir_file(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"dir_a": bare_name(rng, used), "file_a": file_name(rng, used)}


_SAMPLERS = {
    "count_lines": _file,
    "count_lines_empty": _file,
    "byte_count": _file,
    "word_count": _nested,
    "wc_totals": _pair,
    "tail_lines": _file,
    "tail_missing": _file,
    "head_is_directory": _dir_file,
}


def random_records(seed: int, variants_per_family: int = 1) -> list[dict]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set()
    question = ENV.get_template("reply_basics/question.j2")
    answer = ENV.get_template("reply_basics/answer.j2")
    context = ENV.get_template("reply_basics/context.j2")
    rows: list[dict] = []
    for kind in KINDS:
        for _ in range(variants_per_family):
            variant = _SAMPLERS[kind](rng, used)
            rows.append({
                "context": [
                    {"type": "tool_reply",
                     "text": context.render(kind=kind, **variant)}
                ],
                "question": question.render(kind=kind, **variant).strip(),
                "answer": answer.render(kind=kind, **variant).strip(),
                "epoch": -1,
                "output_type": "prose",
            })
    return rows
