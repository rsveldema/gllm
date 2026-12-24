"""Generate cmp and diff comparison QA records from Jinja2 templates.

File and directory names are resampled every epoch; flags and numeric
constants stay fixed so each record keeps its original command semantics.
"""

from __future__ import annotations

import random

from generate_unix_common import ENV, bare_name, file_name

KINDS = (
    "cmp_basic",
    "cmp_list",
    "cmp_silent",
    "cmp_skip",
    "diff_unified",
    "diff_dirs",
    "diff_whitespace",
    "diff_side_by_side",
)


def _pair(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"file_a": file_name(rng, used), "file_b": file_name(rng, used)}


def _dirs(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"dir_a": bare_name(rng, used), "dir_b": bare_name(rng, used)}


_SAMPLERS = {
    "cmp_basic": _pair,
    "cmp_list": _pair,
    "cmp_silent": _pair,
    "cmp_skip": _pair,
    "diff_unified": _pair,
    "diff_dirs": _dirs,
    "diff_whitespace": _pair,
    "diff_side_by_side": _pair,
}


def random_records(seed: int, variants_per_family: int = 1) -> list[dict]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set()
    question = ENV.get_template("unix_compare/question.j2")
    answer = ENV.get_template("unix_compare/answer.j2")
    rows: list[dict] = []
    for kind in KINDS:
        for _ in range(variants_per_family):
            variant = _SAMPLERS[kind](rng, used)
            rows.append({
                "context": [],
                "question": question.render(kind=kind, **variant).strip(),
                "answer": answer.render(kind=kind, **variant).strip(),
                "epoch": -1,
                "output_type": "code",
            })
    return rows
