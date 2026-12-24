"""Generate tool-reply prose QA records from Jinja2 templates.

File and directory names are resampled every epoch; cmp/diff flags, byte
offsets, octal values, and line numbers stay fixed so each record keeps its
original comparison semantics. The tool_reply context text is rendered from
its own template and is not stripped.
"""

from __future__ import annotations

import random

from generate_unix_common import ENV, bare_name, file_name

KINDS = (
    "cmp_basic",
    "cmp_identical",
    "cmp_list",
    "cmp_silent",
    "cmp_status",
    "cmp_skip",
    "diff_unified",
    "diff_identical",
    "diff_dirs",
    "diff_whitespace",
    "diff_side_by_side",
    "diff_missing",
    "cmp_missing",
    "diff_dirs_missing",
    "diff_incomplete",
    "cmp_eof",
)


def _pair(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"file_a": file_name(rng, used), "file_b": file_name(rng, used)}


def _dirs(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"dir_a": bare_name(rng, used), "dir_b": bare_name(rng, used)}


def _diff_dirs(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {
        "dir_a": bare_name(rng, used),
        "dir_b": bare_name(rng, used),
        "file_a": file_name(rng, used),
        "file_b": file_name(rng, used),
    }


_SAMPLERS = {
    "cmp_basic": _pair,
    "cmp_identical": _pair,
    "cmp_list": _pair,
    "cmp_silent": _pair,
    "cmp_status": _pair,
    "cmp_skip": _pair,
    "diff_unified": _pair,
    "diff_identical": _pair,
    "diff_dirs": _diff_dirs,
    "diff_whitespace": _pair,
    "diff_side_by_side": _pair,
    "diff_missing": _pair,
    "cmp_missing": _pair,
    "diff_dirs_missing": _dirs,
    "diff_incomplete": _pair,
    "cmp_eof": _pair,
}


def random_records(seed: int, variants_per_family: int = 1) -> list[dict]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set()
    question = ENV.get_template("reply_compare/question.j2")
    answer = ENV.get_template("reply_compare/answer.j2")
    context = ENV.get_template("reply_compare/context.j2")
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
