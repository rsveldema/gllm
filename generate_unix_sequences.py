"""Generate multi-step tool sequence QA records from Jinja2 templates.

Each family walks a chain of dependent lookups: a pointer file names the next
path, whose reply names the one after that, until a final prose answer
summarizes the result.  Directory and file names are resampled every epoch so
the chain cannot be memorized; tool names, flags, and fixed phrases stay
byte-exact.
"""

from __future__ import annotations

import json
import random

from generate_unix_common import ENV, bare_name, file_name

KINDS = (
    "seq_release_find",
    "seq_release_status",
    "seq_release_report",
    "seq_release_done",
    "seq_dataset_find",
    "seq_dataset_read",
    "seq_dataset_count",
    "seq_dataset_done",
    "seq_handoff_find",
    "seq_handoff_read",
    "seq_handoff_checklist",
    "seq_handoff_done",
)

_PROSE = frozenset({
    "seq_release_done",
    "seq_dataset_done",
    "seq_handoff_done",
})


def _release_base(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {
        "dir_a": bare_name(rng, used),
        "file_a": file_name(rng, used, "txt"),
        "file_b": file_name(rng, used, "txt"),
    }


def _seq_release_find(rng: random.Random, used: set[str]) -> dict[str, str]:
    return _release_base(rng, used)


def _seq_release_status(rng: random.Random, used: set[str]) -> dict[str, str]:
    variant = _release_base(rng, used)
    variant["dir_b"] = bare_name(rng, used)
    return variant


def _seq_release_report(rng: random.Random, used: set[str]) -> dict[str, str]:
    variant = _seq_release_status(rng, used)
    variant["file_c"] = file_name(rng, used, "txt")
    return variant


def _seq_release_done(rng: random.Random, used: set[str]) -> dict[str, str]:
    variant = _seq_release_report(rng, used)
    # The prose answer names the release directory with a capitalized form.
    name = variant["dir_b"]
    variant["dir_b_title"] = name[:1].upper() + name[1:]
    return variant


def _seq_dataset_find(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {
        "dir_a": bare_name(rng, used),
        "file_a": file_name(rng, used, "txt"),
    }


def _seq_dataset_read(rng: random.Random, used: set[str]) -> dict[str, str]:
    variant = _seq_dataset_find(rng, used)
    variant["dir_b"] = bare_name(rng, used)
    return variant


def _seq_dataset_count(rng: random.Random, used: set[str]) -> dict[str, str]:
    variant = _seq_dataset_read(rng, used)
    variant.update({
        "dir_c": bare_name(rng, used),
        "dir_d": bare_name(rng, used),
        "file_b": file_name(rng, used, "csv"),
    })
    return variant


def _seq_dataset_done(rng: random.Random, used: set[str]) -> dict[str, str]:
    return _seq_dataset_count(rng, used)


def _seq_handoff_find(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {
        "dir_a": bare_name(rng, used),
        "file_a": file_name(rng, used, "txt"),
    }


def _seq_handoff_read(rng: random.Random, used: set[str]) -> dict[str, str]:
    variant = _seq_handoff_find(rng, used)
    variant.update({
        "dir_b": bare_name(rng, used),
        "file_b": file_name(rng, used, "txt"),
    })
    return variant


def _seq_handoff_checklist(rng: random.Random, used: set[str]) -> dict[str, str]:
    variant = _seq_handoff_read(rng, used)
    variant["file_c"] = file_name(rng, used, "txt")
    return variant


def _seq_handoff_done(rng: random.Random, used: set[str]) -> dict[str, str]:
    return _seq_handoff_checklist(rng, used)


_SAMPLERS = {
    "seq_release_find": _seq_release_find,
    "seq_release_status": _seq_release_status,
    "seq_release_report": _seq_release_report,
    "seq_release_done": _seq_release_done,
    "seq_dataset_find": _seq_dataset_find,
    "seq_dataset_read": _seq_dataset_read,
    "seq_dataset_count": _seq_dataset_count,
    "seq_dataset_done": _seq_dataset_done,
    "seq_handoff_find": _seq_handoff_find,
    "seq_handoff_read": _seq_handoff_read,
    "seq_handoff_checklist": _seq_handoff_checklist,
    "seq_handoff_done": _seq_handoff_done,
}


def random_records(seed: int, variants_per_family: int = 1) -> list[dict]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set()
    question = ENV.get_template("unix_sequences/question.j2")
    answer = ENV.get_template("unix_sequences/answer.j2")
    context = ENV.get_template("unix_sequences/context.j2")
    rows: list[dict] = []
    for kind in KINDS:
        for _ in range(variants_per_family):
            variant = _SAMPLERS[kind](rng, used)
            rows.append({
                "context": json.loads(context.render(kind=kind, **variant)),
                "question": question.render(kind=kind, **variant).strip(),
                "answer": answer.render(kind=kind, **variant).strip(),
                "epoch": -1,
                "output_type": "prose" if kind in _PROSE else "code",
            })
    return rows
