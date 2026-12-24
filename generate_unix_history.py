"""Generate git history QA records from Jinja2 templates.

Each record pairs a fixed git command or greeting with a short conversational
history (exchange context entries).  File names mentioned inside the history
context are resampled every epoch; the git commands, greetings, and branch
names stay fixed so each record keeps its original semantics.
"""

from __future__ import annotations

import json
import random

from generate_unix_common import ENV, bare_name, file_name

KINDS = (
    "hist_clean_status",
    "hist_unstaged_status",
    "hist_short_untracked",
    "hist_clean_branch",
    "hist_branches_status",
    "hist_hello_unstaged_prose",
    "hist_hello_status",
    "hist_howareyou_status_short",
    "hist_clean_hello_status",
    "hist_hello_unstaged_status",
    "hist_clean_unstaged_status",
    "hist_clean_branch_prose",
    "hist_branches_status_2",
    "hist_branches_status_short",
    "hist_branches_hello_prose",
    "hist_diffstat_status",
    "hist_diffstat_status_short",
    "hist_diffstat_hello_prose",
    "hist_notes_status",
    "hist_notes_status_short",
    "hist_notes_hello_prose",
    "hist_rust_status",
    "hist_rust_status_short",
    "hist_rust_hello_prose",
    "cubed_untracked_status",
    "cubed_untracked_status_short",
    "cubed_untracked_hello_prose",
    "triangle_mass_status",
    "triangle_mass_status_short",
    "triangle_mass_hello_prose",
)

_PROSE = frozenset({
    "hist_hello_unstaged_prose",
    "hist_clean_branch_prose",
    "hist_branches_hello_prose",
    "hist_diffstat_hello_prose",
    "hist_notes_hello_prose",
    "hist_rust_hello_prose",
    "cubed_untracked_hello_prose",
    "triangle_mass_hello_prose",
})


def _none(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {}


def _readme(rng: random.Random, used: set[str]) -> dict[str, str]:
    """README.md mentioned in a history answer."""
    return {"file_a": file_name(rng, used, "md")}


def _short_untracked(rng: random.Random, used: set[str]) -> dict[str, str]:
    """Modified and untracked file names in a short status answer."""
    return {
        "file_a": file_name(rng, used, "cpp"),
        "file_b": file_name(rng, used, "txt"),
    }


def _diffstat(rng: random.Random, used: set[str]) -> dict[str, str]:
    """src/main.cpp path in a diff --stat answer."""
    return {"dir_a": bare_name(rng, used), "file_a": file_name(rng, used, "cpp")}


def _notes(rng: random.Random, used: set[str]) -> dict[str, str]:
    """notes.txt named in a history question."""
    return {"file_a": file_name(rng, used, "txt")}


def _rust(rng: random.Random, used: set[str]) -> dict[str, str]:
    """src/main.rs and src/lib.rs paths in a history answer."""
    return {
        "dir_a": bare_name(rng, used),
        "file_a": file_name(rng, used, "rs"),
        "file_b": file_name(rng, used, "rs"),
    }


def _cubed(rng: random.Random, used: set[str]) -> dict[str, str]:
    """README.md and notes.txt in a short status history answer."""
    return {
        "file_a": file_name(rng, used, "md"),
        "file_b": file_name(rng, used, "txt"),
    }


_SAMPLERS = {
    "hist_clean_status": _none,
    "hist_unstaged_status": _readme,
    "hist_short_untracked": _short_untracked,
    "hist_clean_branch": _none,
    "hist_branches_status": _none,
    "hist_hello_unstaged_prose": _readme,
    "hist_hello_status": _none,
    "hist_howareyou_status_short": _none,
    "hist_clean_hello_status": _none,
    "hist_hello_unstaged_status": _readme,
    "hist_clean_unstaged_status": _readme,
    "hist_clean_branch_prose": _none,
    "hist_branches_status_2": _none,
    "hist_branches_status_short": _none,
    "hist_branches_hello_prose": _none,
    "hist_diffstat_status": _diffstat,
    "hist_diffstat_status_short": _diffstat,
    "hist_diffstat_hello_prose": _diffstat,
    "hist_notes_status": _notes,
    "hist_notes_status_short": _notes,
    "hist_notes_hello_prose": _notes,
    "hist_rust_status": _rust,
    "hist_rust_status_short": _rust,
    "hist_rust_hello_prose": _rust,
    "cubed_untracked_status": _cubed,
    "cubed_untracked_status_short": _cubed,
    "cubed_untracked_hello_prose": _cubed,
    "triangle_mass_status": _none,
    "triangle_mass_status_short": _none,
    "triangle_mass_hello_prose": _none,
}


def random_records(seed: int, variants_per_family: int = 1) -> list[dict]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set()
    question = ENV.get_template("unix_history/question.j2")
    answer = ENV.get_template("unix_history/answer.j2")
    context = ENV.get_template("unix_history/context.j2")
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
