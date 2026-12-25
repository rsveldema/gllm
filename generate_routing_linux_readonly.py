"""Generate read-only workspace tool QA records from Jinja2 templates.

The former static corpus referenced paths under the deleted curriculum/
directory. This generator samples paths from the current repository every
epoch instead, keeping the same question shapes and tool schemas.
"""

from __future__ import annotations

import random
from pathlib import Path

from generate_unix_common import ENV

ROOT = Path(__file__).resolve().parent

KINDS = (
    "cat_read",
    "cat_contain",
    "cat_show",
    "cat_print",
    "awk_extract",
    "awk_column",
    "awk_position",
    "grep_find",
    "grep_search",
    "grep_show",
    "find_search",
    "find_named",
    "find_list",
    "find_in",
)

PATTERNS = (
    "[A-Z]{3,}", "class ", "TODO", "[0-9]+", "^$", "^def ", "^import ",
    "error", "^#", "[()]", "return",
)

_SKIP_DIRS = frozenset({
    ".git", ".pytest_cache", "__pycache__", "checkpoints", "node_modules",
    ".venv", "venv",
})

_FILES: list[str] | None = None
_DIRS: dict[str, list[str]] | None = None


def _repo_index() -> tuple[list[str], dict[str, list[str]]]:
    """Cached relative file paths and directory-to-file-name mapping.

    Root-level files stay out of the directory mapping: their parent renders
    as ".", which the find templates turn into "under .." (directory dot plus
    sentence period) or split mid-sentence, and the prose grammar rejects it.
    """
    global _FILES, _DIRS
    if _FILES is None:
        files: list[str] = []
        dirs: dict[str, list[str]] = {}
        for path in sorted(ROOT.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(ROOT)
            if any(part in _SKIP_DIRS for part in relative.parts):
                continue
            if path.suffix == ".pyc":
                continue
            files.append(relative.as_posix())
            parent = relative.parent.as_posix()
            if parent != ".":
                dirs.setdefault(parent, []).append(path.name)
        _FILES = files
        _DIRS = dirs
    return _FILES, _DIRS


def _record(kind: str, variant: dict[str, object]) -> dict:
    question = ENV.get_template("routing_linux_readonly/question.j2")
    answer = ENV.get_template("routing_linux_readonly/answer.j2")
    return {
        "context": [],
        "question": question.render(kind=kind, **variant).strip(),
        "answer": answer.render(kind=kind, **variant).strip(),
        "epoch": -1,
        "output_type": "code",
    }


def _sample_path(rng: random.Random) -> str:
    files, _ = _repo_index()
    return rng.choice(files)


def _sample_find(rng: random.Random) -> dict[str, str]:
    _, dirs = _repo_index()
    directory = rng.choice(sorted(dirs))
    names = dirs[directory]
    if names and rng.random() < 0.5:
        name = rng.choice(names)
    else:
        base = rng.choice(names) if names else "notes.txt"
        stem, dot, extension = base.rpartition(".")
        if not dot:
            name = base
        elif rng.random() < 0.5 or len(stem) < 2:
            name = f"*.{extension}"
        else:
            name = f"{stem[:2]}*.{extension}"
    return {"dir": directory, "name": name}


def _sample(kind: str, rng: random.Random) -> dict[str, object]:
    if kind.startswith("cat_"):
        return {"path": _sample_path(rng)}
    if kind.startswith("awk_"):
        return {"path": _sample_path(rng), "field": rng.randint(1, 5)}
    if kind.startswith("grep_"):
        return {"path": _sample_path(rng), "pattern": rng.choice(PATTERNS)}
    return _sample_find(rng)


def random_records(seed: int, variants_per_family: int = 1) -> list[dict]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    rows: list[dict] = []
    questions: set[str] = set()
    for kind in KINDS:
        for _ in range(variants_per_family):
            for _attempt in range(50):
                record = _record(kind, _sample(kind, rng))
                if record["question"] not in questions:
                    break
            questions.add(record["question"])
            rows.append(record)
    return rows
