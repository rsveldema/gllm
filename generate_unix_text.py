"""Generate echo/printf/strings/locate/uniq/tee text-tool QA records.

File names and paths are resampled every epoch. Most records are fully
static (printed words, printf format escapes, the locate regex); their
text stays byte-exact in the templates.
"""

from __future__ import annotations

import random

from generate_unix_common import ENV, file_name

KINDS = (
    "echo_words",
    "echo_newline",
    "echo_no_newline",
    "echo_literal",
    "printf_zero_pad",
    "printf_float",
    "printf_files",
    "printf_table",
    "strings_path",
    "strings_min_length",
    "strings_offset",
    "strings_utf16",
    "locate_name",
    "locate_ignore_case",
    "locate_limit",
    "locate_regex",
    "uniq_basic",
    "uniq_count",
    "uniq_repeated",
    "uniq_unique",
    "tee_make_log",
    "tee_append",
    "tee_two_files",
    "tee_ignore",
)


def _none(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {}


def _one_file(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"file_a": file_name(rng, used)}


def _two_files(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"file_a": file_name(rng, used), "file_b": file_name(rng, used)}


def _three_files(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {
        "file_a": file_name(rng, used),
        "file_b": file_name(rng, used),
        "file_c": file_name(rng, used),
    }


_SAMPLERS = {
    "echo_words": _none,
    "echo_newline": _none,
    "echo_no_newline": _none,
    "echo_literal": _none,
    "printf_zero_pad": _none,
    "printf_float": _none,
    "printf_files": _three_files,
    "printf_table": _none,
    "strings_path": _one_file,
    "strings_min_length": _one_file,
    "strings_offset": _one_file,
    "strings_utf16": _one_file,
    "locate_name": _one_file,
    "locate_ignore_case": _one_file,
    "locate_limit": _none,
    "locate_regex": _none,
    "uniq_basic": _one_file,
    "uniq_count": _one_file,
    "uniq_repeated": _one_file,
    "uniq_unique": _one_file,
    "tee_make_log": _one_file,
    "tee_append": _one_file,
    "tee_two_files": _two_files,
    "tee_ignore": _one_file,
}


def random_records(seed: int, variants_per_family: int = 1) -> list[dict]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set()
    question = ENV.get_template("unix_text/question.j2")
    answer = ENV.get_template("unix_text/answer.j2")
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
