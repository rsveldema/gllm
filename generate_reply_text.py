"""Generate tool-reply prose QA records from Jinja2 templates.

File, directory, and search-term names are resampled every epoch; the reply
envelope, tool names, flags, printed payloads, and numeric constants stay
fixed so each record keeps its original semantics. The tool_reply context
text is rendered from its own template and is not stripped.
"""

from __future__ import annotations

import random

from generate_unix_common import ENV, bare_name, file_name

KINDS = (
    "echo_hello",
    "echo_lines",
    "echo_no_newline",
    "echo_no_expand",
    "printf_zero_pad",
    "printf_float",
    "printf_files",
    "printf_header",
    "strings_binary",
    "strings_min_length",
    "strings_offsets",
    "strings_utf16",
    "locate_name",
    "locate_ignore_case",
    "locate_limit",
    "locate_regex",
    "uniq_consecutive",
    "uniq_count",
    "uniq_repeated",
    "uniq_unique",
    "tee_make",
    "tee_append",
    "tee_df",
    "tee_signal",
)


def _none(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {}


def _file(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"file_a": file_name(rng, used)}


def _trio(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {
        "file_a": file_name(rng, used),
        "file_b": file_name(rng, used),
        "file_c": file_name(rng, used),
    }


def _dir_bare(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"dir_a": bare_name(rng, used), "file_a": bare_name(rng, used)}


def _nested(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {
        "dir_a": bare_name(rng, used),
        "dir_b": bare_name(rng, used),
        "file_a": file_name(rng, used),
    }


def _locate_ci(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {
        "dir_a": bare_name(rng, used),
        "dir_b": bare_name(rng, used),
        "dir_c": bare_name(rng, used),
        "dir_d": bare_name(rng, used),
        "dir_e": bare_name(rng, used),
        "file_a": file_name(rng, used),
        "file_b": file_name(rng, used),
    }


def _locate_term(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {
        "name_a": bare_name(rng, used),
        "dir_a": bare_name(rng, used),
        "dir_b": bare_name(rng, used),
        "dir_c": bare_name(rng, used),
    }


def _tee_make(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {
        "file_a": file_name(rng, used),
        "file_b": file_name(rng, used),
        "file_c": file_name(rng, used),
        "file_d": bare_name(rng, used),
    }


def _tee_df(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {
        "file_a": file_name(rng, used),
        "file_b": file_name(rng, used),
        "dir_a": bare_name(rng, used),
        "file_c": bare_name(rng, used),
    }


_SAMPLERS = {
    "echo_hello": _none,
    "echo_lines": _none,
    "echo_no_newline": _none,
    "echo_no_expand": _none,
    "printf_zero_pad": _none,
    "printf_float": _none,
    "printf_files": _trio,
    "printf_header": _none,
    "strings_binary": _dir_bare,
    "strings_min_length": _file,
    "strings_offsets": _file,
    "strings_utf16": _file,
    "locate_name": _nested,
    "locate_ignore_case": _locate_ci,
    "locate_limit": _locate_term,
    "locate_regex": _none,
    "uniq_consecutive": _file,
    "uniq_count": _file,
    "uniq_repeated": _file,
    "uniq_unique": _file,
    "tee_make": _tee_make,
    "tee_append": _file,
    "tee_df": _tee_df,
    "tee_signal": _file,
}


def random_records(seed: int, variants_per_family: int = 1) -> list[dict]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set()
    question = ENV.get_template("reply_text/question.j2")
    answer = ENV.get_template("reply_text/answer.j2")
    context = ENV.get_template("reply_text/context.j2")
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
