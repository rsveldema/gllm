"""Generate workspace file and git tool-reply QA records from Jinja2 templates.

File, directory, script, and branch names are resampled every epoch; line
numbers, counts, and other numeric constants stay fixed so each record keeps
its original semantics. Names are shared across the context reply, question,
and answer via one variant dict per record.
"""

from __future__ import annotations

import random

from generate_unix_common import ENV, bare_name, file_name

KINDS = (
    "cat_two_lines",
    "cat_missing",
    "cat_directory",
    "cat_too_large",
    "sed_replace_ok",
    "sed_no_match",
    "sed_missing",
    "awk_fields",
    "awk_empty",
    "awk_missing",
    "awk_field5",
    "grep_errors",
    "grep_none",
    "find_named",
    "find_pattern",
    "python_hello_ok",
    "python_hello_err",
    "python_missing",
    "python_count",
    "git_status_clean",
    "git_status_dirty",
    "git_status_compact",
    "git_branch",
    "git_branch_list",
    "git_untracked",
    "git_modified",
    "git_diff_empty",
    "git_staged",
    "git_not_repo",
    "git_log",
)


def _empty(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {}


def _file_txt(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"file": file_name(rng, used, "txt")}


def _dir(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"dir": bare_name(rng, used)}


def _file_log(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"file": file_name(rng, used, "log")}


def _file_tsv(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"file": file_name(rng, used, "tsv")}


def _two_logs(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {
        "file_a": file_name(rng, used, "log"),
        "file_b": file_name(rng, used, "log"),
    }


def _dir_file_py(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"dir": bare_name(rng, used), "file": file_name(rng, used, "py")}


def _script_py(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"script": file_name(rng, used, "py")}


def _branch(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"branch": bare_name(rng, used)}


def _branch_two_files(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {
        "branch": bare_name(rng, used),
        "file_a": file_name(rng, used, "md"),
        "file_b": file_name(rng, used, "txt"),
    }


def _md_txt(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {
        "file_a": file_name(rng, used, "md"),
        "file_b": file_name(rng, used, "txt"),
    }


def _branch_list(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {
        "branch_a": bare_name(rng, used),
        "branch_b": bare_name(rng, used),
        "branch_c": bare_name(rng, used),
        "remote": bare_name(rng, used),
    }


def _untracked(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {
        "file_a": file_name(rng, used, "txt"),
        "dir": bare_name(rng, used),
        "file_b": file_name(rng, used, "csv"),
    }


def _md_py(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {
        "file_a": file_name(rng, used, "md"),
        "file_b": file_name(rng, used, "py"),
    }


def _staged(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"file": file_name(rng, used, "md")}


_SAMPLERS = {
    "cat_two_lines": _file_txt,
    "cat_missing": _file_txt,
    "cat_directory": _dir,
    "cat_too_large": _file_log,
    "sed_replace_ok": _file_txt,
    "sed_no_match": _file_txt,
    "sed_missing": _file_txt,
    "awk_fields": _file_tsv,
    "awk_empty": _file_tsv,
    "awk_missing": _file_tsv,
    "awk_field5": _file_tsv,
    "grep_errors": _two_logs,
    "grep_none": _empty,
    "find_named": _dir_file_py,
    "find_pattern": _empty,
    "python_hello_ok": _script_py,
    "python_hello_err": _script_py,
    "python_missing": _script_py,
    "python_count": _script_py,
    "git_status_clean": _branch,
    "git_status_dirty": _branch_two_files,
    "git_status_compact": _md_txt,
    "git_branch": _branch,
    "git_branch_list": _branch_list,
    "git_untracked": _untracked,
    "git_modified": _md_py,
    "git_diff_empty": _empty,
    "git_staged": _staged,
    "git_not_repo": _empty,
    "git_log": _empty,
}


def random_records(seed: int, variants_per_family: int = 1) -> list[dict]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set()
    question = ENV.get_template("reply_workspace/question.j2")
    answer = ENV.get_template("reply_workspace/answer.j2")
    context = ENV.get_template("reply_workspace/context.j2")
    rows: list[dict] = []
    for kind in KINDS:
        for _ in range(variants_per_family):
            variant = _SAMPLERS[kind](rng, used)
            rows.append({
                "context": [{
                    "type": "tool_reply",
                    "text": context.render(kind=kind, **variant),
                }],
                "question": question.render(kind=kind, **variant).strip(),
                "answer": answer.render(kind=kind, **variant).strip(),
                "epoch": -1,
                "output_type": "prose",
            })
    return rows
