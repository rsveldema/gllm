"""Generate zip and gzip tool-reply QA records from Jinja2 templates.

Archive, file, and directory names are resampled every epoch; sizes, ratios,
and other numeric constants stay fixed so each record keeps its original
semantics. Names are shared across the context reply, question, and answer
via one variant dict per record.
"""

from __future__ import annotations

import random

from generate_unix_common import ENV, bare_name, file_name

KINDS = (
    "zip_create_dir",
    "zip_add_file",
    "zip_dir_max",
    "zip_exclude",
    "zip_missing_dir",
    "zip_list",
    "zip_extract_dir",
    "zip_extract_overwrite",
    "zip_extract_missing",
    "zcat_print",
    "zcat_no_suffix",
    "gzip_list",
    "gzip_test_ok",
    "gzip_test_bad",
)


def _empty(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {}


def _zip_dir_file(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {
        "archive": file_name(rng, used, "zip"),
        "dir": bare_name(rng, used),
        "file": file_name(rng, used, "txt"),
    }


def _file_zip(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {
        "file": file_name(rng, used, "txt"),
        "archive": file_name(rng, used, "zip"),
    }


def _dir_log(rng: random.Random, used: set[str]) -> dict[str, str]:
    # The archive name is derived from the directory name, as in the source.
    return {"dir": bare_name(rng, used), "file": file_name(rng, used, "log")}


def _zip_dir(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"archive": file_name(rng, used, "zip"), "dir": bare_name(rng, used)}


def _zip_two(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {
        "archive": file_name(rng, used, "zip"),
        "file_a": file_name(rng, used, "md"),
        "file_b": file_name(rng, used, "py"),
    }


def _zip_dir_file_md(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {
        "archive": file_name(rng, used, "zip"),
        "dir": bare_name(rng, used),
        "file": file_name(rng, used, "md"),
    }


def _zip_file_md(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"archive": file_name(rng, used, "zip"), "file": file_name(rng, used, "md")}


def _gzip(rng: random.Random, used: set[str]) -> dict[str, str]:
    # app.log.gz shape: the gzip name derives from its <name>.log entry.
    base = file_name(rng, used, "log")
    return {"gzip": f"{base}.gz", "entry": base}


_SAMPLERS = {
    "zip_create_dir": _zip_dir_file,
    "zip_add_file": _file_zip,
    "zip_dir_max": _dir_log,
    "zip_exclude": _zip_dir,
    "zip_missing_dir": _zip_dir,
    "zip_list": _zip_two,
    "zip_extract_dir": _zip_dir_file_md,
    "zip_extract_overwrite": _zip_file_md,
    "zip_extract_missing": _zip_dir_file_md,
    "zcat_print": _gzip,
    "zcat_no_suffix": _empty,
    "gzip_list": _gzip,
    "gzip_test_ok": _gzip,
    "gzip_test_bad": _gzip,
}


def random_records(seed: int, variants_per_family: int = 1) -> list[dict]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set()
    question = ENV.get_template("reply_archive/question.j2")
    answer = ENV.get_template("reply_archive/answer.j2")
    context = ENV.get_template("reply_archive/context.j2")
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
