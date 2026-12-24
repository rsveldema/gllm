"""Generate zip/unzip/zcat archive QA records from Jinja2 templates.

Archive names are resampled every epoch and keep their original suffix
kind: zip names keep .zip, gzip names keep .gz, and the zcat -f record
keeps a name without any gzip suffix. Directories and member file names
are resampled as well; flags and fixed phrases stay byte-exact.
"""

from __future__ import annotations

import random

from generate_unix_common import ENV, bare_name, file_name

KINDS = (
    "zip_directory",
    "zip_add_file",
    "zip_compress",
    "zip_exclude",
    "unzip_list",
    "unzip_directory",
    "unzip_overwrite",
    "unzip_member",
    "zcat_plain",
    "zcat_forced",
    "zcat_list",
    "zcat_test",
)


def _zip_dir(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"file_a": file_name(rng, used, "zip"), "dir_a": bare_name(rng, used)}


def _zip_file(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"file_a": file_name(rng, used, "zip"), "file_b": file_name(rng, used)}


def _zip_only(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"file_a": file_name(rng, used, "zip")}


def _zip_dir_plain(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"file_a": file_name(rng, used, "zip"), "dir": bare_name(rng, used)}


def _gz_only(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"file_a": file_name(rng, used, "gz")}


def _plain_only(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"file_a": file_name(rng, used, "")}


_SAMPLERS = {
    "zip_directory": _zip_dir,
    "zip_add_file": _zip_file,
    "zip_compress": _zip_dir,
    "zip_exclude": _zip_dir,
    "unzip_list": _zip_only,
    "unzip_directory": _zip_dir_plain,
    "unzip_overwrite": _zip_only,
    "unzip_member": _zip_file,
    "zcat_plain": _gz_only,
    "zcat_forced": _plain_only,
    "zcat_list": _gz_only,
    "zcat_test": _gz_only,
}


def random_records(seed: int, variants_per_family: int = 1) -> list[dict]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set()
    question = ENV.get_template("unix_archive/question.j2")
    answer = ENV.get_template("unix_archive/answer.j2")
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
