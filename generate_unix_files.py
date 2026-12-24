"""Generate cp/mv/chown/chgrp file-operation QA records from Jinja2 templates.

File, directory, user, and group names are resampled every epoch; tool names,
flags, and fixed phrases stay byte-exact so each record keeps its original
command semantics.
"""

from __future__ import annotations

import random

from generate_unix_common import ENV, bare_name, file_name

KINDS = (
    "cp_into_dir",
    "cp_preserve",
    "cp_recursive",
    "cp_update_verbose",
    "mv_rename",
    "mv_into_dir",
    "mv_no_clobber",
    "mv_update",
    "chown_user",
    "chown_user_group",
    "chown_group_only",
    "chown_recursive",
    "chgrp_file",
    "chgrp_recursive",
    "chgrp_reference",
    "chgrp_verbose",
)


def _file_dir(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"file_a": file_name(rng, used), "dir": bare_name(rng, used)}


def _two_files(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"file_a": file_name(rng, used), "file_b": file_name(rng, used)}


def _two_dirs(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"dir_a": bare_name(rng, used), "dir_b": bare_name(rng, used)}


def _files_dir(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {
        "file_a": file_name(rng, used),
        "file_b": file_name(rng, used),
        "dir": bare_name(rng, used),
    }


def _file_user(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"file_a": file_name(rng, used), "user": bare_name(rng, used)}


def _file_user_group(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {
        "file_a": file_name(rng, used),
        "user": bare_name(rng, used),
        "group": bare_name(rng, used),
    }


def _file_group(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"file_a": file_name(rng, used), "group": bare_name(rng, used)}


def _files_group(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {
        "file_a": file_name(rng, used),
        "file_b": file_name(rng, used),
        "group": bare_name(rng, used),
    }


def _dir_user(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"dir": bare_name(rng, used), "user": bare_name(rng, used)}


def _dir_group(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"dir": bare_name(rng, used), "group": bare_name(rng, used)}


_SAMPLERS = {
    "cp_into_dir": _file_dir,
    "cp_preserve": _file_dir,
    "cp_recursive": _two_dirs,
    "cp_update_verbose": _files_dir,
    "mv_rename": _two_files,
    "mv_into_dir": _file_dir,
    "mv_no_clobber": _files_dir,
    "mv_update": _file_dir,
    "chown_user": _file_user,
    "chown_user_group": _file_user_group,
    "chown_group_only": _file_group,
    "chown_recursive": _dir_user,
    "chgrp_file": _file_group,
    "chgrp_recursive": _dir_group,
    "chgrp_reference": _two_files,
    "chgrp_verbose": _files_group,
}


def random_records(seed: int, variants_per_family: int = 1) -> list[dict]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set()
    question = ENV.get_template("unix_files/question.j2")
    answer = ENV.get_template("unix_files/answer.j2")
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
