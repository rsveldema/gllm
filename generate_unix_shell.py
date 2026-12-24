"""Generate shopt/type/trap/ulimit/cd/time/sleep/usleep shell QA records.

Most records are fully static: shopt options, type lookup targets, trap
signals and handlers, ulimit resources and numbers, make -j4, and every
sleep/usleep duration stay byte-exact in the templates. Only the cd target
directory, the -weird-dir name (leading dash and backticks kept), the
/var/log absolute path, and the build.log/timing.log file names are
resampled every epoch.
"""

from __future__ import annotations

import random

from generate_unix_common import ENV, bare_name, file_name

KINDS = (
    "shopt_set_dotglob",
    "shopt_query_nullglob",
    "shopt_unset_histappend",
    "shopt_print_extglob",
    "type_ls",
    "type_kind_cd",
    "type_all_python",
    "type_path_git",
    "trap_sigint",
    "trap_exit",
    "trap_remove_term",
    "trap_list",
    "ulimit_open_files",
    "ulimit_raise",
    "ulimit_hard_stack",
    "ulimit_all",
    "cd_directory",
    "cd_previous",
    "cd_dash_directory",
    "cd_physical",
    "time_make",
    "time_posix",
    "time_pipeline",
    "time_output",
    "sleep_seconds",
    "sleep_minutes",
    "sleep_fraction",
    "sleep_hour_minute",
    "usleep_ms",
    "usleep_two_seconds",
    "usleep_microseconds",
    "usleep_second",
)


def _none(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {}


def _dir(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"dir": bare_name(rng, used)}


def _abs_path(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"path": f"/{bare_name(rng, used)}"}


def _one_file(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"file_a": file_name(rng, used)}


_SAMPLERS = {
    "shopt_set_dotglob": _none,
    "shopt_query_nullglob": _none,
    "shopt_unset_histappend": _none,
    "shopt_print_extglob": _none,
    "type_ls": _none,
    "type_kind_cd": _none,
    "type_all_python": _none,
    "type_path_git": _none,
    "trap_sigint": _none,
    "trap_exit": _none,
    "trap_remove_term": _none,
    "trap_list": _none,
    "ulimit_open_files": _none,
    "ulimit_raise": _none,
    "ulimit_hard_stack": _none,
    "ulimit_all": _none,
    "cd_directory": _dir,
    "cd_previous": _none,
    "cd_dash_directory": _dir,
    "cd_physical": _abs_path,
    "time_make": _none,
    "time_posix": _none,
    "time_pipeline": _one_file,
    "time_output": _one_file,
    "sleep_seconds": _none,
    "sleep_minutes": _none,
    "sleep_fraction": _none,
    "sleep_hour_minute": _none,
    "usleep_ms": _none,
    "usleep_two_seconds": _none,
    "usleep_microseconds": _none,
    "usleep_second": _none,
}


def random_records(seed: int, variants_per_family: int = 1) -> list[dict]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set()
    question = ENV.get_template("unix_shell/question.j2")
    answer = ENV.get_template("unix_shell/answer.j2")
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
