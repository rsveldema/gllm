"""Generate tool-reply prose QA records from Jinja2 templates.

Directory, user, command lookup-target, and file names are resampled every
epoch; shell option names, signals, flags, and numeric constants stay fixed
so each record keeps its original semantics. The tool_reply context text is
rendered from its own template and is not stripped.
"""

from __future__ import annotations

import random

from generate_unix_common import ENV, bare_name, file_name

KINDS = (
    "shopt_dotglob",
    "shopt_nullglob_on",
    "shopt_nullglob_off",
    "shopt_histappend_off",
    "type_full",
    "type_quiet",
    "type_all",
    "type_missing",
    "trap_sigint",
    "trap_set",
    "trap_remove",
    "trap_list",
    "trap_list_empty",
    "ulimit_show",
    "ulimit_raise",
    "ulimit_denied",
    "ulimit_stack",
    "ulimit_all",
    "cd_basic",
    "cd_missing",
    "cd_back",
    "cd_dash",
    "cd_physical",
    "time_real",
    "time_posix",
    "time_pipeline",
    "time_external",
    "sleep_30",
    "sleep_15m",
    "sleep_half",
    "sleep_hm",
    "sleep_invalid",
    "usleep_ms",
    "usleep_two",
    "usleep_us",
    "usleep_invalid",
)


def _none(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {}


def _file(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"file_a": file_name(rng, used)}


def _dir(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"dir_a": bare_name(rng, used)}


def _dirs(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"dir_a": bare_name(rng, used), "dir_b": bare_name(rng, used)}


def _cmd(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"cmd_a": bare_name(rng, used)}


def _cmd_dirs(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {
        "cmd_a": bare_name(rng, used),
        "dir_a": bare_name(rng, used),
        "dir_b": bare_name(rng, used),
    }


def _cd_back(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {
        "dir_a": bare_name(rng, used),
        "user_a": bare_name(rng, used),
        "dir_b": bare_name(rng, used),
        "dir_c": bare_name(rng, used),
    }


_SAMPLERS = {
    "shopt_dotglob": _none,
    "shopt_nullglob_on": _none,
    "shopt_nullglob_off": _none,
    "shopt_histappend_off": _none,
    "type_full": _cmd_dirs,
    "type_quiet": _cmd,
    "type_all": _cmd_dirs,
    "type_missing": _cmd,
    "trap_sigint": _none,
    "trap_set": _cmd,
    "trap_remove": _none,
    "trap_list": _cmd,
    "trap_list_empty": _none,
    "ulimit_show": _none,
    "ulimit_raise": _none,
    "ulimit_denied": _none,
    "ulimit_stack": _none,
    "ulimit_all": _none,
    "cd_basic": _dir,
    "cd_missing": _dir,
    "cd_back": _cd_back,
    "cd_dash": _dir,
    "cd_physical": _dirs,
    "time_real": _none,
    "time_posix": _none,
    "time_pipeline": _file,
    "time_external": _file,
    "sleep_30": _none,
    "sleep_15m": _none,
    "sleep_half": _none,
    "sleep_hm": _none,
    "sleep_invalid": _none,
    "usleep_ms": _none,
    "usleep_two": _none,
    "usleep_us": _none,
    "usleep_invalid": _none,
}


def random_records(seed: int, variants_per_family: int = 1) -> list[dict]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set()
    question = ENV.get_template("reply_shell/question.j2")
    answer = ENV.get_template("reply_shell/answer.j2")
    context = ENV.get_template("reply_shell/context.j2")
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
