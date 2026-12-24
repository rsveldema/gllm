"""Generate tool-reply prose QA records from Jinja2 templates.

User, file, directory, and command lookup-target names are resampled every
epoch; tool names, flags, D-Bus service constants, and numeric values stay
fixed so each record keeps its original semantics. The tool_reply context
text is rendered from its own template and is not stripped.
"""

from __future__ import annotations

import random

from generate_unix_common import ENV, bare_name, file_name

KINDS = (
    "id_user",
    "sudo_default",
    "sudo_user",
    "write_user",
    "which_full",
    "which_all",
    "which_no_alias",
    "which_two",
    "xargs_wc",
    "xargs_echo",
    "xargs_convert",
    "xargs_url",
    "yq_services",
    "yq_set_image",
    "yq_json",
    "yq_null",
    "dbus_system",
    "dbus_user",
    "dbus_tree",
    "dbus_introspect",
    "dbus_missing",
    "dbus_unknown",
    "dbus_denied",
    "yq_error",
)


def _none(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {}


def _file(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"file_a": file_name(rng, used)}


def _pair(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"file_a": file_name(rng, used), "file_b": file_name(rng, used)}


def _trio(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {
        "file_a": file_name(rng, used),
        "file_b": file_name(rng, used),
        "file_c": file_name(rng, used),
    }


def _user(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"user_a": bare_name(rng, used)}


def _which(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {
        "cmd_a": bare_name(rng, used),
        "dir_a": bare_name(rng, used),
        "dir_b": bare_name(rng, used),
    }


def _which_two(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {
        "cmd_a": bare_name(rng, used),
        "cmd_b": bare_name(rng, used),
        "dir_a": bare_name(rng, used),
        "dir_b": bare_name(rng, used),
        "dir_c": bare_name(rng, used),
    }


def _which_full(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {
        "dir_a": bare_name(rng, used),
        "user_a": bare_name(rng, used),
        "dir_b": bare_name(rng, used),
        "dir_c": bare_name(rng, used),
        "dir_d": bare_name(rng, used),
        "dir_e": bare_name(rng, used),
        "cmd_a": bare_name(rng, used),
    }


_SAMPLERS = {
    "id_user": _user,
    "sudo_default": _user,
    "sudo_user": _user,
    "write_user": _file,
    "which_full": _which_full,
    "which_all": _which,
    "which_no_alias": _which,
    "which_two": _which_two,
    "xargs_wc": _trio,
    "xargs_echo": _file,
    "xargs_convert": _pair,
    "xargs_url": _file,
    "yq_services": _file,
    "yq_set_image": _file,
    "yq_json": _file,
    "yq_null": _file,
    "dbus_system": _none,
    "dbus_user": _none,
    "dbus_tree": _none,
    "dbus_introspect": _none,
    "dbus_missing": _none,
    "dbus_unknown": _none,
    "dbus_denied": _none,
    "yq_error": _file,
}


def random_records(seed: int, variants_per_family: int = 1) -> list[dict]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set()
    question = ENV.get_template("reply_system/question.j2")
    answer = ENV.get_template("reply_system/answer.j2")
    context = ENV.get_template("reply_system/context.j2")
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
