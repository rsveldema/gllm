"""Generate whoami/sudo/which/xargs/yq/busctl system-tool QA records.

The sudo account name, redirected output file name, which lookup targets,
xargs list file names, yq key names and yaml file names, and D-Bus service
names are resampled every epoch. The yq expression structure, the
nginx:1.27 image value, and every other flag or fixed phrase stay
byte-exact in the templates.
"""

from __future__ import annotations

import random

from generate_unix_common import ENV, bare_name, file_name

KINDS = (
    "whoami_current",
    "sudo_whoami",
    "sudo_user",
    "sudo_redirect",
    "which_one",
    "which_all",
    "which_two",
    "which_skip_alias",
    "xargs_batch",
    "xargs_once",
    "xargs_parallel",
    "xargs_replace",
    "yq_key",
    "yq_mapping",
    "yq_set_image",
    "yq_to_json",
    "busctl_list_system",
    "busctl_list_user",
    "busctl_tree",
    "busctl_introspect",
)


def _none(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {}


def _user(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"user": bare_name(rng, used)}


def _one_file(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"file_a": file_name(rng, used)}


def _one_cmd(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"cmd_a": bare_name(rng, used)}


def _two_cmds(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"cmd_a": bare_name(rng, used), "cmd_b": bare_name(rng, used)}


def _list_file(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"file_a": file_name(rng, used, "txt")}


def _yaml_file(rng: random.Random, used: set[str]) -> str:
    return file_name(rng, used, "yaml")


def _yaml_only(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"file_a": _yaml_file(rng, used)}


def _yq_key(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {
        "key_a": bare_name(rng, used),
        "key_b": bare_name(rng, used),
        "file_a": _yaml_file(rng, used),
    }


def _yq_mapping(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"key_a": bare_name(rng, used), "file_a": _yaml_file(rng, used)}


def _yq_set_image(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {
        "key_a": bare_name(rng, used),
        "key_b": bare_name(rng, used),
        "key_c": bare_name(rng, used),
        "file_a": _yaml_file(rng, used),
    }


def _bus_service(rng: random.Random, used: set[str]) -> str:
    return f"{bare_name(rng, used)}.{bare_name(rng, used)}"


def _bus_tree(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"service": _bus_service(rng, used)}


def _bus_introspect(rng: random.Random, used: set[str]) -> dict[str, str]:
    service = _bus_service(rng, used)
    return {"service": service, "path": "/" + service.replace(".", "/")}


_SAMPLERS = {
    "whoami_current": _none,
    "sudo_whoami": _none,
    "sudo_user": _user,
    "sudo_redirect": _one_file,
    "which_one": _one_cmd,
    "which_all": _one_cmd,
    "which_two": _two_cmds,
    "which_skip_alias": _one_cmd,
    "xargs_batch": _list_file,
    "xargs_once": _list_file,
    "xargs_parallel": _list_file,
    "xargs_replace": _list_file,
    "yq_key": _yq_key,
    "yq_mapping": _yq_mapping,
    "yq_set_image": _yq_set_image,
    "yq_to_json": _yaml_only,
    "busctl_list_system": _none,
    "busctl_list_user": _none,
    "busctl_tree": _bus_tree,
    "busctl_introspect": _bus_introspect,
}


def random_records(seed: int, variants_per_family: int = 1) -> list[dict]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set()
    question = ENV.get_template("unix_system/question.j2")
    answer = ENV.get_template("unix_system/answer.j2")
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
