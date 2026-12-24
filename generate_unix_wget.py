"""Generate wget command QA records from Jinja2 templates.

Host names and output file names are resampled every epoch; wget flags and
numeric constants stay fixed so each record keeps its original semantics.
One prose record asks about the output-option flag without naming a host.
"""

from __future__ import annotations

import random

from generate_unix_common import ENV, bare_name, file_name

KINDS = (
    "wget_save_page",
    "wget_spider",
    "wget_stdout",
    "wget_landing",
    "wget_spider_headers",
    "wget_rate_limit",
    "wget_output_option",
)

_PROSE_KINDS = frozenset({"wget_output_option"})


def _host_name(rng: random.Random, used: set[str]) -> str:
    """Sample a fresh host name such as example.com."""
    return f"{bare_name(rng, used)}.{rng.choice(('com', 'org', 'net', 'io'))}"


def _host(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"host_a": _host_name(rng, used)}


def _host_page(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {
        "host_a": _host_name(rng, used),
        "file_a": file_name(rng, used, "html"),
    }


def _static(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {}


_SAMPLERS = {
    "wget_save_page": _host_page,
    "wget_spider": _host,
    "wget_stdout": _host,
    "wget_landing": _host_page,
    "wget_spider_headers": _host,
    "wget_rate_limit": _host_page,
    "wget_output_option": _static,
}


def random_records(seed: int, variants_per_family: int = 1) -> list[dict]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set()
    question = ENV.get_template("unix_wget/question.j2")
    answer = ENV.get_template("unix_wget/answer.j2")
    rows: list[dict] = []
    for kind in KINDS:
        for _ in range(variants_per_family):
            variant = _SAMPLERS[kind](rng, used)
            rows.append({
                "context": [],
                "question": question.render(kind=kind, **variant).strip(),
                "answer": answer.render(kind=kind, **variant).strip(),
                "epoch": -1,
                "output_type": "prose" if kind in _PROSE_KINDS else "code",
            })
    return rows
