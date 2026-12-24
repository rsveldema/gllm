"""Generate Ruby net/http one-liner QA records from Jinja2 templates.

Host names are resampled every epoch; the Ruby commands, flags, and numeric
constants stay fixed so each record keeps its original semantics. Answers are
prose records wrapping a bash-fenced Ruby one-liner.
"""

from __future__ import annotations

import random

from generate_unix_common import ENV, bare_name

KINDS = (
    "ruby_get_status",
    "ruby_head_status",
    "ruby_timeouts",
    "ruby_urlencode",
)


def _host_name(rng: random.Random, used: set[str]) -> str:
    """Sample a fresh host name such as example.com."""
    return f"{bare_name(rng, used)}.{rng.choice(('com', 'org', 'net', 'io'))}"


def _host(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"host_a": _host_name(rng, used)}


_SAMPLERS = {
    "ruby_get_status": _host,
    "ruby_head_status": _host,
    "ruby_timeouts": _host,
    "ruby_urlencode": _host,
}


def random_records(seed: int, variants_per_family: int = 1) -> list[dict]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set()
    question = ENV.get_template("unix_ruby/question.j2")
    answer = ENV.get_template("unix_ruby/answer.j2")
    rows: list[dict] = []
    for kind in KINDS:
        for _ in range(variants_per_family):
            variant = _SAMPLERS[kind](rng, used)
            rows.append({
                "context": [],
                "question": question.render(kind=kind, **variant).strip(),
                "answer": answer.render(kind=kind, **variant).strip(),
                "epoch": -1,
                "output_type": "prose",
            })
    return rows
