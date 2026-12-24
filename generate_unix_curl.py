"""Generate curl command QA records from Jinja2 templates.

Host names and output file names are resampled every epoch; curl flags and
numeric constants stay fixed so each record keeps its original semantics.
One prose record asks about the output-option flag without naming a host.
"""

from __future__ import annotations

import random

from generate_unix_common import ENV, bare_name, file_name

KINDS = (
    "curl_save_page",
    "curl_head",
    "curl_follow_redirects",
    "curl_silent",
    "curl_include",
    "curl_data_urlencode",
    "curl_output_option",
)

_PROSE_KINDS = frozenset({"curl_output_option"})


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
    "curl_save_page": _host_page,
    "curl_head": _host,
    "curl_follow_redirects": _host_page,
    "curl_silent": _host,
    "curl_include": _host,
    "curl_data_urlencode": _host,
    "curl_output_option": _static,
}


def random_records(seed: int, variants_per_family: int = 1) -> list[dict]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set()
    question = ENV.get_template("unix_curl/question.j2")
    answer = ENV.get_template("unix_curl/answer.j2")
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
