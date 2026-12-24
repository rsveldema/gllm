"""Generate Python file-reading and URL-fetch QA records from Jinja2 templates.

File names and host names are resampled every epoch; the Python code, library
calls, and numeric constants stay fixed so each record keeps its original
semantics.
"""

from __future__ import annotations

import random

from generate_unix_common import ENV, bare_name, file_name

KINDS = (
    "python_second_word",
    "python_count_word",
    "python_long_words",
    "python_fetch_status",
    "python_head_status",
    "python_content_type",
    "python_urlencode",
)


def _host_name(rng: random.Random, used: set[str]) -> str:
    """Sample a fresh host name such as example.com."""
    return f"{bare_name(rng, used)}.{rng.choice(('com', 'org', 'net', 'io'))}"


def _text_file(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"file_a": file_name(rng, used, "txt")}


def _host(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"host_a": _host_name(rng, used)}


_SAMPLERS = {
    "python_second_word": _text_file,
    "python_count_word": _text_file,
    "python_long_words": _text_file,
    "python_fetch_status": _host,
    "python_head_status": _host,
    "python_content_type": _host,
    "python_urlencode": _host,
}


def random_records(seed: int, variants_per_family: int = 1) -> list[dict]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set()
    question = ENV.get_template("unix_python/question.j2")
    answer = ENV.get_template("unix_python/answer.j2")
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
