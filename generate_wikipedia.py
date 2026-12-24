"""Generate per-epoch Wikipedia lookup requests from Jinja2 templates.

Each record asks the model to call curl with a fresh Wikipedia API URL.
Query words are sampled independently of the curriculum JSONL files so
held-out prose datasets remain disjoint from training.
"""

from __future__ import annotations

import random
from urllib.parse import urlencode

from generate_unix_common import ENV, bare_name

KINDS = (
    "lookup",
    "search",
    "research",
    "api",
)


def _api_url(query: str) -> str:
    """Build the Wikipedia API request used by the curl training examples."""
    parameters = urlencode({
        "action": "query",
        "generator": "search",
        "gsrsearch": query,
        "gsrlimit": 1,
        "prop": "extracts",
        "exintro": 1,
        "explaintext": 1,
        "redirects": 1,
        "format": "json",
        "formatversion": 2,
    })
    return f"https://en.wikipedia.org/w/api.php?{parameters}"


def _query(rng: random.Random, used: set[str]) -> str:
    """Return a unique arbitrary one-to-three-word search phrase."""
    while True:
        count = rng.choice((1, 1, 2, 2, 3))
        words: list[str] = []
        while len(words) < count:
            words.extend(bare_name(rng, used).replace("_", " ").lower().split())
        query = " ".join(words[:count])
        if query not in used:
            used.add(query)
            return query


def random_records(seed: int, variants_per_family: int = 1) -> list[dict]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set()
    question = ENV.get_template("wikipedia/question.j2")
    answer = ENV.get_template("wikipedia/answer.j2")
    rows: list[dict] = []
    for kind in KINDS:
        for _ in range(variants_per_family):
            query = _query(rng, used)
            rows.append({
                "context": [],
                "question": question.render(kind=kind, query=query).strip(),
                "answer": answer.render(url=_api_url(query)).strip(),
                "epoch": -1,
                "output_type": "code",
            })
    return rows
