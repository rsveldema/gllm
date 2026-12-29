"""Fact graph lookups powered by the embedded CogDB graph database.

The committed seed file knowledge/graph.jsonl holds one triple per line with
subject, relation, and object fields. Each thread loads the seed into an
embedded CogDB graph once and answers (subject, relation) lookups with Torque
traversals, so all querying goes through CogDB. Subjects and relations are
normalized on load and on query: casefolded, whitespace collapsed, and a
leading "the" stripped from subjects. Objects keep their original text so
restated answers match the expected strings exactly.
"""

from __future__ import annotations

import json
import re
import tempfile
import threading
from pathlib import Path

from cog.torque import Graph

GRAPH_RELATIONS = frozenset({"who", "what", "when", "where", "why", "which", "how"})
GRAPH_PATH = Path("knowledge") / "graph.jsonl"
MAX_GRAPH_SUBJECT_CHARS = 300
MAX_GRAPH_RELATION_CHARS = 32
_WHITESPACE = re.compile(r"\s+")


def normalize_subject(text: str) -> str:
    """Normalize a graph subject: case, whitespace, and a leading article."""
    normalized = _WHITESPACE.sub(" ", text.strip().casefold())
    if normalized.startswith("the "):
        normalized = normalized[4:]
    return normalized


def normalize_relation(text: str) -> str:
    """Normalize a graph relation to its canonical interrogative form."""
    return _WHITESPACE.sub(" ", text.strip().casefold())


def _seed_triples(workspace: Path) -> list[tuple[str, str, str]]:
    path = workspace / GRAPH_PATH
    if not path.is_file():
        return []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"could not read the fact graph: {exc}") from exc
    triples = []
    for line in lines:
        if not line.strip():
            continue
        try:
            triple = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid fact graph line: {exc.msg}") from exc
        if not isinstance(triple, dict) or triple.keys() != {"subject", "relation", "object"}:
            raise ValueError("fact graph lines require subject, relation, and object")
        if not all(isinstance(triple[key], str) for key in ("subject", "relation", "object")):
            raise ValueError("fact graph fields must be strings")
        triples.append((
            normalize_subject(triple["subject"]),
            normalize_relation(triple["relation"]),
            triple["object"],
        ))
    return triples


def _open_graph(workspace: Path) -> Graph:
    directory = tempfile.mkdtemp(prefix="gllm-fact-graph-")
    graph = Graph("facts", cog_home="store", cog_path_prefix=directory)
    triples = _seed_triples(workspace)
    if triples:
        graph.put_batch(triples)
        graph.sync()
    return graph


_local = threading.local()


def _graph(workspace: Path) -> Graph:
    """Return this thread's CogDB graph for the workspace, loading it once."""
    cache = getattr(_local, "graphs", None)
    if cache is None:
        cache = _local.graphs = {}
    key = str(workspace.resolve())
    if key not in cache:
        cache[key] = _open_graph(workspace)
    return cache[key]


def lookup(workspace: Path, subject: str, relation: str) -> list[str]:
    """Return the objects of every triple matching (subject, relation)."""
    graph = _graph(workspace)
    result = graph.v(normalize_subject(subject)).out(normalize_relation(relation)).all()
    return [item["id"] for item in result.get("result", [])]
