import json
from pathlib import Path

import pytest

from build_knowledge_graph import FACTS, GRAPH_PATH, graph_records, scoring_rows
from gllm.workspace_tools import run_workspace_tool

pytestmark = pytest.mark.smoke

ROOT = Path(__file__).resolve().parents[1]


def test_graph_covers_every_scoring_question_exactly_once() -> None:
    rows = scoring_rows()
    covers = sorted(fact[3] for fact in FACTS)
    assert covers == list(range(1, len(rows) + 1))


def test_graph_objects_match_the_scoring_answers() -> None:
    rows = scoring_rows()
    for record, fact in zip(graph_records(), FACTS, strict=True):
        assert record["object"] == rows[fact[3] - 1]["answer"]
        assert record["subject"] == fact[1]
        assert record["relation"] == fact[2]


def test_committed_graph_regenerates_from_the_table() -> None:
    committed = [
        json.loads(line)
        for line in GRAPH_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert committed == graph_records()


def test_graph_keys_are_unique() -> None:
    keys = [(record["subject"].strip().casefold(), record["relation"]) for record in graph_records()]
    assert len(keys) == len(set(keys))


def test_local_database_answers_every_scoring_question_from_the_repo_graph() -> None:
    rows = scoring_rows()
    for fact, row in zip(FACTS, rows, strict=True):
        _key, subject, relation, cover, _phrasings, _distractor = fact
        assert row is rows[cover - 1]
        result = run_workspace_tool(
            "local_database",
            {"subject": subject, "relation": relation},
            ROOT,
        )
        assert result.return_code == 0, f"{subject}/{relation}: {result.stderr}"
        assert result.stdout == row["answer"]
