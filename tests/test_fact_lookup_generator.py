import json

import pytest

import cli
import generate_fact_lookup
from build_knowledge_graph import FACTS
from gllm.text_answer_graph import _parse_qa_record, _validate_answer

pytestmark = pytest.mark.smoke


def test_fact_lookup_records_are_deterministic_and_vary_by_seed() -> None:
    first = generate_fact_lookup.random_records(101, 128)
    assert first == generate_fact_lookup.random_records(101, 128)
    second = generate_fact_lookup.random_records(102, 128)
    assert len(first) == 128
    assert first != second


def test_fact_lookup_emits_call_and_reply_records() -> None:
    records = generate_fact_lookup.random_records(202, 128)
    calls = [r for r in records if r["answer"].startswith("<tool>")]
    replies = [r for r in records if not r["answer"].startswith("<tool>")]
    assert len(calls) == len(replies) == 64
    for record in records:
        assert set(record) == {"context", "question", "answer", "epoch", "output_type"}
        assert record["epoch"] == -1
        assert record["output_type"] == "prose"


def test_fact_lookup_calls_carry_subject_and_relation() -> None:
    subjects = {(fact[1], fact[2]) for fact in FACTS}
    for record in generate_fact_lookup.random_records(303, 128):
        if not record["answer"].startswith("<tool>"):
            continue
        call = cli.parse_tool_call(record["answer"])
        assert call.name == "local_database"
        assert set(call.arguments) == {"subject", "relation"}
        assert (call.arguments["subject"], call.arguments["relation"]) in subjects


def test_fact_lookup_replies_restate_the_graph_object() -> None:
    from build_knowledge_graph import graph_records
    objects = {record["object"] for record in graph_records()}
    for record in generate_fact_lookup.random_records(404, 128):
        if record["answer"].startswith("<tool>"):
            continue
        assert record["answer"] in objects
        tool_replies = [e for e in record["context"] if e["type"] == "tool_reply"]
        assert len(tool_replies) == 1
        assert record["answer"] in tool_replies[0]["text"]


def test_fact_lookup_phrasings_stay_disjoint_from_held_out_scoring() -> None:
    from build_knowledge_graph import scoring_rows
    questions = {row["question"].strip().casefold() for row in scoring_rows()}
    for seed in (101, 202, 303, 404, 505):
        for record in generate_fact_lookup.random_records(seed, 128):
            assert record["question"].strip().casefold() not in questions


def test_fact_lookup_records_pass_training_validation() -> None:
    for seed in (101, 202):
        for record in generate_fact_lookup.random_records(seed, 128):
            line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
            fields = _parse_qa_record(line)
            _validate_answer(fields["question"], fields["answer"])


def test_fact_lookup_rotates_facts_across_epochs() -> None:
    seen = set()
    for seed in range(1, 9):
        for record in generate_fact_lookup.random_records(seed, 32):
            if record["answer"].startswith("<tool>"):
                call = cli.parse_tool_call(record["answer"])
                seen.add((call.arguments["subject"], call.arguments["relation"]))
    assert len(seen) > 16


def test_fact_lookup_generator_rejects_nonpositive_variants() -> None:
    with pytest.raises(ValueError):
        generate_fact_lookup.random_records(1, 0)
    with pytest.raises(ValueError):
        generate_fact_lookup.random_records(1, -2)
