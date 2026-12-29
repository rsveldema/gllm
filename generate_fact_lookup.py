"""Per-epoch training data for graph-database fact lookups.

Fact questions are answered by tool call, not recall: the model learns to emit
a local_database call carrying the (subject, relation) key of the question,
then to restate the reply the CLI writes back. Each fact from
build_knowledge_graph.py contributes two records per sampled phrasing:

- a call record whose answer is the <tool> block with the fact's subject and
  relation, teaching question -> key mapping (the subject is a verbatim span
  of the question, the relation is its interrogative word);
- a reply record whose context carries the tool reply envelope with the
  fact's object, teaching the model to restate the looked-up answer.

Facts that cover context-carrying scoring questions also emit both records
with a distractor context that mentions the subject without stating the
answer, mirroring the scoring condition. Phrasings never reproduce a scoring
question verbatim, and every record is validated through the same parse path
training uses, so invalid records fail at startup rather than mid-run.
"""

from __future__ import annotations

import json
import random
from functools import lru_cache

from gllm.text_answer_graph import (
    _parse_qa_record,
    _text_answer_graph,
    _validate_answer,
)
from gllm.tool_call import ToolReply
from gllm.fact_graph import GRAPH_RELATIONS

from build_knowledge_graph import FACTS, graph_records, scoring_rows


def _tool_block(subject: str, relation: str) -> str:
    payload = json.dumps(
        {"name": "local_database", "arguments": {"subject": subject, "relation": relation}},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return f"<tool>{payload}</tool>"


def _reply_context(object_text: str, distractor: str | None) -> list[dict]:
    context = []
    if distractor is not None:
        context.append({"type": "text", "text": distractor})
    context.append({
        "type": "tool_reply",
        "text": ToolReply(stdout=object_text, stderr="", return_code=0).envelope(),
    })
    return context


def _record(context: list[dict], question: str, answer: str) -> dict:
    return {
        "context": context,
        "question": question,
        "answer": answer,
        "epoch": -1,
        "output_type": "prose",
    }


@lru_cache(maxsize=1)
def _pool() -> tuple[tuple[str, str, dict], ...]:
    """Build and validate every candidate record once per process.

    Each entry pairs a fact key and a kind ("call" or "reply") with a record.
    Validation runs the same parse path training uses (_parse_qa_record,
    _validate_answer, and a full graph build), so any invalid question,
    answer, or context fails here at startup instead of mid-run. Phrasings are
    also checked against the held-out scoring questions directly.
    """
    questions = {row["question"].strip().casefold() for row in scoring_rows()}
    objects = {
        (record["subject"], record["relation"]): record["object"]
        for record in graph_records()
    }
    entries: list[tuple[str, str, dict]] = []
    for key, subject, relation, _cover, phrasings, distractor in FACTS:
        if relation not in GRAPH_RELATIONS:
            raise ValueError(f"{key}: unknown relation {relation!r}")
        object_text = objects[(subject, relation)]
        for phrasing in phrasings:
            if phrasing.strip().casefold() in questions:
                raise ValueError(
                    f"{key}: phrasing reproduces a held-out scoring question: {phrasing!r}"
                )
            call_contexts = [[]]
            if distractor is not None:
                call_contexts.append([{"type": "text", "text": distractor}])
            for context in call_contexts:
                entries.append((key, "call", _record(context, phrasing, _tool_block(subject, relation))))
            reply_contexts = [_reply_context(object_text, None)]
            if distractor is not None:
                reply_contexts.append(_reply_context(object_text, distractor))
            for context in reply_contexts:
                entries.append((key, "reply", _record(context, phrasing, object_text)))
    for key, _kind, record in entries:
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
        fields = _parse_qa_record(line)
        _validate_answer(fields["question"], fields["answer"])
        _text_answer_graph(f"generated:fact_lookup:{key}", line)
    return tuple(entries)


def random_records(seed: int, variants: int) -> list[dict]:
    """Sample fresh fact-lookup records for one epoch.

    variants counts records; each sampled fact contributes one call record and
    one reply record, so variants should be even. When variants is smaller
    than twice the number of facts, a rotating subset of facts is sampled each
    epoch; the seed varies per epoch, so phrasings and context modes rotate.
    """
    if type(variants) is not int or variants <= 0:
        raise ValueError("variants must be a positive integer")
    rng = random.Random(seed)
    pool = _pool()
    by_fact: dict[str, dict[str, list[dict]]] = {}
    for key, kind, record in pool:
        by_fact.setdefault(key, {}).setdefault(kind, []).append(record)
    facts = list(by_fact)
    rng.shuffle(facts)
    pairs = variants // 2
    chosen = facts if pairs >= len(facts) else rng.sample(facts, pairs)
    records: list[dict] = []
    for key in chosen:
        records.append(rng.choice(by_fact[key]["call"]))
        records.append(rng.choice(by_fact[key]["reply"]))
    rng.shuffle(records)
    return records[:variants]
