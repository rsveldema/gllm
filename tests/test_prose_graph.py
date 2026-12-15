"""Tests for the cross-sentence prose graph and the degraded-span fallback."""

import json
import unittest
from pathlib import Path

from gllm.english_syntax import english_spans, english_syntax
from gllm.prose_graph import PROSE_RELATIONS, prose_graph

from train import BYTE_TOKENIZER, _qa_jsonl_record, _text_answer_graph


ROOT = Path(__file__).resolve().parents[1]


def _prose_record(question: str, answer: str = "Mary.", epoch: int = -1) -> str:
    return _qa_jsonl_record(
        [
            {"type": "text", "text": "Mary is a student. She reads a book in the garden."},
        ],
        question,
        answer,
        epoch,
    )


class ProseGraphTests(unittest.TestCase):
    def test_coreference_edges_point_from_antecedent_to_pronoun(self) -> None:
        labels, edges, _root = prose_graph(
            ["Mary is a student. She reads a book."], "Who is Mary?", BYTE_TOKENIZER,
        )
        corefs = [(s, t) for name, s, t, _w in edges if name == "prose_coreference"]
        self.assertTrue(corefs)
        for source, target in corefs:
            self.assertLess(source, target)
            self.assertEqual(labels[target], "prose:pronoun")

    def test_repeated_names_share_one_mention_node(self) -> None:
        single = prose_graph(["Mary met John."], "Who is Mary?", BYTE_TOKENIZER)
        repeated = prose_graph(
            ["Mary met John.", "Mary met John."], "Who is Mary?", BYTE_TOKENIZER,
        )
        # Saying every name twice must not duplicate mention or lexeme nodes.
        self.assertEqual(len(single[0]), len(repeated[0]))

    def test_bridge_edges_connect_context_mentions_to_question_terms(self) -> None:
        labels, edges, root = prose_graph(
            ["Mary is a student."], "Who is Mary?", BYTE_TOKENIZER,
        )
        bridges = [(s, t) for name, s, t, _w in edges if name == "prose_bridge"]
        self.assertTrue(bridges)
        for source, target in bridges:
            self.assertEqual(labels[source], "prose:mention")
            self.assertEqual(labels[target], "prose:mention")
        queries = [(s, t) for name, s, t, _w in edges if name == "prose_query"]
        self.assertTrue(queries)
        for _source, target in queries:
            self.assertEqual(labels[target], "prose:query")
        self.assertEqual(labels[root], "prose:query")

    def test_returns_none_without_a_shared_entity(self) -> None:
        self.assertIsNone(prose_graph(
            ["Mary is a student."], "What color is the sky?", BYTE_TOKENIZER,
        ))

    def test_returns_none_for_tool_and_code_questions(self) -> None:
        self.assertIsNone(prose_graph(
            ["Mary is a student."], "Complete the code to print <tool> output.", BYTE_TOKENIZER,
        ))

    def test_every_prose_edge_is_forward(self) -> None:
        labels, edges, _root = prose_graph(
            ["John went home. He was tired. Mary saw him there."],
            "Who was tired?", BYTE_TOKENIZER,
        )
        self.assertTrue(labels)
        for name, source, target, _weight in edges:
            self.assertIn(name, PROSE_RELATIONS)
            self.assertLess(source, target)


class ProseGraphWiringTests(unittest.TestCase):
    def test_text_answer_graph_splices_the_prose_graph_in(self) -> None:
        graph = _text_answer_graph("prose", _prose_record("Who is Mary?"))
        prose_indices = [
            index for index, label in enumerate(graph.labels) if label.startswith("prose:")
        ]
        self.assertTrue(prose_indices)
        for name, source, target, _weight in graph.edges:
            if name in PROSE_RELATIONS:
                self.assertLess(source, target)

    def test_degraded_answer_text_still_carries_syntax_relations(self) -> None:
        # An answer fragment the grammar cannot fully parse must not lose the
        # question syntax edge: the degraded-span fallback keeps parseable
        # fragments as subtrees.
        record = _qa_jsonl_record(
            [{"type": "text", "text": "Mary is a student."}],
            "Who is Mary?",
            "Mary, who is a student of logic and also the garden keeper",
        )
        graph = _text_answer_graph("prose", record)
        answer_edges = [e for e in graph.edges if e[0] == "answer_syntax"]
        self.assertTrue(answer_edges)

    def test_physics_records_do_not_receive_a_prose_graph(self) -> None:
        path = ROOT / "curriculum_qa" / "physics_narrative_validation.jsonl"
        with open(path, encoding="utf-8") as handle:
            record = json.loads(handle.readline())
        graph = _text_answer_graph(
            "physics", json.dumps(record), required_grammar="physics",
        )
        self.assertFalse(any(label.startswith("prose:") for label in graph.labels))


class DegradedSpanTests(unittest.TestCase):
    def test_degraded_sentence_keeps_parseable_fragments_as_subtrees(self) -> None:
        # The first fragment parses; the second is word salad the grammar does
        # not cover, so it degrades to a raw token while the parseable
        # fragment keeps its full syntax relations.
        trees = english_syntax("Mary reads a book, the of and.")
        self.assertEqual(len(trees), 1)
        self.assertEqual(trees[0].data, "degraded_sentence")
        self.assertTrue(any(getattr(child, "data", None) == "technical_sentence" for child in trees[0].children))
        self.assertTrue(any(
            not hasattr(child, "data") and child.type == "DEGRADED_TEXT" for child in trees[0].children
        ))

    def test_single_clause_with_no_parseable_fragment_yields_no_trees(self) -> None:
        # With nothing to split on there is no fragment to keep, and the span
        # contributes no relations rather than a bare token.
        self.assertEqual(english_syntax("Mary flibbertigibbet the wibbly wobbly."), ())

    def test_clock_abbreviations_are_patched_before_parsing(self) -> None:
        # The periods inside "3 p.m." must not act as sentence boundaries:
        # the patcher rewrites them to PM/AM so the sentence stays whole and
        # parses with its time phrase intact.
        spans = english_spans("The talk starts at 3 p.m. today.")
        self.assertEqual(len(spans), 1)
        trees = english_syntax("The talk starts at 3 p.m. today.")
        self.assertEqual(len(trees), 1)

    def test_dr_abbreviation_fragments_parse(self) -> None:
        # The "Dr." split leaves "Who at 3 PM She smiled." as one span, which
        # parses whole instead of dropping the clock-time fragment.
        trees = english_syntax("Mary met Dr. Who at 3 p.m. She smiled.")
        self.assertEqual(len(trees), 2)

    def test_typos_from_the_csv_are_patched_before_parsing(self) -> None:
        # "teh" would be an unknown word with no grammar relations; patched to
        # "the" from grammars/typo_fixes.csv the sentence parses normally.
        self.assertEqual(english_spans("teh student reads taht book."), (
            "the student reads that book.",
        ))
        self.assertEqual(
            [tree.data for tree in english_syntax("Teh student reads taht book untill tommorow.")],
            ["technical_sentence"],
        )

    def test_typo_patching_preserves_capitalization(self) -> None:
        self.assertEqual(english_spans("Teh cat sat. TEH dog ran.")[0], "The cat sat.")
        self.assertEqual(english_spans("Teh cat sat. TEH dog ran.")[1], "THE dog ran.")

    def test_correctly_spelled_words_are_untouched(self) -> None:
        self.assertEqual(english_spans("The cat sat until tomorrow."), ("The cat sat until tomorrow.",))

    def test_fully_unparseable_text_returns_no_trees(self) -> None:
        self.assertEqual(english_syntax(". , ; !"), ())


if __name__ == "__main__":
    unittest.main()
