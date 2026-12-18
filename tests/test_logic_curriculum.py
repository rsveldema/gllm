import json
import unittest
from pathlib import Path

from gllm import GrammarParser
from gllm.bpe import ByteBPE
from gllm.logic_graph import logic_graph

ROOT = Path(__file__).resolve().parents[1]


class LogicCurriculumTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.parser = GrammarParser.from_file(
            [ROOT / "grammars" / "logic.bnf"],
            start_symbol="logic_sample",
        )

    def test_propositional_connectives_and_implications_parse(self) -> None:
        cases = (
            ("P holds and Q holds.", "logic_conjunction"),
            ("P holds or Q holds.", "logic_disjunction"),
            ("P holds xor Q holds.", "logic_xor"),
            ("Either P holds or Q holds, but not both.", "logic_xor"),
        )
        for sample, relation in cases:
            with self.subTest(sample=sample):
                tree = self.parser.parse(sample).to_annotated_tree(resolve_ambiguity=True)
                self.assertIn(relation, {edge.name for edge in tree.meta.relations})

        implication = self.parser.parse(
            "If P holds then Q holds."
        ).to_annotated_tree(resolve_ambiguity=True)
        node = next(implication.find_data("logic_implication"))
        self.assertIn("logic_implies", {edge.name for edge in node.meta.relations})

    def test_logic_curriculum_samples_parse(self) -> None:
        path = ROOT / "curriculum" / "logic.txt"
        samples = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        for sample in samples:
            with self.subTest(sample=sample):
                self.parser.parse(sample)

    def test_natural_two_hop_predicates_form_one_connected_graph(self) -> None:
        cases = (
            (
                ("If bob is blue, then bob is out of breath. "
                "If bob is out of breath, then bob is tired."),
                "Given bob is blue, is bob tired?",
            ),
            (
                ("If zara is metallic, then zara is safe to approach. "
                "If zara is safe to approach, then zara is operational."),
                "Given zara is metallic, is zara operational?",
            ),
            (
                ("If quill is marked, then it holds that quill is ready for review. "
                "If quill is ready for review, then quill is accepted."),
                "Given quill is marked, is quill accepted?",
            ),
        )
        for context, question in cases:
            with self.subTest(context=context):
                graph = logic_graph([context], question, ByteBPE())
                self.assertIsNotNone(graph)
                _, edges, _ = graph
                antecedents = {
                    source for relation, source, _, _ in edges
                    if relation == "logic_antecedent"
                }
                consequents = {
                    target for relation, _, target, _ in edges
                    if relation == "logic_consequent"
                }
                assumptions = {
                    source for relation, source, _, _ in edges
                    if relation == "logic_assumption"
                }
                query_claims = {
                    source for relation, source, _, _ in edges
                    if relation == "logic_query_claim"
                }
                self.assertEqual(len(antecedents), 2)
                self.assertEqual(len(consequents), 2)
                self.assertEqual(len(antecedents & consequents), 1)
                self.assertEqual(len(assumptions & antecedents), 1)
                self.assertEqual(len(query_claims & consequents), 1)

    def test_boolean_conditions_have_compositional_graph_relations(self) -> None:
        cases = (
            (
                ("If nora is blue and nora is calm, then nora is ready. "
                "If nora is ready, then nora is admitted."),
                "Given nora is blue and nora is calm, is nora admitted?",
                "logic_conjunction",
            ),
            (
                ("If pax is blue or pax is green, then pax is visible. "
                "If pax is visible, then pax is counted."),
                "Given pax is green, is pax counted?",
                "logic_disjunction",
            ),
            (
                ("If uma is not blocked, then uma is moving. "
                "If uma is moving, then uma is progressing."),
                "Given uma is not blocked, is uma progressing?",
                "logic_negation",
            ),
        )
        for context, question, expected_relation in cases:
            with self.subTest(context=context):
                graph = logic_graph([context], question, ByteBPE())
                self.assertIsNotNone(graph)
                relations = {relation for relation, *_ in graph[1]}
                self.assertIn(expected_relation, relations)
                self.assertEqual(
                    sum(relation == "logic_consequent" for relation, *_ in graph[1]),
                    2,
                )

    def test_base_boolean_examples_isolate_one_operator(self) -> None:
        path = ROOT / "curriculum_qa" / "logic_boolean_basics_train.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        expected = (
            "logic_conjunction",
            "logic_conjunction",
            "logic_disjunction",
            "logic_disjunction",
            "logic_negation",
        )
        self.assertEqual(len(rows), 5)
        boolean_relations = {
            "logic_conjunction", "logic_disjunction", "logic_negation",
        }
        for row, relation in zip(rows, expected, strict=True):
            with self.subTest(question=row["question"]):
                graph = logic_graph(
                    [entry["text"] for entry in row["context"]],
                    row["question"],
                    ByteBPE(),
                )
                self.assertIsNotNone(graph)
                present = {name for name, *_ in graph[1]} & boolean_relations
                self.assertEqual(present, {relation})

    def test_advanced_boolean_multihop_corpus(self) -> None:
        required = {"logic_conjunction", "logic_disjunction", "logic_negation"}
        split_rows = {}
        for split, expected_count in (("train", 500), ("validation", 100)):
            path = ROOT / "curriculum_qa" / f"logic_boolean_multihop_{split}.jsonl"
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            split_rows[split] = rows
            self.assertEqual(len(rows), expected_count)
            for row in rows:
                graph = logic_graph(
                    [entry["text"] for entry in row["context"]], row["question"], ByteBPE(),
                )
                self.assertIsNotNone(graph)
                relations = [name for name, *_ in graph[1]]
                self.assertTrue(required.issubset(relations))
                self.assertIn(relations.count("logic_consequent"), (2, 3, 4))
        train_questions = {row["question"] for row in split_rows["train"]}
        validation_questions = {row["question"] for row in split_rows["validation"]}
        self.assertTrue(train_questions.isdisjoint(validation_questions))

    def test_reasoning_episodes_are_held_out_as_whole_groups(self) -> None:
        splits = {}
        for split, expected_count in (("train", 1288), ("validation", 322)):
            path = ROOT / "curriculum_qa" / f"logic_reasoning_{split}.jsonl"
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), expected_count)
            splits[split] = {
                (json.dumps(row["context"], sort_keys=True), row["question"])
                for row in rows
            }
        self.assertTrue(splits["train"].isdisjoint(splits["validation"]))


if __name__ == "__main__":
    unittest.main()
