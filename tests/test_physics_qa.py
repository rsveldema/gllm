import json
import re
import unittest
from pathlib import Path

import generate_measurement_file_physics
import generate_physics_expert
import generate_physics_mechanics
import generate_physics_narrative
import generate_physics_predictions
import generate_physics_practice
from gllm import ParseError
from gllm.bpe import ByteBPE
from gllm.completion_syntax import syntax_trees
from gllm.physics_graph import physics_graph
from gllm.tool_call import parse_tool_call, parse_tool_reply
from train import _qa_jsonl_record, _qa_training_groups, _text_answer_graph

ROOT = Path(__file__).resolve().parents[1]
import pytest

pytestmark = pytest.mark.smoke


class PhysicsQuestionTests(unittest.TestCase):
    def test_default_physics_examples_hold_out_entire_contexts(self) -> None:
        groups = _qa_training_groups([ROOT / "curriculum_qa" / "physics.jsonl"])
        self.assertEqual(len(groups), 11)
        self.assertEqual(sum(map(len, groups)), 12)

    def test_numeric_formula_graph_exposes_roles_and_values(self) -> None:
        context = "distance equals speed times time."
        question = "Given speed is 7 and time is 5, what is distance?"
        tokenizer = ByteBPE()
        tokenizer.fit([context, question])
        graph = physics_graph([context], question, tokenizer)
        self.assertIsNotNone(graph)
        _, edges, _ = graph
        self.assertTrue({
            "physics_lexeme", "physics_formula", "physics_lhs", "physics_operand",
            "physics_binding", "physics_value", "physics_query", "physics_operator",
        }.issubset({edge[0] for edge in edges}))

    def test_scorer_narratives_build_physics_graphs(self) -> None:
        questions = [
            json.loads(line)["question"]
            for line in (ROOT / "tests" / "score_physics.jsonl").read_text().splitlines()
        ][:5]
        for question in questions:
            with self.subTest(question=question):
                tokenizer = ByteBPE()
                tokenizer.fit([question])
                graph = physics_graph([], question, tokenizer)
                self.assertIsNotNone(graph)
                relations = {edge[0] for edge in graph[1]}
                self.assertIn("physics_query", relations)
                self.assertTrue(relations & {"physics_formula", "physics_unit"})

    def test_narrative_corpus_has_disjoint_fixed_splits(self) -> None:
        train = generate_physics_narrative.random_records(123, 100)
        validation_path = ROOT / "curriculum_qa" / "physics_narrative_validation.jsonl"
        validation = [json.loads(line) for line in validation_path.read_text().splitlines()]
        self.assertEqual((len(train), len(validation)), (803, 163))
        self.assertTrue(all(row["epoch"] == -1 for row in train + validation))
        self.assertEqual(train, generate_physics_narrative.random_records(123, 100))
        self.assertNotEqual(train, generate_physics_narrative.random_records(456, 100))
        self.assertFalse({row["question"] for row in train} & {row["question"] for row in validation})
        for records in (train, validation):
            for index, row in enumerate(records):
                if row["output_type"] != "code":
                    continue
                call = parse_tool_call(row["answer"])
                conclusion = records[index + 1]
                reply = parse_tool_reply(conclusion["context"][0]["text"])
                self.assertEqual(call.name, "calculate")
                self.assertEqual(row["question"], conclusion["question"])
                self.assertEqual(conclusion["output_type"], "prose")
                self.assertEqual(reply.return_code, 0)
                self.assertEqual(reply.stdout, conclusion["answer"])

    def test_required_physics_grammar_rejects_prose_fallback(self) -> None:
        record = _qa_jsonl_record([], "Describe a cart in ordinary prose.", "A cart.")
        with self.assertRaisesRegex(ParseError, "required physics grammar"):
            _text_answer_graph("physics.jsonl:1", record, required_grammar="physics")

    def test_expert_physics_generates_deterministic_disjoint_holdout(self) -> None:
        train = generate_physics_expert.random_records(123, 100)
        validation_path = ROOT / "curriculum_qa" / "physics_expert_validation.jsonl"
        validation = [json.loads(line) for line in validation_path.read_text().splitlines()]
        self.assertEqual((len(train), len(validation)), (1007, 207))
        self.assertTrue(all(row["epoch"] == -1 for row in train + validation))
        self.assertEqual(train, generate_physics_expert.random_records(123, 100))
        self.assertNotEqual(train, generate_physics_expert.random_records(456, 100))
        self.assertFalse({row["question"] for row in train} & {row["question"] for row in validation})
        for records in (train, validation):
            for index, row in enumerate(records):
                if row["output_type"] != "code":
                    continue
                call = parse_tool_call(row["answer"])
                conclusion = records[index + 1]
                reply = parse_tool_reply(conclusion["context"][1]["text"])
                self.assertEqual(call.name, "calculate")
                self.assertEqual(row["question"], conclusion["question"])
                self.assertEqual(row["context"], conclusion["context"][:1])
                self.assertEqual(conclusion["output_type"], "prose")
                self.assertEqual(reply.return_code, 0)
                self.assertEqual(reply.stdout, conclusion["answer"])

    def test_practice_physics_generates_fresh_deterministic_values(self) -> None:
        first = generate_physics_practice.random_records(123, 10)
        self.assertEqual(len(first), 50)
        self.assertEqual(first, generate_physics_practice.random_records(123, 10))
        self.assertNotEqual(first, generate_physics_practice.random_records(456, 10))
        self.assertEqual(len({row["question"] for row in first}), 50)
        for row in first:
            self.assertEqual(row["context"], [])
            self.assertEqual(row["epoch"], -1)
            self.assertEqual(row["output_type"], "prose")
            numbers = [int(value) for value in re.findall(r"\d+", row["question"])]
            if "kinetic energy" in row["question"]:
                expected = numbers[0] * numbers[1] ** 2 // 2
            else:
                expected = numbers[0] * numbers[1]
            self.assertEqual(int(row["answer"]), expected, row["question"])

    def test_prediction_physics_generates_fresh_prose(self) -> None:
        first = generate_physics_predictions.random_records(123)
        self.assertEqual(len(first), 5)
        self.assertEqual(first, generate_physics_predictions.random_records(123))
        self.assertNotEqual(first, generate_physics_predictions.random_records(456))
        for row in first:
            self.assertEqual(row["context"], [])
            self.assertEqual(row["epoch"], -1)
            self.assertEqual(row["output_type"], "prose")
            self.assertTrue(row["question"] and row["answer"])
            for field in ("question", "answer"):
                syntax_trees(row[field], language="prose")

    def test_mechanics_physics_generates_fresh_numeric_records(self) -> None:
        first = generate_physics_mechanics.random_records(123)
        self.assertEqual(len(first), 20)
        self.assertEqual(first, generate_physics_mechanics.random_records(123))
        self.assertNotEqual(first, generate_physics_mechanics.random_records(456))
        for row in first:
            self.assertEqual(row["context"], [])
            self.assertEqual(row["epoch"], -1)
            expected_type = "code" if " = " in row["answer"] else "prose"
            self.assertEqual(row["output_type"], expected_type)
            self.assertTrue(row["question"] and row["answer"])

    def test_large_physics_context_answers_unit_conversions(self) -> None:
        path = ROOT / "curriculum_qa" / "physics_context.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(
            row["question"],
            "What is 25 lightseconds, how many milliliters in 30 liters, and how many seconds in a year?",
        )
        context = row["context"][0]["text"]
        for line in (
            "In physics, mass measures inertia.",
            "Unit conversion: 1 liter equals 1000 milliliters.",
            "Unit conversion: 1 lightsecond equals 299792.458 kilometers.",
            "Unit conversion: 1 Julian year equals 365.25 days.",
        ):
            self.assertIn(line, context)
        self.assertIn("7494811.45", row["answer"])
        self.assertIn("30000", row["answer"])
        self.assertIn("31557600", row["answer"])
        self.assertFalse((ROOT / "curriculum" / "physics.txt").exists())
        self.assertEqual(len(_qa_training_groups([path])), 1)
        config = json.loads(
            (ROOT / "configs" / "train-focused-math.json").read_text(encoding="utf-8")
        )
        self.assertIn(
            "curriculum_qa/physics_context.jsonl",
            {source["path"] for source in config["data"]},
        )

    def test_measurement_files_are_read_then_reasoned_over(self) -> None:
        records = generate_measurement_file_physics.random_records(123, 20)
        validation_path = ROOT / "curriculum_qa" / "physics_file_measurements_validation.jsonl"
        validation = [json.loads(line) for line in validation_path.read_text().splitlines()]
        self.assertEqual((len(records), len(validation)), (200, 50))
        self.assertTrue(all(row["epoch"] == -1 for row in records + validation))
        self.assertEqual(records, generate_measurement_file_physics.random_records(123, 20))
        self.assertNotEqual(records, generate_measurement_file_physics.random_records(456, 20))
        self.assertFalse(
            {row["question"] for row in records[::2]}
            & {row["question"] for row in validation[::2]}
        )
        for request, conclusion in zip(records[::2], records[1::2]):
            call = parse_tool_call(request["answer"])
            reply = parse_tool_reply(conclusion["context"][0]["text"])
            self.assertEqual(call.name, "cat")
            self.assertEqual(request["question"], conclusion["question"])
            self.assertIn(call.arguments["path"], request["question"])
            self.assertTrue(reply.stdout)
            self.assertEqual(request["output_type"], "code")
            self.assertEqual(conclusion["output_type"], "prose")

        question = records[1]["question"]
        document = parse_tool_reply(records[1]["context"][0]["text"]).stdout
        tokenizer = ByteBPE()
        tokenizer.fit([question, document])
        graph = physics_graph([document], question, tokenizer)
        self.assertIsNotNone(graph)
        self.assertIn("physics_binding", {edge[0] for edge in graph[1]})


if __name__ == "__main__":
    unittest.main()
