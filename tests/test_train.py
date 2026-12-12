import csv
import json
import math
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from gllm.bpe import PLACE_DIGIT_BASE
from train import (
    ANSWER_END,
    ANSWER_TOKEN_PREFIX,
    PLACE_TOKEN_PREFIX,
    _qa_training_groups,
    _split_graphs,
    _move_batch,
    _qa_example_groups,
    _tensorize_graphs,
    _text_answer_graph,
    _qa_jsonl_record,
    RelationalGraphPredictor,
    UNKNOWN_LABEL,
    UNKNOWN_RELATION,
)


ROOT = Path(__file__).resolve().parents[1]


class TrainingScriptTests(unittest.TestCase):
    def test_arithmetic_variants_stay_in_one_group(self) -> None:
        questions = [
            "What is 23 + 4?",
            "Show the steps for 4 + 023.",
            "What is 4 + 23?",
            "What is 23 times 4?",
            "Show the steps for 4 × 23.",
        ]
        with TemporaryDirectory() as directory:
            data = Path(directory) / "arithmetic.jsonl"
            data.write_text("\n".join(
                _qa_jsonl_record([], question, "27" if index < 3 else "92")
                for index, question in enumerate(questions)
            ), encoding="utf-8")
            groups = _qa_example_groups([data])
        self.assertEqual([[example.question for example in group] for group in groups],
                         [questions[:3], questions[3:]])

    def test_arithmetic_prompt_uses_atomic_unicode_place_tokens(self) -> None:
        question = "What is 234 + 56?"
        prompt = _text_answer_graph("<test>", _qa_jsonl_record([], question, ""))
        answered = _text_answer_graph("<test>", _qa_jsonl_record([], question, "290"))

        def place_ids(graph):
            return [int(label.removeprefix(PLACE_TOKEN_PREFIX)) - PLACE_DIGIT_BASE
                    for label in graph.labels if label.startswith(PLACE_TOKEN_PREFIX)]

        for graph in (prompt, answered):
            self.assertTrue(all(
                source < target or relation in {
                    "less_significant_digit", "left_operand", "right_operand",
                    "column_left_digit", "column_right_digit", "less_significant_column",
                }
                for relation, source, target, _ in graph.edges
            ))
            self.assertFalse(any(label.startswith("arithmetic:") for label in graph.labels))
            self.assertEqual(place_ids(graph), [22, 13, 4, 15, 6, 20])
            [operator_node] = [
                index for index, label in enumerate(graph.labels)
                if label == "arithmetic_operator:add"
            ]
            place_nodes = [
                index for index, label in enumerate(graph.labels)
                if index < operator_node and label.startswith(PLACE_TOKEN_PREFIX)
            ]
            self.assertEqual(
                [(source, target) for relation, source, target, _ in graph.edges
                 if relation == "more_significant_digit"],
                [(place_nodes[0], place_nodes[1]), (place_nodes[1], place_nodes[2]),
                 (place_nodes[3], place_nodes[4])],
            )
            self.assertEqual(
                [(source, target) for relation, source, target, _ in graph.edges
                 if relation == "less_significant_digit"],
                [(place_nodes[1], place_nodes[0]), (place_nodes[2], place_nodes[1]),
                 (place_nodes[4], place_nodes[3])],
            )
            self.assertEqual(
                [(source, target) for relation, source, target, _ in graph.edges
                 if relation == "left_operand"],
                [(operator_node, node) for node in place_nodes[:3]],
            )
            self.assertEqual(
                [(source, target) for relation, source, target, _ in graph.edges
                 if relation == "right_operand"],
                [(operator_node, node) for node in place_nodes[3:]],
            )
            self.assertEqual(
                [(source, target) for relation, source, target, _ in graph.edges
                 if relation == "left_operand_of"],
                [(node, operator_node) for node in place_nodes[:3]],
            )
            self.assertEqual(
                [(source, target) for relation, source, target, _ in graph.edges
                 if relation == "right_operand_of"],
                [(node, operator_node) for node in place_nodes[3:]],
            )
            column_nodes = [
                index for index, label in enumerate(graph.labels)
                if label.startswith("arithmetic_column:")
            ]
            self.assertEqual(
                [graph.labels[node] for node in column_nodes],
                ["arithmetic_column:2", "arithmetic_column:1", "arithmetic_column:0"],
            )
            missing_zero = next(
                index for index, label in enumerate(graph.labels)
                if index > operator_node and label == f"{PLACE_TOKEN_PREFIX}{PLACE_DIGIT_BASE + 20}"
            )
            self.assertEqual(
                [(source, target) for relation, source, target, _ in graph.edges
                 if relation == "column_left_digit"],
                list(zip(column_nodes, place_nodes[:3], strict=True)),
            )
            self.assertEqual(
                [(source, target) for relation, source, target, _ in graph.edges
                 if relation == "column_right_digit"],
                [(column_nodes[0], missing_zero),
                 (column_nodes[1], place_nodes[3]), (column_nodes[2], place_nodes[4])],
            )
        self.assertEqual(
            [answered.labels[i] for i in answered.target_nodes],
            [f"{ANSWER_TOKEN_PREFIX}{ord(digit)}" for digit in "290"] + [ANSWER_END],
        )

        multiplication = _text_answer_graph("<test>", _qa_jsonl_record([], "1234567890 times 2", ""))
        self.assertEqual(
            place_ids(multiplication),
            [91, 82, 73, 64, 55, 46, 37, 28, 19, 0, 2, 90, 80, 70, 60, 50, 40, 30, 20, 10],
        )
        ordinary = _text_answer_graph("<test>", _qa_jsonl_record([], "Read chapter 42.", ""))
        self.assertEqual(place_ids(ordinary), [])

    def test_batch_predictions_match_independent_graphs(self) -> None:
        parsed = [
            _text_answer_graph("<test>", _qa_jsonl_record([], question, answer))
            for question, answer in [("First?", "Yes."), ("Second?", "No, thank you.")]
        ]
        labels = sorted({UNKNOWN_LABEL, *(label for graph in parsed for label in graph.labels)})
        relations = sorted({UNKNOWN_RELATION, *(edge[0] for graph in parsed for edge in graph.edges)})
        graphs = _tensorize_graphs(
            parsed,
            {label: index for index, label in enumerate(labels)},
            {relation: index for index, relation in enumerate(relations)},
        )
        model = RelationalGraphPredictor(
            vocab_size=len(labels), hidden_dim=8, num_relations=len(relations), num_layers=2,
        ).eval()

        def predictions(batch):
            ids, edges, weights, targets = _move_batch(batch, torch.device("cpu"))
            return model(ids, edges, weights)[targets]

        with torch.inference_mode():
            torch.testing.assert_close(
                predictions(graphs), torch.cat([predictions([graph]) for graph in graphs]),
            )

    def test_all_datasets_use_one_qa_answer_objective(self) -> None:
        paths = sorted((ROOT / "curriculum_qa").glob("*.jsonl"))
        for path in paths:
            with self.subTest(path=path.name):
                records = [json.loads(line) for line in path.read_text().splitlines()]
                groups = _qa_training_groups([path])
                self.assertTrue(groups)
                self.assertTrue(all(set(record) == {"context", "question", "answer"} for record in records))
                for graph in (graph for group in groups for graph in group):
                    *targets, end = graph.target_nodes
                    self.assertTrue(all(
                        graph.labels[index].startswith((ANSWER_TOKEN_PREFIX, PLACE_TOKEN_PREFIX))
                        for index in targets
                    ))
                    self.assertEqual(graph.labels[end], ANSWER_END)
                    self.assertTrue(all(
                        source < target or relation in {
                            "less_significant_digit", "left_operand", "right_operand",
                            "column_left_digit", "column_right_digit", "less_significant_column",
                        }
                        for relation, source, target, _ in graph.edges
                    ))

    def test_coding_score_separates_reproduction_and_unseen_basics(self) -> None:
        scorer = [
            json.loads(line)
            for line in (ROOT / "tests" / "score_coding.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        manifest = json.loads(
            (ROOT / "configs" / "focused-learning.example.json").read_text(encoding="utf-8")
        )
        topic = next(topic for topic in manifest["topics"] if topic["name"] == "coding")
        paths = [(ROOT / "configs" / path).resolve() for path in topic["data"]]
        groups = _qa_example_groups(paths)
        training, _ = _split_graphs(groups, 0.2, 42)
        training_pairs = {
            (example.question, example.answer)
            for group in training
            for example in group
        }
        curriculum_questions = {
            record["question"]
            for path in (ROOT / "curriculum_qa").glob("*.jsonl")
            for record in map(json.loads, path.read_text(encoding="utf-8").splitlines())
        }

        self.assertEqual(len(scorer), 10)
        self.assertTrue(all(
            (record["question"], record["answer"]) in training_pairs
            for record in scorer[:5]
        ))
        self.assertTrue(all(record["question"] not in curriculum_questions for record in scorer[5:]))

    def test_dynamic_programming_curriculum_has_fibonacci_and_eight_variations(self) -> None:
        path = ROOT / "curriculum_qa" / "coding_dynamic_programming.jsonl"
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(records), 10)
        self.assertIn("def fibonacci_recursive(n):", records[0]["answer"])
        self.assertIn("fibonacci_recursive(n - 1)", records[0]["answer"])
        self.assertIn("def fibonacci_iterative(n):", records[1]["answer"])
        self.assertNotIn("fibonacci_iterative(", records[1]["answer"].splitlines()[-1])
        self.assertEqual(len(records[2:]), 8)
        self.assertTrue(_qa_training_groups([path]))

    def test_training_saves_checkpoint_and_validation_diagnostics(self) -> None:
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pt"
            omitted_log = Path(directory) / "omitted.log"
            qa_examples = Path(directory) / "qa.jsonl"
            qa_examples.write_text(
                '{"context":[],"question":"What is 2 + 3?","answer":"5"}\n'
                '{"context":[],"question":"What is 3 + 3?","answer":"6"}\n'
                '{"context":[],"question":"What is 4 + 3?","answer":"7"}\n'
                '{"context":[],"question":"What is 5 + 3?","answer":"8"}\n',
                encoding="utf-8",
            )
            config = Path(directory) / "train.json"
            settings = {
                "device": "cpu",
                "precision": "float32",
                "skip_unparseable": True,
                "output": str(checkpoint),
                "omitted_log": str(omitted_log),
                "hidden_dim": 16,
                "layers": 2,
                "data": [str(qa_examples)],
            }
            config.write_text(json.dumps(settings), encoding="utf-8")
            command = [
                sys.executable,
                str(ROOT / "train.py"),
                "--config",
                str(config),
                "--epochs",
                "1",
            ]

            completed = subprocess.run(
                command,
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
            )

            diagnostics = checkpoint.with_name("model.diagnostics.json")
            self.assertTrue(checkpoint.is_file())
            self.assertTrue(diagnostics.is_file())
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.assertIsInstance(payload["bpe_merges"], list)
            self.assertTrue(all(f"{ANSWER_TOKEN_PREFIX}{byte}" in payload["vocabulary"] for byte in range(256)))
            inference = subprocess.run(
                [sys.executable, str(ROOT / "cli.py"), str(checkpoint),
                 "--question", "What is 2 + 3?"],
                cwd=ROOT, capture_output=True, text=True, timeout=20,
            )
            if inference.returncode:
                self.assertRegex(
                    inference.stderr, r"Could not answer question: (answer:|model generated invalid UTF-8)",
                )
            plateau = checkpoint.with_suffix(".plateau.json")
            self.assertFalse(plateau.exists())
            metrics = checkpoint.with_suffix(".metrics.csv")
            with metrics.open(encoding="utf-8", newline="") as stream:
                [epoch] = csv.DictReader(stream)
            self.assertEqual(epoch["epoch"], "1")
            for split in ("train", "validation"):
                self.assertGreater(int(epoch[f"{split}_qa_targets"]), 0)
                self.assertEqual(float(epoch[f"{split}_loss"]), float(epoch[f"{split}_qa_loss"]))
            self.assertAlmostEqual(
                float(epoch["train_perplexity"]), math.exp(float(epoch["train_loss"])),
            )
            self.assertAlmostEqual(
                float(epoch["validation_perplexity"]), math.exp(float(epoch["validation_loss"])),
            )
            plot = metrics.with_suffix(".png")
            subprocess.run(
                [sys.executable, str(ROOT / "visualize.py"), str(metrics), "--output", str(plot)],
                check=True, capture_output=True, text=True,
            )
            self.assertEqual(plot.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            report = json.loads(diagnostics.read_text(encoding="utf-8"))
            self.assertEqual(report["best_epoch"], 1)
            self.assertIn("by_parent_rule", report)
            self.assertIn("by_relation", report)
            self.assertEqual(report["latest_validation"]["epoch"], 1)
            workload = report["latest_validation"]["by_workload"]["qa"]
            self.assertEqual(workload["targets"], int(epoch["validation_qa_targets"]))
            self.assertEqual(workload["accuracy"], float(epoch["validation_qa_accuracy"]))
            self.assertEqual(
                set(report["latest_validation"]["by_target_vocabulary"]), {"in_vocabulary"},
            )
            self.assertIn("best checkpoint", completed.stdout)
            self.assertIn(
                "Loaded 4 QA groups",
                completed.stderr,
            )
            self.assertEqual(omitted_log.read_text(encoding="utf-8"), "")
            checked = subprocess.run(
                [*command, "--check-data"], cwd=ROOT, check=True, capture_output=True, text=True,
            )
            self.assertEqual(checked.stdout.strip(), "4")

            config.write_text(json.dumps({**settings, "patience": 1}), encoding="utf-8")
            plateau_run = subprocess.run(
                [*command, "--epochs", "2", "--min-improvement", "0.99"],
                cwd=ROOT, check=True, capture_output=True, text=True,
            )
            plateau_report = json.loads(plateau.read_text(encoding="utf-8"))
            self.assertIn("plateau report:", plateau_run.stdout)
            self.assertEqual(plateau_report["epoch"], 2)
            self.assertEqual(plateau_report["best_epoch"], 1)
            rules = plateau_report["highest_loss_rules"]
            losses = [rule["mean_loss"] for rule in rules]
            self.assertTrue(losses)
            self.assertEqual(losses, sorted(losses, reverse=True))
            self.assertTrue(all(rule["count"] > 0 for rule in rules))

            qa_examples.write_text(
                qa_examples.read_text(encoding="utf-8")
                + '{"context":[],"question":"Broken?","answer":"@@@ %%%"}\n',
                encoding="utf-8",
            )
            rejected = subprocess.run(
                [*command, "--check-data"], cwd=ROOT, capture_output=True, text=True,
            )
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn(f"{qa_examples}:5: answer: no prose grammar matched", rejected.stderr)


if __name__ == "__main__":
    unittest.main()
