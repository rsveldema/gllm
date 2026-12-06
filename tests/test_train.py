import csv
import hashlib
import json
import math
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from train import _tool_training_graphs


ROOT = Path(__file__).resolve().parents[1]


class TrainingScriptTests(unittest.TestCase):
    def test_tool_routing_records_mask_only_the_tool_answers(self) -> None:
        dataset = ROOT / "curriculum_qa" / "tool_routing.jsonl"
        records = [
            json.loads(line)
            for line in dataset.read_text(encoding="utf-8").splitlines()
        ]
        config = json.loads(
            (ROOT / "configs" / "train-config.json").read_text(encoding="utf-8")
        )
        grammars = tuple(ROOT / name for name in config["grammars"])
        graphs = _tool_training_graphs([dataset], grammars)

        self.assertEqual(len(graphs), len(records))
        for record, graph in zip(records, graphs, strict=True):
            answer_start = len(record["question"]) + len(" <answer> ")
            answer_end = answer_start + len(record["answer"])
            expected_targets = tuple(
                index for index, position in enumerate(graph.token_positions)
                if position is not None and answer_start <= position < answer_end
            )
            self.assertEqual(graph.target_nodes, expected_targets)
            self.assertTrue(any(
                graph.labels[index] == "token:<tool>"
                for index in graph.target_nodes
            ))

    def test_training_saves_checkpoint_and_validation_diagnostics(self) -> None:
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pt"
            omitted_log = Path(directory) / "omitted.log"
            invalid_example = Path(directory) / "invalid.txt"
            invalid_example.write_text("unparseable words for this grammar", encoding="utf-8")
            config = Path(directory) / "train.json"
            grammar = Path(directory) / "starter.bnf"
            shutil.copyfile(ROOT / "grammars" / "simple_english.bnf", grammar)
            settings = {
                "device": "cpu",
                "skip_unparseable": True,
                "output": str(checkpoint),
                "omitted_log": str(omitted_log),
                "grammars": [str(grammar)],
                "qa_data": [],
                "data": [
                    "tests/examples/english_basic.txt",
                    "tests/examples/english_relations.txt",
                    str(invalid_example),
                ],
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
            plateau = checkpoint.with_suffix(".plateau.json")
            self.assertFalse(plateau.exists())
            metrics = checkpoint.with_suffix(".metrics.csv")
            with metrics.open(encoding="utf-8", newline="") as stream:
                [epoch] = csv.DictReader(stream)
            self.assertEqual(epoch["epoch"], "1")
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
            self.assertIn("best checkpoint", completed.stdout)
            self.assertIn("skipped 1 documents", completed.stderr)
            self.assertIn(f"{invalid_example}:1", omitted_log.read_text(encoding="utf-8"))
            cache_dir = checkpoint.parent / "parse-cache"
            checksum = hashlib.sha256(hashlib.sha256(grammar.read_bytes()).digest()).hexdigest()
            original_entries = list((cache_dir / checksum).glob("*.json.gz"))
            self.assertEqual(len(original_entries), 3)
            extra_cache = cache_dir / "other-checksum"
            extra_cache.mkdir()
            (extra_cache / "stale.json.gz").touch()

            cached = subprocess.run(
                [*command, "--check-data"],
                cwd=ROOT, check=True, capture_output=True, text=True,
            )
            self.assertEqual(cached.stdout.strip(), "2")
            self.assertIn("3 cached", cached.stderr)
            self.assertFalse(extra_cache.exists())
            self.assertIn("skipped 1 documents", cached.stderr)
            self.assertEqual(len(omitted_log.read_text(encoding="utf-8").splitlines()), 1)

            invalid_example.write_text("You have an answer.", encoding="utf-8")
            updated = subprocess.run(
                [*command, "--check-data"],
                cwd=ROOT, check=True, capture_output=True, text=True,
            )
            self.assertEqual(updated.stdout.strip(), "3")
            self.assertIn("2 cached", updated.stderr)
            self.assertEqual(omitted_log.read_text(encoding="utf-8"), "")

            with grammar.open("a", encoding="utf-8") as stream:
                stream.write("\n# Change the grammar fingerprint.\n")
            settings["data"].remove(str(invalid_example))
            config.write_text(json.dumps(settings), encoding="utf-8")
            changed_grammar = subprocess.run(
                [*command, "--check-data"],
                cwd=ROOT, check=True, capture_output=True, text=True,
            )
            self.assertEqual(changed_grammar.stdout.strip(), "2")
            self.assertIn("0 cached", changed_grammar.stderr)
            self.assertIn("Removed stale parse cache", changed_grammar.stderr)
            self.assertFalse(any(path.exists() for path in original_entries))
            self.assertFalse((cache_dir / checksum).exists())
            checksum = hashlib.sha256(hashlib.sha256(grammar.read_bytes()).digest()).hexdigest()
            self.assertEqual(len(list((cache_dir / checksum).glob("*.json.gz"))), 2)

            plateau_run = subprocess.run(
                [*command, "--epochs", "2", "--patience", "1", "--min-improvement", "0.99"],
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


if __name__ == "__main__":
    unittest.main()
