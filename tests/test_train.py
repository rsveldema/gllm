import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]


class TrainingScriptTests(unittest.TestCase):
    def test_training_saves_checkpoint_and_validation_diagnostics(self) -> None:
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pt"
            invalid_example = Path(directory) / "invalid.txt"
            invalid_example.write_text("unparseable words for this grammar", encoding="utf-8")
            command = [
                sys.executable,
                str(ROOT / "train.py"),
                "--grammar",
                str(ROOT / "grammars" / "simple_english.bnf"),
                "--data",
                str(ROOT / "tests" / "examples" / "english_basic.txt"),
                str(ROOT / "tests" / "examples" / "english_relations.txt"),
                str(invalid_example),
                "--output",
                str(checkpoint),
                "--epochs",
                "1",
                "--device",
                "cpu",
                "--skip-unparseable",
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
            report = json.loads(diagnostics.read_text(encoding="utf-8"))
            self.assertEqual(report["best_epoch"], 1)
            self.assertIn("by_parent_rule", report)
            self.assertIn("by_relation", report)
            self.assertIn("best checkpoint", completed.stdout)
            self.assertIn("skipped 1 documents", completed.stderr)


if __name__ == "__main__":
    unittest.main()
