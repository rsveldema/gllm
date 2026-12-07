import io
import subprocess
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from score import CLI, load_questions, score_questions


ROOT = Path(__file__).resolve().parents[1]


class ScoringTests(unittest.TestCase):
    def test_scoring_set_has_held_out_questions(self) -> None:
        questions = load_questions(ROOT / "tests" / "score_questions.jsonl")

        self.assertEqual(len(questions), 10)
        self.assertEqual(questions[0], ("What is 34 + 56?", "90"))

    def test_score_calls_cli_and_counts_exact_matches_and_errors(self) -> None:
        checkpoint = Path("/tmp/model.pt")
        questions = [("What is 2 + 2?", "4"), ("What is 3 + 3?", "6")]
        results = [
            subprocess.CompletedProcess([], 0, "4\n", ""),
            subprocess.CompletedProcess([], 1, "", "Could not answer question"),
        ]
        with (
            patch("score.subprocess.run", side_effect=results) as run,
            redirect_stdout(io.StringIO()) as output,
        ):
            score = score_questions(checkpoint, questions)

        self.assertEqual(score, (1, 2))
        self.assertEqual(run.call_count, 2)
        self.assertEqual(run.call_args_list[0].args[0][1], str(CLI))
        self.assertEqual(run.call_args_list[0].args[0][-2:], ["--question", questions[0][0]])
        self.assertEqual(run.call_args_list[0].kwargs["check"], False)
        self.assertIn("Score: 1/2 (50.0%)", output.getvalue())
        self.assertIn("Could not answer question", output.getvalue())


if __name__ == "__main__":
    unittest.main()
