import unittest
from pathlib import Path

from gllm import GrammarParser
from gllm.math_qa import math_answer


ROOT = Path(__file__).resolve().parents[1]


class MathQuestionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        grammar = ROOT / "grammars" / "algebra.bnf"
        cls.questions = GrammarParser.from_file([grammar], start_symbol="math_question")
        cls.curriculum = GrammarParser.from_file([grammar, grammar.with_name("logic.bnf")])

    def test_answers_arithmetic_algebra_and_geometry(self) -> None:
        for question, answer in (
            ("What is 2 + 3 * 4?", "14"),
            ("What is the quotient of 7 and 2?", "7/2"),
            ("What is the remainder when 17 is divided by 5?", "2"),
            ("Solve for x: -2x + 5 = 17", "x = -6"),
            ("Solve 3x + 1 = x + 8", "x = 7/2"),
            ("Solve x + 1 = x", "No solution."),
            ("What is the area of a triangle with base 6 and height 4?", "12"),
            ("What is the circumference of a circle with radius 3?", "6 * pi"),
            ("How many angles does a rectangle have?", "4"),
            ("What is the sum of the interior angles of a triangle?", "180 degrees"),
        ):
            with self.subTest(question=question):
                self.assertEqual(math_answer(question, self.questions), answer)

    def test_undefined_and_nonlinear_questions(self) -> None:
        with self.assertRaisesRegex(ValueError, "division by zero"):
            math_answer("What is 1 / 0?", self.questions)
        with self.assertRaisesRegex(ValueError, "only linear equations"):
            math_answer("Solve x * x = 4", self.questions)
        self.assertIsNone(math_answer("Which function takes int?", self.questions))

    def test_math_curriculum_parses(self) -> None:
        for path in sorted((ROOT / "curriculum/math").glob("*.txt")):
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    with self.subTest(path=path.name, line=line):
                        self.curriculum.parse(line)
