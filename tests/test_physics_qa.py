import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from gllm import GrammarParser
from gllm.qa import ANSWER_CANDIDATE, PHYSICS_SUPPORTED, question_tree
from train import _question_groups


ROOT = Path(__file__).resolve().parents[1]


class PhysicsQuestionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.contexts = GrammarParser.from_file(
            [ROOT / "grammars" / "physics.bnf"],
            start_symbol="physics_sample",
        )
        cls.questions = GrammarParser.from_file([ROOT / "grammars" / "code_question.bnf"])

    def test_unit_and_formula_questions_are_grounded(self) -> None:
        cases = (
            (
                "The kilogram is a unit of mass.",
                "Which unit measures mass, kilogram or meter?",
                "kilogram",
            ),
            (
                "weight equals mass times gravitational acceleration.",
                "Which quantity is mass times acceleration, weight or speed?",
                "weight",
            ),
            (
                "average speed equals distance divided by elapsed time.",
                "Which quantity is distance divided by time, speed or acceleration?",
                "speed",
            ),
        )
        for context_text, question, answer in cases:
            with self.subTest(question=question):
                context = self.contexts.parse(context_text).to_annotated_tree(
                    resolve_ambiguity=True
                )
                tree = question_tree(question, context, self.questions)
                candidates = [
                    edge.target for edge in tree.meta.relations
                    if edge.name == ANSWER_CANDIDATE
                ]
                supported = [
                    edge.target for edge in tree.meta.relations
                    if edge.name == PHYSICS_SUPPORTED
                ]
                self.assertEqual([str(node) for node in supported], [answer])
                self.assertIn(answer, [str(node) for node in candidates])

    def test_default_physics_examples_load_and_validate(self) -> None:
        groups = _question_groups(
            [
                ROOT / "curriculum_qa" / "physics.jsonl",
                ROOT / "curriculum_qa" / "math.jsonl",
            ],
            (ROOT / "grammars" / "physics.bnf",),
            self.questions,
        )
        self.assertEqual(len(groups), 11)
        self.assertEqual(sum(map(len, groups)), 12)

    def test_rejects_a_mislabeled_physics_answer(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.jsonl"
            path.write_text(
                '{"domain":"physics","context":"The kilogram is a unit of mass.",'
                '"questions":[{"question":"Which unit measures mass, kilogram or meter?",'
                '"answer":"meter"}]}\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "does not match the physics context"):
                _question_groups(
                    [path],
                    (ROOT / "grammars" / "physics.bnf",),
                    self.questions,
                )


if __name__ == "__main__":
    unittest.main()
