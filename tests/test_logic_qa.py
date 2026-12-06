import unittest
from pathlib import Path

from gllm import GrammarParser
from gllm.qa import ANSWER_CANDIDATE, LOGIC_SUPPORTED, question_tree


GRAMMARS = Path(__file__).resolve().parents[1] / "grammars"


class LogicQuestionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        parser = GrammarParser.from_file([GRAMMARS / "logic.bnf"], start_symbol="logic_qa_context")
        cls.context = parser.parse(
            "If P holds then Q holds. If Q holds then R holds. If X holds then Y holds."
        ).to_annotated_tree(resolve_ambiguity=True)
        cls.questions = GrammarParser.from_file([GRAMMARS / "code_question.bnf"])

    def test_support_follows_implications_in_the_given_direction(self) -> None:
        result = question_tree("Which follows from P, Y or R?", self.context, self.questions)
        edges = result.meta.relations
        self.assertEqual([str(edge.target) for edge in edges if edge.name == ANSWER_CANDIDATE], ["Y", "R"])
        self.assertEqual([str(edge.target) for edge in edges if edge.name == LOGIC_SUPPORTED], ["R"])

    def test_requires_exactly_one_supported_choice(self) -> None:
        for question in ("Which follows from P, Q or R?", "Which follows from R, P or Y?"):
            with self.subTest(question=question), self.assertRaisesRegex(ValueError, "exactly one"):
                question_tree(question, self.context, self.questions)
