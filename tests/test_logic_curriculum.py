import unittest
from pathlib import Path

from gllm import GrammarParser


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


if __name__ == "__main__":
    unittest.main()
