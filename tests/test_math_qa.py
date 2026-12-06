import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from gllm import GrammarParser, RelationalGraphPredictor
from cli import NextWordPredictor
from train import (
    MASK_LABEL,
    STRUCTURAL_RELATIONS,
    UNKNOWN_LABEL,
    UNKNOWN_RELATION,
    _math_training_graphs,
    _question_groups,
)


ROOT = Path(__file__).resolve().parents[1]
TRAIN_CONFIG = json.loads(
    (ROOT / "configs" / "train-config.json").read_text(encoding="utf-8")
)
GRAMMARS = tuple(ROOT / path for path in TRAIN_CONFIG["grammars"])


class MathQuestionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        grammar = ROOT / "grammars" / "algebra.bnf"
        cls.curriculum = GrammarParser.from_file([grammar, grammar.with_name("logic.bnf")])

    def test_math_jsonl_examples_supervise_answer_tokens(self) -> None:
        path = ROOT / "curriculum_qa" / "math.jsonl"
        graphs = _math_training_graphs([path], GRAMMARS)
        self.assertEqual(len(graphs), 24)
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(records), 24)
        for record, graph in zip(records, graphs):
            target_tokens = [
                graph.labels[index].removeprefix("token:")
                for index in graph.target_nodes
            ]
            self.assertEqual(target_tokens, record["answer"].split())
        groups = _question_groups(
            [path],
            GRAMMARS,
            GrammarParser.from_file([ROOT / "grammars" / "code_question.bnf"]),
        )
        self.assertEqual(groups, [])
        self.assertFalse((ROOT / "curriculum" / "math" / "questions.txt").exists())

    def test_training_keeps_labeled_answers_without_calculating_them(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "math.jsonl"
            path.write_text(
                '{"domain":"math","question":"What is 2 + 3?","answer":"6"}\n',
                encoding="utf-8",
            )
            [graph] = _math_training_graphs([path], GRAMMARS)
            self.assertEqual(
                [graph.labels[index] for index in graph.target_nodes],
                ["token:6"],
            )

    def test_math_answer_generation_uses_model_predictions(self) -> None:
        graphs = _math_training_graphs(
            [ROOT / "curriculum_qa" / "math.jsonl"],
            GRAMMARS,
        )
        labels = sorted({label for graph in graphs for label in graph.labels})
        vocabulary = {
            label: index
            for index, label in enumerate([UNKNOWN_LABEL, MASK_LABEL, *labels])
        }
        relations = {
            name for graph in graphs for name, *_ in graph.edges
        } | set(STRUCTURAL_RELATIONS)
        relation_ids = {
            name: index
            for index, name in enumerate([UNKNOWN_RELATION, *sorted(relations)])
        }
        model = RelationalGraphPredictor(
            len(vocabulary),
            hidden_dim=8,
            num_relations=len(relation_ids),
            num_layers=1,
            dropout=0,
        )
        with torch.no_grad():
            model.output_projection.bias.zero_()
            model.output_projection.bias[vocabulary["token:14"]] = 30
            model.output_projection.bias[vocabulary["token:."]] = 20
        model.eval()

        predictor = NextWordPredictor.__new__(NextWordPredictor)
        predictor.vocabulary = vocabulary
        predictor.relations = relation_ids
        predictor.parser = GrammarParser.from_file(GRAMMARS)
        predictor.math_parser = GrammarParser.from_file(
            [ROOT / "grammars" / "algebra.bnf"]
        )
        predictor.model = model
        predictor.tokens = tuple(
            sorted(label.removeprefix("token:") for label in vocabulary if label.startswith("token:"))
        )
        predictor.words = tuple(token for token in predictor.tokens if token.isalpha())

        self.assertEqual(predictor.answer_math("What is 2 + 3 * 4?"), "14")

    def test_math_curriculum_parses(self) -> None:
        for path in sorted((ROOT / "curriculum/math").glob("*.md")):
            with self.subTest(path=path.name):
                source = path.read_text(encoding="utf-8")
                tree = self.curriculum.parse(source).to_annotated_tree(resolve_ambiguity=True)
                links = [
                    edge for node in tree.iter_subtrees()
                    for edge in getattr(node.meta, "relations", ())
                    if edge.name == "procedure_next_step"
                ]
                self.assertEqual(len(links), sum(bool(line.strip()) for line in source.splitlines()) - 1)
