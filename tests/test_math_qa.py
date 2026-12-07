import json
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from train import ANSWER_END, ANSWER_TOKEN_PREFIX, BYTE_TOKENIZER, _completion_training_groups, _document_completion_graphs


ROOT = Path(__file__).resolve().parents[1]


class MathQuestionTests(unittest.TestCase):
    def test_addition_curriculum_covers_single_digit_pairs_without_answers_drifting(self) -> None:
        path = ROOT / "curriculum_qa" / "arithmetic_addition.jsonl"
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        groups = _completion_training_groups([path])
        examples: dict[tuple[int, int], set[str]] = {}

        self.assertEqual(len(groups), len(records))
        for record in records:
            match = re.fullmatch(r"What is ([0-9]) \+ ([0-9])(\?)?", record["question"])
            self.assertIsNotNone(match, record["question"])
            assert match is not None
            left, right = int(match[1]), int(match[2])
            self.assertEqual(record["context"], [])
            self.assertEqual(record["answer"], str(left + right))
            examples.setdefault((left, right), set()).add(record["question"])

        self.assertEqual(set(examples), {(left, right) for left in range(10) for right in range(10)})
        self.assertTrue(all(len(questions) == 2 for questions in examples.values()))

    def test_math_jsonl_examples_supervise_answer_tokens(self) -> None:
        path = ROOT / "curriculum_qa" / "math.jsonl"
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        groups = _completion_training_groups([path])
        self.assertEqual(len(groups), len(records))
        for record, (graph,) in zip(records, groups, strict=True):
            target_tokens = [
                int(graph.labels[index].removeprefix(ANSWER_TOKEN_PREFIX))
                for index in graph.target_nodes[:-1]
            ]
            self.assertEqual(BYTE_TOKENIZER.decode(target_tokens), record["answer"])

    def test_training_keeps_labeled_answers_without_calculating_them(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "math.jsonl"
            path.write_text('{"context":[],"question":"What is 2 + 3?","answer":"6"}\n', encoding="utf-8")
            [[graph]] = _completion_training_groups([path])
            self.assertEqual(
                [graph.labels[index] for index in graph.target_nodes],
                [f"{ANSWER_TOKEN_PREFIX}{ord('6')}", ANSWER_END],
            )

    def test_math_curriculum_text_is_preserved_in_answer_windows(self) -> None:
        for path in sorted((ROOT / "curriculum/math").glob("*.md")):
            with self.subTest(path=path.name):
                source = path.read_text(encoding="utf-8")
                graphs = _document_completion_graphs(str(path), source)
                reconstructed = BYTE_TOKENIZER.decode(
                    int(graph.labels[index].removeprefix(ANSWER_TOKEN_PREFIX))
                    for graph in graphs for index in graph.target_nodes[:-1]
                )
                self.assertEqual(reconstructed, source)
