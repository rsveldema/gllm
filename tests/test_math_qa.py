import json
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from gllm.bpe import PLACE_DIGIT_BASE
from train import (
    ANSWER_END, ANSWER_TOKEN_PREFIX, BYTE_TOKENIZER, PLACE_TOKEN_PREFIX,
    _qa_training_groups, _render_place_answer,
)


ROOT = Path(__file__).resolve().parents[1]


class MathQuestionTests(unittest.TestCase):
    def test_addition_generalization_pairs_are_correct_reversed_and_held_out(self) -> None:
        path = ROOT / "curriculum_qa" / "arithmetic_addition_generalization.jsonl"
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        score_questions = {
            json.loads(line)["question"]
            for line in (ROOT / "tests" / "score_questions.jsonl").read_text(encoding="utf-8").splitlines()
        }
        pairs = {}
        for record in records:
            match = re.fullmatch(r"What is (\d+) \+ (\d+)\?", record["question"])
            self.assertIsNotNone(match)
            assert match is not None
            left, right = int(match[1]), int(match[2])
            self.assertEqual(int(record["answer"]), left + right)
            pairs[(left, right)] = record["answer"]

        self.assertEqual(len(records), 40)
        self.assertTrue(all((right, left) in pairs for left, right in pairs))
        self.assertFalse(score_questions & {record["question"] for record in records})
        self.assertEqual(len(_qa_training_groups([path])), 20)

    def test_context_recall_examples_preserve_facts_across_irrelevant_turns(self) -> None:
        path = ROOT / "curriculum_qa" / "context_recall.jsonl"
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        groups = _qa_training_groups([path])
        episodes: dict[str, list[dict]] = {}

        self.assertEqual(len(groups), 48)
        self.assertTrue(all(len(group) == 7 for group in groups))
        for record in records:
            if record["context"]:
                root_question = record["context"][0]["question"]
            else:
                root_question = record["question"]
            episodes.setdefault(root_question, []).append(record)

        self.assertEqual(len(episodes), 48)
        irrelevant_statements = []
        assignments = set()
        for root_question, episode in episodes.items():
            match = re.fullmatch(r"Assume that X is (.+)\.", root_question)
            self.assertIsNotNone(match, root_question)
            assert match is not None
            x_value = match[1]
            self.assertEqual(len(episode), 7)

            history = []
            for record in episode[:4]:
                self.assertEqual(record["context"], history)
                self.assertEqual(record["answer"], "ok.")
                history.append({
                    "type": "exchange",
                    "question": record["question"],
                    "answer": record["answer"],
                })
            self.assertFalse(episode[1]["question"].startswith("Assume"))
            irrelevant_statements.append(episode[1]["question"])
            y_match = re.fullmatch(r"Assume that Y is (.+)\.", episode[2]["question"])
            self.assertIsNotNone(y_match, episode[2]["question"])
            assert y_match is not None
            y_value = y_match[1]
            assignments.add((x_value, y_value))
            self.assertFalse(episode[3]["question"].startswith("Assume"))
            irrelevant_statements.append(episode[3]["question"])

            expected_sum = (
                str(int(x_value) + int(y_value))
                if x_value.isdecimal() and y_value.isdecimal()
                else x_value + y_value
            )
            answers = {record["question"]: record["answer"] for record in episode[4:]}
            self.assertEqual(
                answers,
                {
                    "What is x?": x_value,
                    "What is y?": y_value,
                    "What is X + Y?": expected_sum,
                },
            )
            self.assertTrue(all(record["context"] == history for record in episode[4:]))
        self.assertIn(("123", "5"), assignments)
        self.assertEqual(len(irrelevant_statements), 96)
        self.assertEqual(len(set(irrelevant_statements)), 96)

    def test_addition_curriculum_covers_single_digit_pairs_without_answers_drifting(self) -> None:
        path = ROOT / "curriculum_qa" / "arithmetic_addition.jsonl"
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        groups = _qa_training_groups([path])
        examples: dict[tuple[int, int], dict[str, set[str]]] = {}

        self.assertEqual(sum(len(group) for group in groups), len(records))
        for record in records:
            match = re.fullmatch(r"What is ([0-9]) \+ ([0-9])(\?)?", record["question"])
            self.assertIsNotNone(match, record["question"])
            assert match is not None
            left, right = int(match[1]), int(match[2])
            self.assertEqual(record["answer"], str(left + right))
            context = record["context"]
            if not context:
                context_type = "none"
            else:
                self.assertEqual(len(context), 1)
                entry = context[0]
                self.assertEqual(entry["type"], "text")
                if match := re.fullmatch(r"A (\w+) (\w+) rests in the garden\.", entry["text"]):
                    context_type = "plain"
                else:
                    distractors = re.fullmatch(
                        r"The shelf holds (\d+) books, and the clock shows (\d+) minutes\.",
                        entry["text"],
                    )
                    self.assertIsNotNone(distractors, entry["text"])
                    assert distractors is not None
                    self.assertGreaterEqual(int(distractors[1]), 20)
                    self.assertGreaterEqual(int(distractors[2]), 40)
                    context_type = "numeric"
            examples.setdefault((left, right), {}).setdefault(
                record["question"], set()
            ).add(context_type)

        self.assertEqual(set(examples), {(left, right) for left in range(10) for right in range(10)})
        for questions in examples.values():
            self.assertEqual(len(questions), 2)
            self.assertTrue(all(
                contexts == {"none", "plain", "numeric"}
                for contexts in questions.values()
            ))

    def test_math_jsonl_examples_supervise_answer_tokens(self) -> None:
        path = ROOT / "curriculum_qa" / "math.jsonl"
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        groups = _qa_training_groups([path])
        self.assertEqual(len(groups), len(records))
        for record, (graph,) in zip(records, groups, strict=True):
            target_labels = [graph.labels[index] for index in graph.target_nodes[:-1]]
            if target_labels and target_labels[0].startswith(PLACE_TOKEN_PREFIX):
                target_tokens = [int(label.removeprefix(PLACE_TOKEN_PREFIX)) for label in target_labels]
                answer = _render_place_answer(target_tokens)
            else:
                target_tokens = [int(label.removeprefix(ANSWER_TOKEN_PREFIX)) for label in target_labels]
                answer = BYTE_TOKENIZER.decode(target_tokens)
            self.assertEqual(answer, record["answer"])

    def test_training_keeps_labeled_answers_without_calculating_them(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "math.jsonl"
            path.write_text('{"context":[],"question":"What is 2 + 3?","answer":"6"}\n', encoding="utf-8")
            [[graph]] = _qa_training_groups([path])
            self.assertEqual(
                [graph.labels[index] for index in graph.target_nodes],
                [f"{PLACE_TOKEN_PREFIX}{PLACE_DIGIT_BASE + 6}", ANSWER_END],
            )
