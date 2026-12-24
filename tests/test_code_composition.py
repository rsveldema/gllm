import ast
import json
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cli
import generate_code_composition
from gllm.tool_call import parse_tool_call, parse_tool_reply
from gllm.workspace_tools import run_workspace_tool
from train import (
    BYTE_TOKENIZER,
    EpochGenerator,
    _generated_example_groups,
    _qa_example_groups,
)

ROOT = Path(__file__).resolve().parents[1]
_PATH = ROOT / "curriculum_qa" / "coding_composition.jsonl"
import pytest

pytestmark = pytest.mark.comprehensive


class CodeCompositionTests(unittest.TestCase):
    def test_static_episodes_compose_two_to_six_refactorings(self) -> None:
        records = generate_code_composition.records()
        committed = [
            json.loads(line)
            for line in _PATH.read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(records, committed)
        groups = _qa_example_groups([_PATH])
        self.assertEqual([len(group) for group in groups], [3, 4, 5, 6, 7])
        by_question: dict[str, list[dict[str, object]]] = {}
        for record in records:
            by_question.setdefault(str(record["question"]), []).append(record)
        self.assertEqual(
            sorted(len(group) - 1 for group in by_question.values()),
            [2, 3, 4, 5, 6],
        )
        for question, episode in by_question.items():
            source = str(episode[0]["context"][0]["text"])
            ast.parse(source)
            replies = []
            for index, record in enumerate(episode[:-1]):
                self.assertEqual(record["question"], question)
                self.assertEqual(record["output_type"], "code")
                self.assertEqual(
                    len(record["context"]), len(episode[0]["context"]) + index,
                )
                call = parse_tool_call(record["answer"])
                self.assertEqual(call.name, "run")
                self.assertEqual(set(call.arguments), {"code"})
                ast.parse(call.arguments["code"])
                expected_reply = episode[index + 1]["context"][-1]
                self.assertEqual(expected_reply["type"], "tool_reply")
                replies.append(expected_reply)
            final = episode[-1]
            self.assertEqual(final["output_type"], "prose")
            self.assertEqual(final["context"][1:], replies)
            self.assertTrue(str(final["answer"]).startswith("Renamed "))

            pairs = re.findall(
                r"(?:Rename|rename)(?: its class| method| parameter| local variable)?"
                r" ([A-Za-z_][\w]*(?:\.[A-Za-z_]\w*)?)"
                r" to ([A-Za-z_][\w]*(?:\.[A-Za-z_]\w*)?)",
                question,
            )
            self.assertEqual(len(pairs), len(episode) - 1)
            with TemporaryDirectory() as directory:
                workspace = Path(directory)
                old_file, _new_file = pairs[0]
                (workspace / old_file).write_text(source, encoding="utf-8")
                for record, expected_reply in zip(
                    episode[:-1], replies, strict=True,
                ):
                    call = parse_tool_call(record["answer"])
                    result = run_workspace_tool("run", call.arguments, workspace)
                    self.assertEqual(result.return_code, 0, result.stderr)
                    self.assertEqual(parse_tool_reply(expected_reply["text"]), result)
                files = list(workspace.glob("*.py"))
                self.assertEqual([path.name for path in files], [pairs[0][1]])
                content = files[0].read_text(encoding="utf-8")
                ast.parse(content)
                for old, new in pairs[1:]:
                    self.assertNotIn(old, content)
                    self.assertIn(new, content)

    def test_random_episodes_cover_all_lengths_and_build_graphs(self) -> None:
        variants = generate_code_composition.random_variants(101, 10)
        self.assertEqual(
            variants, generate_code_composition.random_variants(101, 10),
        )
        self.assertNotEqual(
            variants, generate_code_composition.random_variants(102, 10),
        )
        self.assertEqual(
            [variant["count"] for variant in variants],
            [2, 3, 4, 5, 6, 2, 3, 4, 5, 6],
        )
        records = generate_code_composition.random_records(101, 10)
        self.assertEqual(len(records), 50)
        self.assertEqual(
            records, generate_code_composition.random_records(101, 10),
        )
        self.assertNotEqual(
            records, generate_code_composition.random_records(102, 10),
        )
        for record in records:
            if str(record["answer"]).startswith("<tool>"):
                call = parse_tool_call(record["answer"])
                self.assertEqual(call.name, "run")
                ast.parse(call.arguments["code"])
        groups = _generated_example_groups(
            EpochGenerator("code_composition", 0, "general", 10), 1, 42,
        )
        self.assertEqual(len(groups), 50)
        for group in groups:
            for example in group:
                example.graphs(BYTE_TOKENIZER)

    def test_coding_configs_enable_six_tool_rounds_and_composition_data(self) -> None:
        self.assertGreaterEqual(cli.MAX_TOOL_ROUNDS, 6)
        entry = {
            "name": "code_composition",
            "priority": 0,
            "grammar": "general",
            "variants": 10,
        }
        config = json.loads(
            (ROOT / "configs" / "train-focused-coding.json").read_text(encoding="utf-8")
        )
        self.assertIn(entry, config["epoch_generators"])
        self.assertIn(
            "curriculum_qa/coding_composition.jsonl",
            [source["path"] for source in config["data"]],
        )
        manifest = json.loads(
            (ROOT / "configs" / "focused-learning.example.json").read_text(encoding="utf-8")
        )
        coding = next(topic for topic in manifest["topics"] if topic["name"] == "coding")
        self.assertIn(entry, coding["epoch_generators"])
        self.assertIn(
            "../curriculum_qa/coding_composition.jsonl",
            [source["path"] for source in coding["data"]],
        )
