import ast
import json
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import generate_code_run_requests
from gllm.tool_call import parse_tool_call
from gllm.workspace_tools import run_workspace_tool
from train import BYTE_TOKENIZER, EpochGenerator, _generated_example_groups

ROOT = Path(__file__).resolve().parents[1]
import pytest

pytestmark = pytest.mark.smoke


def _nested_function_names(source: str) -> list[str]:
    tree = ast.parse(source)
    return [
        node.name
        for parent in ast.walk(tree)
        if isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef))
        for node in parent.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]


class CodeRunRequestTests(unittest.TestCase):
    def test_static_examples_extract_all_nested_functions(self) -> None:
        records = generate_code_run_requests.records()
        committed = [
            json.loads(line)
            for line in (ROOT / "curriculum_qa" / "coding_run_requests.jsonl")
            .read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(records, committed)
        self.assertIn(
            "Given foo.py, write all nested functions to their own file.",
            [record["question"] for record in records],
        )
        self.assertIn(
            "Do we have documentation for the dummy feature?",
            [record["question"] for record in records],
        )
        for record in records:
            self.assertEqual(record["output_type"], "code")
            call = parse_tool_call(record["answer"])
            self.assertEqual(call.name, "run")
            self.assertEqual(set(call.arguments), {"code"})
            code = call.arguments["code"]
            self.assertIsInstance(code, str)
            ast.parse(code)
            if record["context"]:
                self.assertEqual(record["context"][0]["type"], "code")
                source = record["context"][0]["text"]
                nested_names = _nested_function_names(source)
                self.assertTrue(nested_names)
                match = re.fullmatch(
                    r"Given (.+), write all nested functions to their own file\.",
                    record["question"],
                )
                self.assertIsNotNone(match)
                assert match is not None
                filename = match[1]
                with TemporaryDirectory() as directory:
                    workspace = Path(directory)
                    (workspace / filename).write_text(source, encoding="utf-8")
                    result = run_workspace_tool("run", call.arguments, workspace)
                    self.assertEqual(result.return_code, 0, result.stderr)
                    written = {
                        path.name for path in workspace.glob("*.py")
                        if path.name != filename
                    }
                    self.assertEqual(written, {f"{name}.py" for name in nested_names})
                    for name in nested_names:
                        extracted = (workspace / f"{name}.py").read_text(encoding="utf-8")
                        tree = ast.parse(extracted)
                        self.assertEqual(
                            [node.name for node in tree.body if isinstance(node, ast.FunctionDef)],
                            [name],
                        )
            else:
                match = re.fullmatch(
                    r"Do we have documentation for the (.+) feature\?",
                    record["question"],
                )
                self.assertIsNotNone(match)
                assert match is not None
                feature = match[1]
                with TemporaryDirectory() as directory:
                    workspace = Path(directory)
                    (workspace / "README.md").write_text(
                        f"# Guide\n\nThis describes the {feature} feature.\n",
                        encoding="utf-8",
                    )
                    result = run_workspace_tool("run", call.arguments, workspace)
                    self.assertEqual(result.return_code, 0, result.stderr)
                    self.assertEqual(result.stdout, "yes")
                    (workspace / "README.md").write_text(
                        "# Guide\n\nOther content.\n", encoding="utf-8",
                    )
                    result = run_workspace_tool("run", call.arguments, workspace)
                    self.assertEqual(result.return_code, 0, result.stderr)
                    self.assertEqual(result.stdout, "no")

    def test_random_examples_vary_names_and_parse_as_training_records(self) -> None:
        variants = generate_code_run_requests.random_variants(101, 8)
        self.assertEqual(variants, generate_code_run_requests.random_variants(101, 8))
        self.assertNotEqual(variants, generate_code_run_requests.random_variants(102, 8))
        nested_variants = [
            variant for variant in variants
            if variant["family"] == "nested_functions"
        ]
        documentation_variants = [
            variant for variant in variants
            if variant["family"] == "documentation_check"
        ]
        self.assertEqual(len(nested_variants), 8)
        self.assertEqual(len(documentation_variants), 8)
        self.assertEqual(
            len({variant["filename"] for variant in nested_variants}), 8,
        )
        self.assertEqual(
            len({variant["feature"] for variant in documentation_variants}), 8,
        )
        counts = {
            sum(len(outer["nested_functions"]) for outer in variant["outers"])
            for variant in nested_variants
        }
        self.assertGreaterEqual(len(counts), 2)
        records = generate_code_run_requests.random_records(101, 8)
        self.assertEqual(len(records), 16)
        self.assertEqual(records, generate_code_run_requests.random_records(101, 8))
        self.assertNotEqual(records, generate_code_run_requests.random_records(102, 8))
        for record in records:
            call = parse_tool_call(record["answer"])
            self.assertEqual(call.name, "run")
            ast.parse(call.arguments["code"])
            if record["context"]:
                source = record["context"][0]["text"]
                self.assertTrue(_nested_function_names(source))
        groups = _generated_example_groups(
            EpochGenerator("code_run_requests", 0, "general", 2), 1, 42,
        )
        self.assertEqual(len(groups), 4)
        for group in groups:
            for example in group:
                example.graphs(BYTE_TOKENIZER)

    def test_coding_configs_include_run_request_examples(self) -> None:
        entry = {
            "name": "code_run_requests",
            "priority": 0,
            "grammar": "general",
            "variants": 8,
        }
        config = json.loads(
            (ROOT / "configs" / "train-focused-coding.json").read_text(encoding="utf-8")
        )
        self.assertIn(entry, config["epoch_generators"])
        self.assertIn(
            "curriculum_qa/coding_run_requests.jsonl",
            [source["path"] for source in config["data"]],
        )
        manifest = json.loads(
            (ROOT / "configs" / "focused-learning.example.json").read_text(encoding="utf-8")
        )
        coding = next(topic for topic in manifest["topics"] if topic["name"] == "coding")
        self.assertIn(entry, coding["epoch_generators"])
        self.assertIn(
            "../curriculum_qa/coding_run_requests.jsonl",
            [source["path"] for source in coding["data"]],
        )
