import json
import unittest
from pathlib import Path

import generate_coding_sorting
from gllm.tool_call import parse_tool_call, parse_tool_reply
from gllm.workspace_tools import run_workspace_tool
from train import BYTE_TOKENIZER, EpochGenerator, _generated_example_groups

ROOT = Path(__file__).resolve().parents[1]
import pytest

pytestmark = pytest.mark.smoke


class CodingSortingGeneratorTests(unittest.TestCase):
    def test_generator_pairs_calculator_sort_calls_with_replies(self) -> None:
        variants = generate_coding_sorting.random_variants(101, 24)
        self.assertEqual(variants, generate_coding_sorting.random_variants(101, 24))
        self.assertNotEqual(variants, generate_coding_sorting.random_variants(102, 24))
        self.assertEqual({variant["language"] for variant in variants}, {"python", "cpp"})
        self.assertEqual({variant["datatype"] for variant in variants}, {"int", "float", "string"})
        self.assertEqual({len(variant["values"]) for variant in variants}, set(range(2, 13)))
        self.assertEqual(
            len({variant["local"] for variant in variants}), len(variants),
        )
        for variant in variants:
            self.assertNotEqual(variant["values"], sorted(variant["values"]))
            self.assertEqual(
                variant["answer"], json.dumps(sorted(variant["values"])),
            )
            self.assertIn(str(variant["local"]), str(variant["question"]))
            self.assertEqual(
                str(variant["expression"]),
                f"sorted({variant['values_literal']})",
            )
            if variant["language"] == "python":
                self.assertIn("```python", str(variant["question"]))
                self.assertIn(str(variant["values_literal"]), str(variant["question"]))
            else:
                self.assertIn("```cpp", str(variant["question"]))
                self.assertIn(str(variant["initializer"]), str(variant["question"]))
                self.assertIn(
                    f"std::vector<{variant['cpp_type']}>",
                    str(variant["question"]),
                )

        records = generate_coding_sorting.random_records(101, 24)
        self.assertEqual(len(records), 48)
        for variant, call_record, reply_record in zip(
            variants, records[::2], records[1::2], strict=True,
        ):
            self.assertEqual(call_record["context"], [])
            self.assertEqual(call_record["output_type"], "code")
            self.assertEqual(call_record["question"], reply_record["question"])
            self.assertEqual(reply_record["output_type"], "prose")
            self.assertEqual(
                call_record["question"], variant["question"],
            )
            call = parse_tool_call(call_record["answer"])
            self.assertEqual(call.name, "calculate")
            self.assertEqual(call.arguments["expression"], variant["expression"])
            result = run_workspace_tool(call.name, call.arguments, ROOT)
            self.assertEqual(result.return_code, 0)
            self.assertEqual(result.stdout.strip(), reply_record["answer"])
            self.assertEqual(
                reply_record["context"],
                [{"type": "tool_reply", "text": result.envelope()}],
            )
            self.assertEqual(
                parse_tool_reply(reply_record["context"][0]["text"]), result,
            )

        groups = _generated_example_groups(
            EpochGenerator("coding_sorting", 0, "general", 4), 1, 42,
        )
        self.assertEqual(len(groups), 8)
        for group in groups:
            for example in group:
                example.graphs(BYTE_TOKENIZER)

    def test_epochs_change_local_names_and_constants(self) -> None:
        first = generate_coding_sorting.random_variants(101, 24)
        second = generate_coding_sorting.random_variants(102, 24)
        self.assertNotEqual(
            {variant["local"] for variant in first},
            {variant["local"] for variant in second},
        )
        self.assertNotEqual(
            [variant["values"] for variant in first],
            [variant["values"] for variant in second],
        )

    def test_coding_configs_add_sorting_examples_each_epoch(self) -> None:
        entry = {
            "name": "coding_sorting",
            "priority": 0,
            "grammar": "general",
            "variants": 24,
        }
        config = json.loads(
            (ROOT / "configs" / "train-focused-coding.json").read_text(encoding="utf-8")
        )
        self.assertIn(entry, config["epoch_generators"])
        manifest = json.loads(
            (ROOT / "configs" / "focused-learning.example.json").read_text(encoding="utf-8")
        )
        coding = next(topic for topic in manifest["topics"] if topic["name"] == "coding")
        self.assertIn(entry, coding["epoch_generators"])
