import csv
import io
import json
import math
import re
import subprocess
import sys
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

import generate_code_answers
import generate_code_classes
import generate_code_json_conversion
import generate_cpp_exceptions
import generate_code_generation
import generate_code_refactorings
import generate_code_translation_examples
import generate_code_translations
import generate_coding_algorithms
import generate_coding_basics
import generate_coding_dynamic_programming
import generate_coding_functions
import generate_coding_python_arithmetic
import generate_design_patterns
import generate_file_io
import generate_networking
import generate_prose_grounding
import generate_prose_explanations
import generate_python_exceptions
import generate_stack_trace_fixes
import generate_tool_routing
import generate_unit_tests
from generator_names import LANGUAGE_KEYWORDS
from gllm.bpe import ByteBPE
from gllm.english_syntax import prose_patch_sources
from gllm.logic_graph import LOGIC_RELATIONS
from gllm.physics_graph import PHYSICS_RELATIONS
from gllm.stack_trace import parse_stack_trace
from gllm.tool_call import parse_tool_call
from gllm.workspace_tools import run_workspace_tool
from train import (
    ANSWER_END,
    ANSWER_HISTORY_RELATION,
    ANSWER_HISTORY_WIDTH,
    ANSWER_MEMORY_RELATION,
    ANSWER_MEMORY_SLOTS,
    ANSWER_TOKEN_PREFIX,
    BYTE_TOKENIZER,
    CONTEXT_INPUT_RELATION,
    INPUT_RELATIONS,
    METRIC_COLUMNS,
    NonfiniteStreakBreaker,
    OUTPUT_TYPE_INPUT_RELATION,
    QUESTION_INPUT_RELATION,
    QUESTION_SYNTAX_RELATION,
    ROTARY_RELATIONS,
    SAME_SYMBOL_RELATION,
    SYMBOL_COPY_RELATION,
    TEXT_COMPLETION_WINDOW,
    TOOL_CONTENT_WEIGHT,
    TOOL_TEMPLATE_WEIGHT,
    UNKNOWN_LABEL,
    UNKNOWN_RELATION,
    CompletionExample,
    EpochGenerator,
    ParseValueError,
    RelationalGraphPredictor,
    _answer_target_metadata,
    _apply_copy_pointer,
    _arguments,
    _candidate_loss,
    _checkpoint_improved,
    _can_early_stop,
    _next_stale_epochs,
    _training_improved,
    _copy_pointer_loss,
    _generated_example_groups,
    _generated_answer_tokens,
    _interval_loss,
    _memory_keep_loss,
    _model_metric_values,
    _move_batch,
    _parse_qa_record,
    _qa_example_groups,
    _qa_jsonl_record,
    _qa_training_groups,
    _relocate_uncovered_random_validation_groups,
    _split_graphs,
    _tensorize_graphs,
    _text_answer_graph,
    _validate_validation_answer_vocabulary,
    initialize_base_weights,
    requested_output_type,
)

ROOT = Path(__file__).resolve().parents[1]
import pytest

pytestmark = pytest.mark.comprehensive


class TrainingScriptTests(unittest.TestCase):
    def test_candidate_head_warm_start_preserves_existing_weights_and_logits(self) -> None:
        settings = {"vocab_size": 16, "hidden_dim": 8, "num_relations": 4,
                    "num_layers": 2, "max_copy_contexts": 16, "max_copy_candidates": 8}
        base = RelationalGraphPredictor(**settings)
        model = RelationalGraphPredictor(**settings, qa_enabled=True)
        checkpoint = {"config": {"candidate_loss_weight": 0.0}, "model_state_dict": base.state_dict()}
        initialize_base_weights(model, checkpoint)
        for name, value in base.state_dict().items():
            torch.testing.assert_close(model.state_dict()[name], value)

        features = torch.randn(4, 8)
        predictions = torch.tensor([2, 3])
        choices = torch.tensor([[0, 1]])
        logits, scores = model.decode_answers(features, predictions, choices, torch.tensor([0]), torch.tensor([0]))
        torch.testing.assert_close(logits, base.output_projection(features[predictions]))
        self.assertIsNotNone(scores)
        _candidate_loss(scores, torch.tensor([1]), "cross_entropy").backward()
        self.assertGreater(model.answer_projection.weight.grad.abs().sum().item(), 0)

    def test_warm_start_paths_can_be_overridden_without_overwriting_base(self) -> None:
        with patch("sys.argv", [
            "train.py", "--config", str(ROOT / "configs/train-all-in-one.json"),
            "--base-checkpoint", "checkpoints/all-in-one.pt", "--output", "checkpoints/all-in-one-candidate.pt",
        ]):
            args = _arguments()
        self.assertEqual(args.candidate_loss_weight, 1.0)
        self.assertEqual(args.base_checkpoint, ROOT / "checkpoints/all-in-one.pt")
        self.assertEqual(args.output, ROOT / "checkpoints/all-in-one-candidate.pt")
        self.assertEqual(args.omitted_log, ROOT / "checkpoints/all-in-one-candidate-omitted.log")

    def test_validation_answer_tokens_must_be_training_targets(self) -> None:
        tokenizer = ByteBPE.fit(["Amber.", "Blue."])
        training = [[SimpleNamespace(answer="Amber.", source="train:1")]]
        _validate_validation_answer_vocabulary(
            training,
            [[SimpleNamespace(answer="Amber.", source="validation:1")]],
            tokenizer,
        )
        with self.assertRaises(ParseValueError) as raised:
            _validate_validation_answer_vocabulary(
                training,
                [[SimpleNamespace(answer="Xylophone.", source="validation:2")]],
                tokenizer,
            )
        lines = str(raised.exception).splitlines()
        self.assertEqual(
            lines[0],
            "validation answer tokens must also occur in training answers; missing:",
        )
        self.assertTrue(all(line.startswith("- ") for line in lines[1:]))
        self.assertTrue(any("validation:2" in line for line in lines[1:]))

    def test_base_trained_tokens_cover_validation_targets(self) -> None:
        tokenizer = ByteBPE.fit(["Amber.", "Blue."])
        training = [[SimpleNamespace(answer="Amber.", source="train:1")]]
        validation = [[SimpleNamespace(answer="Xylophone.", source="validation:2")]]
        _validate_validation_answer_vocabulary(
            training, validation, tokenizer, tokenizer.encode("Xylophone."),
        )

    def test_epoch_generated_targets_cover_validation_vocabulary(self) -> None:
        tokenizer = ByteBPE.fit(["plain training answer"])
        generator = EpochGenerator("coding_algorithms", 0, "general", 1)
        generated_tokens = _generated_answer_tokens((generator,), 1, 42, tokenizer)
        training = [[SimpleNamespace(answer="plain training answer", source="train:1")]]
        validation = [[SimpleNamespace(answer="left && right || other", source="validation:1")]]
        _validate_validation_answer_vocabulary(
            training, validation, tokenizer, generated_tokens,
        )

    def test_uncovered_random_validation_groups_move_to_training(self) -> None:
        tokenizer = ByteBPE.fit(["Amber.", "Blue."])
        kept_group = [SimpleNamespace(answer="Amber.", source="validation:1")]
        moved_group = [SimpleNamespace(answer="Xylophone.", source="validation:2")]
        training = [[SimpleNamespace(answer="Amber.", source="train:1")]]
        kept = _relocate_uncovered_random_validation_groups(
            training, [kept_group, moved_group], tokenizer, (),
        )
        self.assertEqual(kept, [kept_group])
        self.assertEqual(training[-1], moved_group)
        _validate_validation_answer_vocabulary(training, kept, tokenizer)

    def test_qa_record_requires_requested_output_type(self) -> None:
        with self.assertRaisesRegex(ValueError, "require exactly.*output_type"):
            _parse_qa_record(
                '{"context":[],"question":"Does X follow?","answer":"Yes.","epoch":-1}'
            )

    def test_code_answer_phrases_force_one_code_output_token(self) -> None:
        for phrase in ("answer in code", "Answer in Java.", "Please answer in C++!"):
            with self.subTest(phrase=phrase):
                self.assertEqual(requested_output_type(phrase, "prose"), "code")
                record = _qa_jsonl_record([], phrase, "", output_type="prose")
                graph = _text_answer_graph("<test>", record, complete_answer=False)
                self.assertIn("<OUTPUT_CODE>", graph.labels)
                self.assertNotIn("<OUTPUT_PROSE>", graph.labels)

        self.assertEqual(requested_output_type("Explain Java in prose.", "prose"), "prose")

    def test_code_output_request_validates_answer_with_code_grammar(self) -> None:
        groups = _qa_example_groups([ROOT / "curriculum_qa" / "tool_python.jsonl"])
        self.assertEqual(sum(map(len, groups)), 7)
        self.assertTrue(all(example.output_type == "code" for group in groups for example in group))

    def test_logic_answer_phrases_force_one_logic_output_token(self) -> None:
        for phrase in ("answer logically", "Answer in logic.", "Please answer formally!"):
            with self.subTest(phrase=phrase):
                self.assertEqual(requested_output_type(phrase, "prose"), "logic")
                record = _qa_jsonl_record([], phrase, "", output_type="prose")
                graph = _text_answer_graph("<test>", record, complete_answer=False)
                self.assertIn("<OUTPUT_LOGIC>", graph.labels)
                self.assertNotIn("<OUTPUT_PROSE>", graph.labels)

        self.assertEqual(
            requested_output_type("Explain the logic in prose.", "prose"), "prose",
        )

    def test_basic_prose_config_has_complete_validation_target_coverage(self) -> None:
        config = json.loads(
            (ROOT / "configs" / "train-basic-prose-coding.json").read_text(encoding="utf-8")
        )
        self.assertFalse(any(source["split"] == "random" for source in config["data"]))
        groups = {
            split: _qa_example_groups(sorted(
                ROOT / source["path"]
                for source in config["data"]
                if source["split"] == split
            ))
            for split in ("train", "validation")
        }
        tokenizer = ByteBPE.fit(
            example.answer for group in groups["train"] for example in group
        )
        self.assertEqual(len(tokenizer.merges), 512)
        _validate_validation_answer_vocabulary(
            groups["train"], groups["validation"], tokenizer,
        )

    def test_all_in_one_preserves_prose_training_and_validation_splits(self) -> None:
        config = json.loads((ROOT / "configs/train-all-in-one.json").read_text(encoding="utf-8"))
        sources = {source["path"]: source for source in config["data"]}
        for name in ("context_recall", "squad_reading", "prose_reading_1", "prose_reading_2",
                     "prose_grounding_train", "prose_bridges_train", "prose_explanations_train"):
            self.assertEqual(sources[f"curriculum_qa/{name}.jsonl"]["split"], "train")
        for name in ("prose_grounding_validation", "prose_bridges_validation", "prose_explanations_validation"):
            self.assertEqual(sources[f"curriculum_qa/{name}.jsonl"]["split"], "validation")
        self.assertNotIn("curriculum_qa/world_history.jsonl", sources)

    def test_prose_explanations_are_long_grounded_and_held_out(self) -> None:
        train, validation = generate_prose_explanations.records()
        self.assertEqual((len(train), len(validation)), (1464, 252))
        for split, rows in (("train", train), ("validation", validation)):
            path = ROOT / "curriculum_qa" / f"prose_explanations_{split}.jsonl"
            self.assertEqual(rows, [json.loads(line) for line in path.read_text().splitlines()])
            self.assertTrue(all(len(row["answer"].split()) >= 8 for row in rows))
            self.assertTrue(all(row["output_type"] == "prose" for row in rows))
        train_contexts = {json.dumps(row["context"], sort_keys=True) for row in train}
        validation_contexts = {json.dumps(row["context"], sort_keys=True) for row in validation}
        self.assertTrue(train_contexts.isdisjoint(validation_contexts))
        score_rows = [json.loads(line) for line in (ROOT / "curriculum_qa/world_history.jsonl").read_text().splitlines()]
        self.assertTrue({row["question"] for row in score_rows}.isdisjoint(row["question"] for row in train))
        answers_by_question = {}
        for row in train:
            answers_by_question.setdefault(row["question"], set()).add(row["answer"])
        self.assertTrue(any(len(answers) > 1 for answers in answers_by_question.values()))
        example = train[0]
        graph = _text_answer_graph("explanatory-prose", _qa_jsonl_record(
            example["context"], example["question"], example["answer"], output_type="prose",
        ))
        self.assertIn("prose_bridge", {edge[0] for edge in graph.edges})

    def test_focused_coding_config_has_complete_validation_target_coverage(self) -> None:
        config = json.loads(
            (ROOT / "configs" / "train-focused-coding.json").read_text(encoding="utf-8")
        )
        sources = {
            split: sorted(
                ROOT / source["path"]
                for source in config["data"]
                if source["split"] == split
            )
            for split in ("random", "train", "validation")
        }
        random_groups = _qa_example_groups(sources["random"])
        train_groups, random_validation_groups = _split_graphs(
            random_groups, 0.2, 42,
        )
        train_groups.extend(_qa_example_groups(sources["train"]))
        excluded = {
            (ROOT / path).resolve() for path in config["bpe_exclude"]
        }
        tokenizer = ByteBPE.fit(
            example.answer
            for group in train_groups
            for example in group
            if Path(example.source.rsplit(":", 1)[0]).resolve() not in excluded
        )
        random_validation_groups = _relocate_uncovered_random_validation_groups(
            train_groups, random_validation_groups, tokenizer, (),
        )
        validation_groups = [
            *random_validation_groups,
            *_qa_example_groups(sources["validation"]),
        ]
        _validate_validation_answer_vocabulary(
            train_groups, validation_groups, tokenizer,
        )

    def test_initial_learning_rates_come_from_config_unless_cli_overrides_them(self) -> None:
        cases = (
            (["train.py", "--check-data"], 0.001, 0.02),
            ([
                "train.py", "--config", str(ROOT / "configs/train-focused-logic.json"),
                "--check-data",
            ], 0.0001, 0.02),
            ([
                "train.py", "--config", str(ROOT / "configs/train-focused-logic.json"),
                "--adamw-learning-rate", "0.0002", "--muon-learning-rate", "0.01",
                "--check-data",
            ], 0.0002, 0.01),
        )
        for arguments, expected_adamw, expected_muon in cases:
            with self.subTest(arguments=arguments), patch("sys.argv", arguments):
                parsed = _arguments()
                self.assertEqual(parsed.adamw_learning_rate, expected_adamw)
                self.assertEqual(parsed.muon_learning_rate, expected_muon)

    def test_optimizer_comes_from_config_unless_cli_overrides_it(self) -> None:
        with TemporaryDirectory() as directory:
            directory_path = Path(directory)
            cases = (
                ({"optimizer": "muon"}, None, "muon"),
                ({"optimizer": "adamw"}, None, "adamw"),
                ({}, None, "adamw"),
                ({"optimizer": "sgd"}, "optimizer must be adamw or muon", None),
            )
            for index, (values, error, expected) in enumerate(cases):
                config = directory_path / f"optimizer-{index}.json"
                config.write_text(json.dumps(values), encoding="utf-8")
                arguments = [
                    "train.py", "--config", str(config), "--check-data",
                ]
                with self.subTest(values=values), patch("sys.argv", arguments):
                    if error is None:
                        self.assertEqual(_arguments().optimizer, expected)
                    else:
                        stderr = io.StringIO()
                        with self.assertRaises(SystemExit), patch("sys.stderr", stderr):
                            _arguments()
                        self.assertIn(error, stderr.getvalue())
            config = directory_path / "optimizer-cli.json"
            config.write_text(json.dumps({"optimizer": "adamw"}), encoding="utf-8")
            with patch("sys.argv", [
                "train.py", "--config", str(config),
                "--optimizer", "muon", "--check-data",
            ]):
                self.assertEqual(_arguments().optimizer, "muon")

    def test_layer_loop_comes_from_config_and_is_validated(self) -> None:
        with TemporaryDirectory() as directory:
            directory_path = Path(directory)
            cases = (
                ({}, None, None),
                ({"layer_loop": None}, None, None),
                ({"layer_loop": {"start": 4, "end": 8, "passes": 3}}, None, (4, 8, 3)),
                ({"layer_loop": {"start": 1, "end": 12, "passes": 2}}, None, (1, 12, 2)),
                ({"layer_loop": {"start": 8, "end": 4, "passes": 3}}, "layer_loop must satisfy", None),
                ({"layer_loop": {"start": 1, "end": 13, "passes": 2}}, "layer_loop must satisfy", None),
                ({"layer_loop": {"start": 0, "end": 4, "passes": 2}}, "layer_loop must satisfy", None),
                ({"layer_loop": {"start": 4, "end": 8, "passes": 0}}, "passes must be a positive integer", None),
                ({"layer_loop": {"start": 4, "end": 8}}, "layer_loop must be null or an object", None),
                ({"layer_loop": "yes"}, "layer_loop must be null or an object", None),
                ({"layer_loop": {"start": 4, "end": 8, "passes": 2, "extra": 1}}, "layer_loop must be null or an object", None),
            )
            for index, (values, error, expected) in enumerate(cases):
                config = directory_path / f"layer-loop-{index}.json"
                config.write_text(json.dumps(values), encoding="utf-8")
                arguments = ["train.py", "--config", str(config), "--check-data"]
                with self.subTest(values=values), patch("sys.argv", arguments):
                    if error is None:
                        self.assertEqual(_arguments().layer_loop, expected)
                    else:
                        stderr = io.StringIO()
                        with self.assertRaises(SystemExit), patch("sys.stderr", stderr):
                            _arguments()
                        self.assertIn(error, stderr.getvalue())

    def test_layer_gates_comes_from_config_and_is_validated(self) -> None:
        with TemporaryDirectory() as directory:
            directory_path = Path(directory)
            cases = (
                ({}, False),
                ({"layer_gates": False}, False),
                ({"layer_gates": True}, True),
                ({"layer_gates": 1}, "layer_gates must be a boolean"),
                ({"layer_gates": "yes"}, "layer_gates must be a boolean"),
                ({"layer_gates": None}, "layer_gates must be a boolean"),
            )
            for index, (values, expected) in enumerate(cases):
                config = directory_path / f"layer-gates-{index}.json"
                config.write_text(json.dumps(values), encoding="utf-8")
                arguments = ["train.py", "--config", str(config), "--check-data"]
                with self.subTest(values=values), patch("sys.argv", arguments):
                    if isinstance(expected, bool):
                        self.assertEqual(_arguments().layer_gates, expected)
                    else:
                        stderr = io.StringIO()
                        with self.assertRaises(SystemExit), patch("sys.stderr", stderr):
                            _arguments()
                        self.assertIn(expected, stderr.getvalue())

    def test_grpo_candidate_loss_uses_group_relative_advantage(self) -> None:
        scores = torch.tensor([[0.0, 0.0]], requires_grad=True)
        labels = torch.tensor([0])
        loss = _candidate_loss(scores, labels, "grpo")
        loss.backward()
        self.assertAlmostEqual(loss.item(), 0.0)
        gradients = scores.grad.squeeze()
        self.assertLess(gradients[0].item(), 0.0)
        self.assertGreater(gradients[1].item(), 0.0)
        self.assertAlmostEqual(gradients[0].item(), -gradients[1].item())

        ignored = torch.zeros(1, 2, requires_grad=True)
        ignored_loss = _candidate_loss(ignored, torch.tensor([-1]), "grpo")
        ignored_loss.backward()
        self.assertEqual(ignored_loss.item(), 0.0)
        torch.testing.assert_close(ignored.grad, torch.zeros_like(ignored))

    def test_candidate_objective_is_validated_from_config(self) -> None:
        with TemporaryDirectory() as directory:
            directory_path = Path(directory)
            cases = (
                ({"candidate_objective": "grpo", "candidate_loss_weight": 1.0}, None),
                ({"candidate_objective": "grpo", "candidate_loss_weight": 0.0}, "positive candidate_loss_weight"),
                ({"candidate_objective": "unknown", "candidate_loss_weight": 1.0}, "candidate_objective must be one of"),
            )
            for index, (values, error) in enumerate(cases):
                config = directory_path / f"config-{index}.json"
                config.write_text(json.dumps(values), encoding="utf-8")
                arguments = [
                    "train.py", "--config", str(config), "--check-data",
                ]
                with self.subTest(values=values), patch("sys.argv", arguments):
                    if error is None:
                        self.assertEqual(_arguments().candidate_objective, "grpo")
                    else:
                        stderr = io.StringIO()
                        with self.assertRaises(SystemExit), patch("sys.stderr", stderr):
                            _arguments()
                        self.assertIn(error, stderr.getvalue())

    def test_dropout_comes_from_config_unless_cli_overrides_it(self) -> None:
        with TemporaryDirectory() as directory:
            config = Path(directory) / "dropout.json"
            config.write_text(json.dumps({"dropout": 0.25}), encoding="utf-8")
            cases = (
                (["train.py", "--check-data"], 0.1),
                ([
                    "train.py", "--config", str(ROOT / "configs/train-focused-logic.json"),
                    "--check-data",
                ], 0.1),
                (["train.py", "--config", str(config), "--check-data"], 0.25),
                (["train.py", "--config", str(config), "--dropout", "0.35", "--check-data"], 0.35),
            )
            for arguments, expected in cases:
                with self.subTest(arguments=arguments), patch("sys.argv", arguments):
                    self.assertEqual(_arguments().dropout, expected)

            config.write_text(json.dumps({"dropout": 1.0}), encoding="utf-8")
            stderr = io.StringIO()
            with (
                patch("sys.argv", ["train.py", "--config", str(config), "--check-data"]),
                patch("sys.stderr", stderr),
                self.assertRaises(SystemExit),
            ):
                _arguments()
            self.assertIn("dropout must be a finite number in [0, 1)", stderr.getvalue())

            stderr = io.StringIO()
            with (
                patch("sys.argv", ["train.py", "--dropout", "-0.1", "--check-data"]),
                patch("sys.stderr", stderr),
                self.assertRaises(SystemExit),
            ):
                _arguments()
            self.assertIn("--dropout must be a finite number in [0, 1)", stderr.getvalue())

    def test_metrics_record_model_statistics(self) -> None:
        model = RelationalGraphPredictor(
            vocab_size=8, hidden_dim=4, num_relations=1, num_layers=2,
            dropout=0.0, ffn_multiplier=3,
        )
        args = SimpleNamespace(
            layers=2, precision="float16", hidden_dim=4, ffn_multiplier=3,
        )
        values = _model_metric_values(model, args)
        self.assertEqual(values[:3], (2, "float16", 4))
        self.assertEqual(values[3], sum(parameter.numel() for parameter in model.parameters()))
        self.assertEqual(values[4], 3)
        self.assertEqual(
            METRIC_COLUMNS[-5:],
            ("layers", "dtype", "hidden_dim", "parameters", "ffn_multiplier"),
        )

    def test_answer_history_width_comes_from_config_unless_cli_overrides_it(self) -> None:
        focused = json.loads(
            (ROOT / "configs/train-focused-coding.json").read_text(encoding="utf-8")
        )
        with TemporaryDirectory() as directory:
            config = Path(directory) / "history.json"
            config.write_text(json.dumps({"answer_history_width": 4}), encoding="utf-8")
            cases = (
                (["train.py", "--check-data"], ANSWER_HISTORY_WIDTH),
                ([
                    "train.py", "--config", str(ROOT / "configs/train-focused-coding.json"),
                    "--check-data",
                ], focused["answer_history_width"]),
                (["train.py", "--config", str(config), "--check-data"], 4),
                ([
                    "train.py", "--config", str(config),
                    "--answer-history-width", "6", "--check-data",
                ], 6),
            )
            for arguments, expected in cases:
                with self.subTest(arguments=arguments), patch("sys.argv", arguments):
                    self.assertEqual(_arguments().answer_history_width, expected)

            config.write_text(json.dumps({"answer_history_width": 0}), encoding="utf-8")
            stderr = io.StringIO()
            with (
                patch("sys.argv", ["train.py", "--config", str(config), "--check-data"]),
                patch("sys.stderr", stderr),
                self.assertRaises(SystemExit),
            ):
                _arguments()
            self.assertIn("answer_history_width must be a positive integer", stderr.getvalue())

    def test_max_generated_tokens_comes_from_config_unless_cli_overrides_it(self) -> None:
        with TemporaryDirectory() as directory:
            config = Path(directory) / "generation.json"
            config.write_text(json.dumps({"max_generated_tokens": 4096}), encoding="utf-8")
            cases = (
                (["train.py", "--check-data"], 8192),
                ([
                    "train.py", "--config", str(ROOT / "configs/train-focused-coding.json"),
                    "--check-data",
                ], 8192),
                (["train.py", "--config", str(config), "--check-data"], 4096),
                ([
                    "train.py", "--config", str(config),
                    "--max-generated-tokens", "16384", "--check-data",
                ], 16384),
            )
            for arguments, expected in cases:
                with self.subTest(arguments=arguments), patch("sys.argv", arguments):
                    self.assertEqual(_arguments().max_generated_tokens, expected)

            config.write_text(json.dumps({"max_generated_tokens": 0}), encoding="utf-8")
            stderr = io.StringIO()
            with (
                patch("sys.argv", ["train.py", "--config", str(config), "--check-data"]),
                patch("sys.stderr", stderr),
                self.assertRaises(SystemExit),
            ):
                _arguments()
            self.assertIn("max_generated_tokens must be a positive integer", stderr.getvalue())

    def test_answer_memory_slots_comes_from_config_unless_cli_overrides_it(self) -> None:
        with TemporaryDirectory() as directory:
            config = Path(directory) / "memory.json"
            config.write_text(json.dumps({"answer_memory_slots": 8}), encoding="utf-8")
            cases = (
                (["train.py", "--check-data"], ANSWER_MEMORY_SLOTS),
                (["train.py", "--config", str(config), "--check-data"], 8),
                ([
                    "train.py", "--config", str(config),
                    "--answer-memory-slots", "16", "--check-data",
                ], 16),
                ([
                    "train.py", "--config", str(config),
                    "--answer-memory-slots", "0", "--check-data",
                ], 0),
            )
            for arguments, expected in cases:
                with self.subTest(arguments=arguments), patch("sys.argv", arguments):
                    self.assertEqual(_arguments().answer_memory_slots, expected)

            config.write_text(json.dumps({"answer_memory_slots": -1}), encoding="utf-8")
            stderr = io.StringIO()
            with (
                patch("sys.argv", ["train.py", "--config", str(config), "--check-data"]),
                patch("sys.stderr", stderr),
                self.assertRaises(SystemExit),
            ):
                _arguments()
            self.assertIn("answer_memory_slots must be a nonnegative integer", stderr.getvalue())

    def test_pause_tokens_comes_from_config_unless_cli_overrides_it(self) -> None:
        with TemporaryDirectory() as directory:
            config = Path(directory) / "pause.json"
            config.write_text(json.dumps({"pause_tokens": 2}), encoding="utf-8")
            cases = (
                (["train.py", "--check-data"], 4),
                (["train.py", "--config", str(config), "--check-data"], 2),
                ([
                    "train.py", "--config", str(config),
                    "--pause-tokens", "6", "--check-data",
                ], 6),
                ([
                    "train.py", "--config", str(config),
                    "--pause-tokens", "0", "--check-data",
                ], 0),
            )
            for arguments, expected in cases:
                with self.subTest(arguments=arguments), patch("sys.argv", arguments):
                    self.assertEqual(_arguments().pause_tokens, expected)

            config.write_text(json.dumps({"pause_tokens": -1}), encoding="utf-8")
            stderr = io.StringIO()
            with (
                patch("sys.argv", ["train.py", "--config", str(config), "--check-data"]),
                patch("sys.stderr", stderr),
                self.assertRaises(SystemExit),
            ):
                _arguments()
            self.assertIn("pause_tokens must be a nonnegative integer", stderr.getvalue())

    def test_ffn_multiplier_comes_from_config_unless_cli_overrides_it(self) -> None:
        with TemporaryDirectory() as directory:
            config = Path(directory) / "ffn.json"
            config.write_text(json.dumps({"ffn_multiplier": 3}), encoding="utf-8")
            cases = (
                (["train.py", "--check-data"], 2),
                ([
                    "train.py", "--config", str(ROOT / "configs/train-focused-coding.json"),
                    "--check-data",
                ], 2),
                (["train.py", "--config", str(config), "--check-data"], 3),
                ([
                    "train.py", "--config", str(config),
                    "--ffn-multiplier", "2", "--check-data",
                ], 2),
            )
            for arguments, expected in cases:
                with self.subTest(arguments=arguments), patch("sys.argv", arguments):
                    self.assertEqual(_arguments().ffn_multiplier, expected)

            config.write_text(json.dumps({"ffn_multiplier": 0}), encoding="utf-8")
            stderr = io.StringIO()
            with (
                patch("sys.argv", ["train.py", "--config", str(config), "--check-data"]),
                patch("sys.stderr", stderr),
                self.assertRaises(SystemExit),
            ):
                _arguments()
            self.assertIn("ffn_multiplier must be a positive integer", stderr.getvalue())

    def test_tool_call_loss_weights_prioritize_argument_content(self) -> None:
        answer = '<tool>{"name":"calculate","arguments":{"expression":"34 + 56"}}</tool>'
        weights, categories = _answer_target_metadata(answer, BYTE_TOKENIZER)
        tokens = BYTE_TOKENIZER.encode(answer)
        grouped = {
            category: b"".join(
                BYTE_TOKENIZER.pieces[token]
                for token, token_category in zip(tokens, categories[:-1], strict=True)
                if token_category == category
            ).decode()
            for category in set(categories[:-1])
        }

        self.assertIn("calculate", grouped["tool_content"])
        self.assertIn("34 + 56", grouped["tool_content"])
        template_pieces = {
            BYTE_TOKENIZER.pieces[token]
            for token, category in zip(tokens, categories[:-1], strict=True)
            if category == "tool_template"
        }
        self.assertTrue(
            {b"<tool>", b"</tool>", b'"name"', b'"arguments"', b'"expression"'}
            <= template_pieces
        )
        self.assertEqual(categories[-1], "answer_end")
        expected = {
            "tool_template": TOOL_TEMPLATE_WEIGHT,
            "tool_content": TOOL_CONTENT_WEIGHT,
            "answer_end": TOOL_CONTENT_WEIGHT,
        }
        self.assertTrue(all(weight == expected[category]
                            for weight, category in zip(weights, categories, strict=True)))

    def test_plain_answer_tokens_keep_full_loss_weight(self) -> None:
        weights, categories = _answer_target_metadata("The answer is 42.", BYTE_TOKENIZER)
        self.assertEqual(set(weights), {TOOL_CONTENT_WEIGHT})
        self.assertEqual(set(categories), {"answer"})

    def test_every_answer_prediction_directly_receives_the_question(self) -> None:
        graph = _text_answer_graph(
            "<test>",
            _qa_jsonl_record([], "What is 34 + 56?", "90"),
        )
        question = graph.labels.index("<QUESTION>")
        answer = graph.labels.index("<ANSWER>")
        question_nodes = set(range(question, answer))
        destinations = {
            target
            for relation, source, target, _ in graph.edges
            if relation == "question_input" and source in question_nodes
        }

        self.assertEqual(destinations, {answer, *graph.target_nodes})

    def test_one_requested_output_token_reaches_every_answer_prediction(self) -> None:
        graph = _text_answer_graph(
            "<test>",
            _qa_jsonl_record([], "Does X follow?", "Yes.", output_type="logic"),
        )
        output = graph.labels.index("<OUTPUT_LOGIC>")
        self.assertNotIn("<OUTPUT_CODE>", graph.labels)
        self.assertNotIn("<OUTPUT_PROSE>", graph.labels)
        destinations = {
            target
            for relation, source, target, _ in graph.edges
            if relation == OUTPUT_TYPE_INPUT_RELATION and source == output
        }
        self.assertEqual(
            destinations,
            {graph.labels.index("<ANSWER>"), *graph.target_nodes},
        )

    def test_question_syntax_still_reaches_every_prediction(self) -> None:
        graph = _text_answer_graph(
            "<test>",
            _qa_jsonl_record([], "What is 34 + 56?", "90"),
        )
        question = graph.labels.index("<QUESTION>")
        answer = graph.labels.index("<ANSWER>")
        parse_nodes = {
            index for index in range(question + 1, answer)
            if not graph.labels[index].startswith(ANSWER_TOKEN_PREFIX)
        }
        self.assertTrue(parse_nodes)
        destinations = {
            target
            for relation, source, target, _ in graph.edges
            if relation == QUESTION_SYNTAX_RELATION and source in parse_nodes
        }
        self.assertEqual(destinations, {answer, *graph.target_nodes})

    def test_code_context_uses_cpp_bnf_grammar_relations(self) -> None:
        graph = _text_answer_graph(
            "<test>",
            _qa_jsonl_record(
                [{"type": "code", "text": "int get_width(bool enabled) { return 5; }"}],
                "Which function returns int?",
                "get_width",
            ),
        )
        self.assertIn("grammar_relation:takes_parameters", graph.labels)
        self.assertIn("grammar_relation:parameter_type", graph.labels)
        pointer_graph = _text_answer_graph(
            "<test>",
            _qa_jsonl_record(
                [{"type": "code", "text": "bool foo(bool (*bar)(int)) { return true; }"}],
                "What does the function return?",
                "true",
            ),
        )
        self.assertTrue(pointer_graph.target_nodes)

    def test_python_subscript_uses_indexes_relation(self) -> None:
        graph = _text_answer_graph(
            "<test>",
            _qa_jsonl_record(
                [{"type": "code", "text": "x = [10, 20, 30]\ny = x[1]"}],
                "What is the value of y?",
                "20",
            ),
        )
        relation_nodes = [
            index for index, label in enumerate(graph.labels)
            if label == "grammar_relation:indexes"
        ]
        self.assertTrue(relation_nodes)
        for relation_node in relation_nodes:
            source = next(
                source for relation, source, target, _ in graph.edges
                if relation == "grammar_source" and target == relation_node
            )
            target = next(
                source for relation, source, target, _ in graph.edges
                if relation == "grammar_target" and target == relation_node
            )
            self.assertEqual(graph.labels[source], "syntax:python_integer")
            self.assertEqual(graph.labels[target], "syntax:python_identifier")
            shortcuts = {
                (relation, start, end) for relation, start, end, _ in graph.edges
                if relation in {"syntax_relation_forward", "syntax_relation_backward"}
            }
            self.assertIn(("syntax_relation_forward", source, target), shortcuts)
            self.assertIn(("syntax_relation_backward", target, source), shortcuts)

    def test_python_code_normalizes_leading_indentation(self) -> None:
        code = "def value():\n    return 1\n"
        graph = _text_answer_graph(
            "<test>",
            _qa_jsonl_record(
                [{"type": "code", "text": code}],
                "What does the function return?",
                "1",
            ),
        )
        context_end = graph.labels.index("<QUESTION>")
        tokens = [
            int(label.removeprefix(ANSWER_TOKEN_PREFIX))
            for label in graph.labels[:context_end]
            if label.startswith(ANSWER_TOKEN_PREFIX)
        ]
        self.assertEqual(BYTE_TOKENIZER.decode(tokens), "def value():\n\treturn 1\n")

    def test_code_graph_adds_attention_like_relations(self) -> None:
        graph = _text_answer_graph(
            "<test>",
            _qa_jsonl_record(
                [{"type": "code", "text": "int get_width(bool enabled) { return 5; }"}],
                "Which function returns int?",
                "get_width",
                output_type="code",
            ),
        )
        relations = {name for name, _, _, _ in graph.edges}
        self.assertTrue({
            "question_syntax_token",
            "context_syntax_token",
            "answer_syntax_token",
            "same_symbol",
            "symbol_copy",
            "syntax_relation_forward",
            "syntax_relation_backward",
            "question_sequence_forward",
            "question_sequence_backward",
            "context_sequence_forward",
            "context_sequence_backward",
        } <= relations)
        copy_edges = [
            (source, target)
            for name, source, target, _weight in graph.edges
            if name == "symbol_copy"
        ]
        self.assertTrue(copy_edges)
        self.assertTrue(all(source < target for source, target in copy_edges))
        self.assertTrue(graph.copy_start_candidates)
        self.assertEqual(len(graph.copy_start_targets), len(graph.target_nodes))
        self.assertEqual(len(graph.copy_continuation_candidates), len(graph.target_nodes))
        self.assertTrue(any(graph.copy_continuation_candidates))

    def test_symbol_copy_reaches_end_prediction_slot(self) -> None:
        record = _qa_jsonl_record(
            [],
            "In Python, what does len([2, 4]) return? Reply with just the value.",
            "",
            output_type="code",
        )
        graph = _text_answer_graph(
            "<test>", record, complete_answer=False,
            tokenizer=BYTE_TOKENIZER,
            answer_tokens=BYTE_TOKENIZER.encode("len([2, 4"),
        )
        end_target = graph.target_nodes[-1]
        expected_source = (
            f"{ANSWER_TOKEN_PREFIX}"
            f"{BYTE_TOKENIZER.token_label(BYTE_TOKENIZER.encode('4')[0])}"
        )
        sources = [
            graph.labels[source]
            for relation, source, target, _weight in graph.edges
            if relation == SYMBOL_COPY_RELATION and target == end_target
        ]
        self.assertIn(expected_source, sources)

    def test_numeric_literals_are_copy_candidates(self) -> None:
        record = _qa_jsonl_record(
            [],
            "In Python, what is the value of [6, 15, 24][1]? Reply with just the value.",
            "",
            output_type="code",
        )
        tokens = BYTE_TOKENIZER.encode("[6, 15, 2")
        graph = _text_answer_graph(
            "<test>", record, complete_answer=False,
            tokenizer=BYTE_TOKENIZER, answer_tokens=tokens,
        )
        start_tokens = {
            graph.labels[node]
            for _slot, node in graph.copy_start_candidates
        }
        for digit in "126":
            label = f"{ANSWER_TOKEN_PREFIX}{BYTE_TOKENIZER.token_label(BYTE_TOKENIZER.encode(digit)[0])}"
            self.assertIn(label, start_tokens)
        continuation = graph.copy_continuation_candidates[-1]
        expected = f"{ANSWER_TOKEN_PREFIX}{BYTE_TOKENIZER.token_label(BYTE_TOKENIZER.encode('4')[0])}"
        self.assertTrue(
            any(graph.labels[node] == expected for _slot, node in continuation),
            continuation,
        )

        decimal_record = _qa_jsonl_record(
            [{"type": "text", "text": "The value is 3.5."}],
            "In Python, what is the value of [3, 2][0]? Reply with just the value.",
            "",
            output_type="code",
        )
        decimal_graph = _text_answer_graph(
            "<test>", decimal_record, complete_answer=False,
            tokenizer=BYTE_TOKENIZER,
            answer_tokens=BYTE_TOKENIZER.encode("[3."),
        )
        decimal_expected = (
            f"{ANSWER_TOKEN_PREFIX}"
            f"{BYTE_TOKENIZER.token_label(BYTE_TOKENIZER.encode('5')[0])}"
        )
        self.assertTrue(any(
            decimal_graph.labels[node] == decimal_expected
            for _slot, node in decimal_graph.copy_continuation_candidates[-1]
        ))

        for literal in ("0x1f", "0o17", "0b101"):
            with self.subTest(literal=literal):
                encoded_record = _qa_jsonl_record(
                    [{"type": "code", "text": f"value = {literal}\n"}],
                    "In Python, what is the value of value? Reply with just the value.",
                    "",
                    output_type="code",
                )
                encoded_graph = _text_answer_graph(
                    "<test>", encoded_record, complete_answer=False,
                    tokenizer=BYTE_TOKENIZER,
                    answer_tokens=BYTE_TOKENIZER.encode(literal[:2]),
                )
                expected_digit = (
                    f"{ANSWER_TOKEN_PREFIX}"
                    f"{BYTE_TOKENIZER.token_label(BYTE_TOKENIZER.encode(literal[2])[0])}"
                )
                self.assertTrue(any(
                    encoded_graph.labels[node] == expected_digit
                    for _slot, node in encoded_graph.copy_continuation_candidates[-1]
                ))

    def test_code_graph_resolves_member_accesses_by_class(self) -> None:
        code = """class A {
public:
    int p;
};

class B {
public:
    int p;
};

int use() {
    A* a = new A();
    B* b = new B();
    a->p++;
    b->p++;
    return a->p + b->p;
}
"""
        graph = _text_answer_graph(
            "<test>",
            _qa_jsonl_record(
                [{"type": "code", "text": code}],
                "Which function returns int?",
                "use",
            ),
        )
        answer = graph.labels.index("<ANSWER>")
        p_nodes = [
            index for index, label in enumerate(graph.labels[:answer])
            if label == "token:p"
        ]
        self.assertEqual(len(p_nodes), 6)
        a_decl, b_decl, a_use1, b_use1, a_use2, b_use2 = p_nodes
        same = {
            (source, target)
            for relation, source, target, _ in graph.edges
            if relation == SAME_SYMBOL_RELATION
        }
        for use in (a_use1, a_use2):
            self.assertIn((use, a_decl), same)
            self.assertIn((a_decl, use), same)
            self.assertNotIn((use, b_decl), same)
            self.assertNotIn((b_decl, use), same)
        for use in (b_use1, b_use2):
            self.assertIn((use, b_decl), same)
            self.assertIn((b_decl, use), same)
            self.assertNotIn((use, a_decl), same)
            self.assertNotIn((a_decl, use), same)
        self.assertNotIn((a_decl, b_decl), same)
        self.assertNotIn((b_decl, a_decl), same)

    def test_python_graph_resolves_variables_with_jedi(self) -> None:
        code = """def one():
    value = 1
    return value

def two():
    value = 2
    return value
"""
        graph = _text_answer_graph(
            "<test>",
            _qa_jsonl_record(
                [{"type": "code", "text": code}],
                "Which function returns int?",
                "one",
            ),
        )
        answer = graph.labels.index("<ANSWER>")
        value_nodes = [
            index for index, label in enumerate(graph.labels[:answer])
            if label == "token:value"
        ]
        self.assertEqual(len(value_nodes), 4)
        one_decl, one_use, two_decl, two_use = value_nodes
        same = {
            (source, target)
            for relation, source, target, _ in graph.edges
            if relation == SAME_SYMBOL_RELATION
        }
        self.assertIn((one_decl, one_use), same)
        self.assertIn((one_use, one_decl), same)
        self.assertIn((two_decl, two_use), same)
        self.assertIn((two_use, two_decl), same)
        self.assertNotIn((one_decl, two_decl), same)
        self.assertNotIn((one_use, two_use), same)

    def test_python_graph_resolves_class_attributes_with_jedi(self) -> None:
        code = """class A:
    def __init__(self):
        self.p = 0

class B:
    def __init__(self):
        self.p = 0

def use():
    a = A()
    b = B()
    a.p += 1
    b.p += 1
    return a.p + b.p
"""
        graph = _text_answer_graph(
            "<test>",
            _qa_jsonl_record(
                [{"type": "code", "text": code}],
                "Which function returns int?",
                "use",
            ),
        )
        answer = graph.labels.index("<ANSWER>")
        p_nodes = [
            index for index, label in enumerate(graph.labels[:answer])
            if label == "token:p"
        ]
        self.assertEqual(len(p_nodes), 6)
        a_decl, b_decl, a_use1, b_use1, a_use2, b_use2 = p_nodes
        same = {
            (source, target)
            for relation, source, target, _ in graph.edges
            if relation == SAME_SYMBOL_RELATION
        }
        for use in (a_use1, a_use2):
            self.assertIn((use, a_decl), same)
            self.assertIn((a_decl, use), same)
            self.assertNotIn((use, b_decl), same)
        for use in (b_use1, b_use2):
            self.assertIn((use, b_decl), same)
            self.assertIn((b_decl, use), same)
            self.assertNotIn((use, a_decl), same)
        self.assertNotIn((a_decl, b_decl), same)

    def test_python_graph_falls_back_when_jedi_cannot_resolve_name(self) -> None:
        code = """def one():
    value = 1
    value += 1
    return value

def two():
    return value
"""
        graph = _text_answer_graph(
            "<test>",
            _qa_jsonl_record(
                [{"type": "code", "text": code}],
                "Which function returns int?",
                "one",
            ),
        )
        answer = graph.labels.index("<ANSWER>")
        value_nodes = [
            index for index, label in enumerate(graph.labels[:answer])
            if label == "token:value"
        ]
        self.assertEqual(len(value_nodes), 4)
        unresolved = value_nodes[-1]
        same = {
            (source, target)
            for relation, source, target, _ in graph.edges
            if relation == SAME_SYMBOL_RELATION
        }
        for other in value_nodes[:-1]:
            self.assertIn((unresolved, other), same)
            self.assertIn((other, unresolved), same)
        self.assertIn((value_nodes[0], value_nodes[1]), same)
        self.assertIn((value_nodes[1], value_nodes[2]), same)

    def test_unresolved_member_uses_fall_back_to_all_same_named_symbols(self) -> None:
        code = """class A {
public:
    int p;
};

class B {
public:
    int p;
};

class C {
public:
    int q;
};

int use() {
    C* c = new C();
    c->p++;
    A* a = new A();
    B* b = new B();
    a->p++;
    b->p++;
    return a->p + b->p;
}
"""
        graph = _text_answer_graph(
            "<test>",
            _qa_jsonl_record(
                [{"type": "code", "text": code}],
                "Which function returns int?",
                "use",
            ),
        )
        answer = graph.labels.index("<ANSWER>")
        p_nodes = [
            index for index, label in enumerate(graph.labels[:answer])
            if label == "token:p"
        ]
        self.assertEqual(len(p_nodes), 7)
        a_decl, b_decl, unresolved, a_use1, b_use1, a_use2, b_use2 = p_nodes
        same = {
            (source, target)
            for relation, source, target, _ in graph.edges
            if relation == SAME_SYMBOL_RELATION
        }
        for other in p_nodes:
            if other == unresolved:
                continue
            self.assertIn((unresolved, other), same)
            self.assertIn((other, unresolved), same)
        self.assertIn((a_use1, a_decl), same)
        self.assertNotIn((a_use1, b_decl), same)
        self.assertIn((b_use1, b_decl), same)
        self.assertNotIn((b_use1, a_decl), same)
        self.assertIn((a_use2, a_decl), same)
        self.assertIn((b_use2, b_decl), same)

    def test_copy_edges_carry_source_token_positions(self) -> None:
        context = [{"type": "tool_reply", "text": "<reply><stdout>7</stdout><stderr></stderr><code>0</code></reply>"}]
        graph = _text_answer_graph(
            "<test>",
            _qa_jsonl_record(context, "What is 34 + 56?", "90"),
        )
        question = graph.labels.index("<QUESTION>")

        edges = {
            relation: {source: weight for relation_name, source, _, weight in graph.edges
                       if relation_name == relation}
            for relation in (CONTEXT_INPUT_RELATION, QUESTION_INPUT_RELATION)
        }
        emitted = {relation for relation, _, _, _ in graph.edges}
        self.assertTrue(set(ROTARY_RELATIONS) <= emitted)
        # Only byte tokens are copied. Parse nodes repeat the same characters at
        # unrelated node indices, so their positions would be meaningless.
        for relation, pairs in edges.items():
            self.assertTrue(pairs, relation)
            self.assertTrue(
                all(graph.labels[source].startswith(ANSWER_TOKEN_PREFIX)
                    for source in pairs),
                relation,
            )
        question_tokens = list(edges[QUESTION_INPUT_RELATION])
        context_tokens = list(edges[CONTEXT_INPUT_RELATION])
        self.assertTrue(all(source > question for source in question_tokens))
        self.assertTrue(all(source < question for source in context_tokens))
        # Positions are one-based token offsets on a single per-record number
        # line, so the two fields never share a rotation.
        history = {
            weight for relation, _, _, weight in graph.edges
            if relation == ANSWER_HISTORY_RELATION
        }
        self.assertTrue(history)
        self.assertTrue(history <= {float(offset) for offset in range(1, ANSWER_HISTORY_WIDTH + 1)})
        question_payloads = sorted(edges[QUESTION_INPUT_RELATION].values())
        context_payloads = sorted(edges[CONTEXT_INPUT_RELATION].values())
        self.assertEqual(
            question_payloads,
            [float(ANSWER_HISTORY_WIDTH + offset)
             for offset in range(1, len(question_tokens) + 1)],
        )
        self.assertEqual(
            context_payloads,
            [float(ANSWER_HISTORY_WIDTH + len(question_tokens) + offset)
             for offset in range(1, len(context_tokens) + 1)],
        )

    def test_pause_tokens_are_inserted_at_question_boundary_and_excluded_from_loss(self) -> None:
        record = _qa_jsonl_record(
            [{"type": "text", "text": "The answer is 5."}],
            "What is 2 + 3?",
            "5",
        )
        graph = _text_answer_graph("<test>", record, pause_tokens=3)
        pause_label = f"{ANSWER_TOKEN_PREFIX}gllm_pause"
        pause_nodes = [
            index for index, label in enumerate(graph.labels) if label == pause_label
        ]
        self.assertEqual(len(pause_nodes), 3)
        self.assertLess(graph.labels.index("<QUESTION>"), pause_nodes[0])
        self.assertLess(pause_nodes[-1], graph.labels.index("<ANSWER>"))
        self.assertFalse(set(pause_nodes) & set(graph.target_nodes))
        self.assertNotIn(
            pause_label,
            [graph.labels[target] for target in graph.target_nodes],
        )
        question_sources = {
            source for relation, source, _, _ in graph.edges
            if relation == QUESTION_INPUT_RELATION
        }
        self.assertTrue(set(pause_nodes) <= question_sources)
        question_weights = sorted({
            weight for relation, source, _, weight in graph.edges
            if relation == QUESTION_INPUT_RELATION and source in pause_nodes
        })
        self.assertEqual(
            question_weights,
            [float(ANSWER_HISTORY_WIDTH + offset) for offset in range(
                len(question_sources) - 2, len(question_sources) + 1,
            )],
        )
        context_weights = sorted(
            weight for relation, _, _, weight in graph.edges
            if relation == CONTEXT_INPUT_RELATION
        )
        self.assertGreater(context_weights[0], question_weights[-1])
        with self.assertRaisesRegex(ValueError, "pause_tokens"):
            _text_answer_graph("<test>", record, pause_tokens=-1)

    def test_answer_history_width_controls_rotary_lookback(self) -> None:
        context = [{"type": "tool_reply", "text": "<reply><stdout>7</stdout><stderr></stderr><code>0</code></reply>"}]
        graph = _text_answer_graph(
            "<test>",
            _qa_jsonl_record(context, "What is 34 + 56?", "902"),
            answer_history_width=3,
        )
        history = {
            weight for relation, _, _, weight in graph.edges
            if relation == ANSWER_HISTORY_RELATION
        }
        self.assertEqual(history, {1.0, 2.0, 3.0})
        edges = {
            relation: {source: weight for relation_name, source, _, weight in graph.edges
                       if relation_name == relation}
            for relation in (CONTEXT_INPUT_RELATION, QUESTION_INPUT_RELATION)
        }
        question_tokens = list(edges[QUESTION_INPUT_RELATION])
        context_tokens = list(edges[CONTEXT_INPUT_RELATION])
        self.assertEqual(
            sorted(edges[QUESTION_INPUT_RELATION].values()),
            [float(3 + offset) for offset in range(1, len(question_tokens) + 1)],
        )
        self.assertEqual(
            sorted(edges[CONTEXT_INPUT_RELATION].values()),
            [float(3 + len(question_tokens) + offset)
             for offset in range(1, len(context_tokens) + 1)],
        )
        with self.assertRaisesRegex(ValueError, "answer_history_width"):
            _text_answer_graph(
                "<test>", _qa_jsonl_record(context, "What is 34 + 56?", "9"),
                answer_history_width=0,
            )

    def test_long_answer_graphs_use_prefix_and_train_end_only_once(self) -> None:
        answer = "x = 1\n" * 30
        example = CompletionExample(
            "<test>", [], "What is 2 + 3?", answer, "code", -1,
        )
        graphs = example.graphs(BYTE_TOKENIZER, answer_memory_slots=2)
        self.assertEqual(len(graphs), 2)
        self.assertEqual(len(graphs[0].target_nodes), TEXT_COMPLETION_WINDOW)
        self.assertNotIn(
            ANSWER_END,
            (graphs[0].labels[target] for target in graphs[0].target_nodes),
        )
        tokens = BYTE_TOKENIZER.encode(answer)
        self.assertEqual(
            len(graphs[1].target_nodes),
            len(tokens) - TEXT_COMPLETION_WINDOW + 1,
        )
        self.assertEqual(
            graphs[1].labels[graphs[1].target_nodes[-1]], ANSWER_END,
        )
        self.assertTrue(
            any(graphs[1].labels[target] == f"{ANSWER_TOKEN_PREFIX}120"
                for target in graphs[1].target_nodes),
        )
        memory_sources = {
            source for relation, source, _, _ in graphs[1].edges
            if relation == ANSWER_MEMORY_RELATION
        }
        self.assertTrue(memory_sources)
        self.assertLessEqual(len(memory_sources), 2)

    def test_answer_memory_uses_rotary_slots_after_context(self) -> None:
        memory_tokens = BYTE_TOKENIZER.encode("34")
        graph = _text_answer_graph(
            "<test>",
            _qa_jsonl_record(
                [{"type": "text", "text": "alpha"}],
                "What is 34 + 56?",
                "90",
            ),
            answer_memory_tokens=memory_tokens,
        )
        memory_edges = [
            (source, target, weight)
            for relation, source, target, weight in graph.edges
            if relation == ANSWER_MEMORY_RELATION
        ]
        self.assertTrue(memory_edges)
        self.assertEqual(len({
            graph.labels[source] for source, _, _ in memory_edges
        }), len(set(memory_tokens)))
        context_payloads = [
            weight for relation, _, _, weight in graph.edges
            if relation == CONTEXT_INPUT_RELATION
        ]
        self.assertTrue(all(
            weight > max(context_payloads)
            for _, _, weight in memory_edges
        ))
        self.assertEqual(len(graph.memory_keep_targets), len(graph.target_nodes))

    def test_memory_write_head_learns_retention_targets(self) -> None:
        model = RelationalGraphPredictor(
            vocab_size=8, hidden_dim=4, num_relations=1, num_layers=1,
            dropout=0.0,
        )
        features = torch.randn(2, 4, requires_grad=True)
        graph = SimpleNamespace(target_nodes=(0, 1), memory_keep_targets=(True, False))
        loss = _memory_keep_loss(
            model, features, torch.tensor([0, 1]), [graph],
        )
        loss.backward()
        self.assertIsNotNone(model.memory_write_head.weight.grad)
        self.assertGreater(model.memory_write_head.weight.grad.abs().sum().item(), 0.0)

    def test_reversed_operands_produce_different_question_positions(self) -> None:
        def digit_positions(question: str) -> dict[int, float]:
            graph = _text_answer_graph("<test>", _qa_jsonl_record([], question, "0"))
            return {
                BYTE_TOKENIZER.token_id(graph.labels[source].removeprefix(ANSWER_TOKEN_PREFIX)): weight
                for relation, source, _, weight in graph.edges
                if relation == QUESTION_INPUT_RELATION
                and graph.labels[source].startswith(ANSWER_TOKEN_PREFIX)
            }

        forward, reversed_ = digit_positions("What is 12 + 34?"), digit_positions("What is 34 + 12?")
        # The same multiset of digit tokens must stay distinguishable, or the
        # question collapses to an unordered bag and copied operands get shuffled.
        self.assertEqual(set(forward), set(reversed_))
        self.assertNotEqual(forward, reversed_)

    def test_batch_predictions_match_independent_graphs(self) -> None:
        parsed = [
            _text_answer_graph("<test>", _qa_jsonl_record([], question, answer))
            for question, answer in [("First?", "Yes."), ("Second?", "No, thank you.")]
        ]
        labels = sorted({UNKNOWN_LABEL, *(label for graph in parsed for label in graph.labels)})
        relations = sorted({UNKNOWN_RELATION, *(edge[0] for graph in parsed for edge in graph.edges)})
        graphs = _tensorize_graphs(
            parsed,
            {label: index for index, label in enumerate(labels)},
            {relation: index for index, relation in enumerate(relations)},
        )
        model = RelationalGraphPredictor(
            vocab_size=len(labels), hidden_dim=8, num_relations=len(relations), num_layers=2,
        ).eval()

        def predictions(batch):
            ids, edges, weights, targets = _move_batch(batch, torch.device("cpu"))
            return model(ids, edges, weights)[targets]

        with torch.inference_mode():
            torch.testing.assert_close(
                predictions(graphs), torch.cat([predictions([graph]) for graph in graphs]),
            )

    def test_all_datasets_use_one_qa_answer_objective(self) -> None:
        paths = sorted((ROOT / "curriculum_qa").glob("*.jsonl"))
        for path in paths:
            with self.subTest(path=path.name):
                records = [json.loads(line) for line in path.read_text().splitlines()]
                groups = _qa_training_groups([path])
                self.assertTrue(groups)
                self.assertTrue(all(
                    set(record) == {
                        "context", "question", "answer", "output_type", "epoch",
                    }
                    for record in records
                ))
                for graph in (graph for group in groups for graph in group):
                    *targets, end = graph.target_nodes
                    self.assertTrue(all(
                        graph.labels[index].startswith(ANSWER_TOKEN_PREFIX)
                        for index in targets
                    ))
                    self.assertEqual(graph.labels[end], ANSWER_END)
                    self.assertTrue(all(
                        source < target or (
                            relation in LOGIC_RELATIONS | PHYSICS_RELATIONS | INPUT_RELATIONS
                            and max(source, target) < graph.target_nodes[0]
                        )
                        for relation, source, target, _ in graph.edges
                    ))

    def test_prose_grounding_corpus_is_reproducible_and_held_out(self) -> None:
        train_path = ROOT / "curriculum_qa" / "prose_grounding_train.jsonl"
        validation_path = ROOT / "curriculum_qa" / "prose_grounding_validation.jsonl"
        train = [json.loads(line) for line in train_path.read_text(encoding="utf-8").splitlines()]
        validation = [
            json.loads(line) for line in validation_path.read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(
            train,
            generate_prose_grounding.records(
                "train", generate_prose_grounding.TRAIN_PASSAGES, 0,
            ),
        )
        self.assertEqual(
            validation,
            generate_prose_grounding.records(
                "validation", generate_prose_grounding.VALIDATION_PASSAGES,
                generate_prose_grounding.TRAIN_PASSAGES,
            ),
        )
        self.assertEqual((len(train), len(validation)), (3000, 450))
        train_text = "\n".join(
            [record["question"] + record["answer"] for record in train]
            + [entry["text"] for record in train for entry in record["context"]]
        )
        validation_identifiers = set(re.findall(r"(?:Vela|item)[0-9]{4}", "\n".join(
            [record["question"] + record["answer"] for record in validation]
            + [entry["text"] for record in validation for entry in record["context"]]
        )))
        self.assertTrue(validation_identifiers)
        self.assertTrue(all(identifier not in train_text for identifier in validation_identifiers))

    def test_synthetic_tool_routing_generator_is_reproducible_and_self_contained(self) -> None:
        anchors = generate_tool_routing.anchor_records()
        self.assertTrue(anchors)
        self.assertEqual(anchors, generate_tool_routing.anchor_records())

        records = generate_tool_routing.random_records(101, 1)
        self.assertEqual(records, generate_tool_routing.random_records(101, 1))
        self.assertNotEqual(records, generate_tool_routing.random_records(102, 1))
        # Anchors are the stable prefix of every epoch's records.
        self.assertEqual(records[: len(anchors)], anchors)
        for record in records:
            self.assertEqual(
                set(record), {"context", "question", "answer", "output_type", "epoch"},
            )
            self.assertEqual(record["epoch"], -1)
            self.assertEqual(record["output_type"], "code")

        answers = [
            json.loads(record["answer"][len("<tool>"):-len("</tool>")])
            for record in records
        ]
        per_tool = Counter(answer["name"] for answer in answers)
        self.assertGreaterEqual(len(per_tool), 100)
        self.assertEqual(
            {name for name in per_tool if name in generate_tool_routing.BODIES},
            set(generate_tool_routing.BODIES),
        )

        invented = [
            (record, answer)
            for record, answer in zip(records, answers)
            if answer["name"] not in generate_tool_routing.BODIES
        ]
        self.assertTrue(invented)
        for record, answer in invented:
            name = answer["name"]
            self.assertTrue(re.fullmatch(r"[a-z][a-z0-9]*(-[a-z0-9]+)*", name), name)
            self.assertLessEqual(len(name.replace("-", "")), 10)
            parameters = answer["arguments"]["args"]
            self.assertTrue(
                generate_tool_routing.MIN_PARAMETERS
                <= len(parameters)
                <= generate_tool_routing.MAX_PARAMETERS
            )
            for parameter in parameters:
                self.assertIn(parameter, record["question"])

        # Every invented tool the scorer asks about must be trained, and no
        # generated question may duplicate a scored one.
        scorer_source = (ROOT / "tests" / "score_checkpoint.py").read_text(encoding="utf-8")
        scored_invented = set(re.findall(r'id="invented-([a-z0-9-]+)"', scorer_source))
        self.assertTrue(scored_invented)
        self.assertTrue(scored_invented <= set(per_tool))
        self.assertFalse(any(record["question"] in scorer_source for record in records))

        # Fresh expansion draws new argument lists instead of repeating the
        # anchor list for one memorised call.
        argument_lists = {
            (answer["name"], json.dumps(answer["arguments"], sort_keys=True))
            for record, answer in zip(records, answers)
            if answer["name"] not in generate_tool_routing.BODIES
        }
        per_name = Counter(name for name, _ in argument_lists)
        self.assertTrue(any(count > 1 for count in per_name.values()))

    def test_coding_score_separates_reproduction_and_unseen_basics(self) -> None:
        scorer = [
            json.loads(line)
            for line in (ROOT / "tests" / "score_coding.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        manifest = json.loads(
            (ROOT / "configs" / "focused-learning-MoE.json").read_text(encoding="utf-8")
        )
        topic = next(topic for topic in manifest["topics"] if topic["name"] == "coding")
        random_paths = [
            (ROOT / "configs" / source["path"]).resolve()
            for source in topic["data"] if source["split"] == "random"
        ]
        explicit_train_paths = [
            (ROOT / "configs" / source["path"]).resolve()
            for source in topic["data"] if source["split"] == "train"
        ]
        random_groups = _qa_example_groups(random_paths)
        random_training, _ = _split_graphs(random_groups, 0.2, 42)
        training = [*random_training, *_qa_example_groups(explicit_train_paths)]
        training_pairs = {
            (example.question, example.answer)
            for group in training
            for example in group
        }
        curriculum_questions = {
            record["question"]
            for path in (ROOT / "curriculum_qa").glob("*.jsonl")
            for record in map(json.loads, path.read_text(encoding="utf-8").splitlines())
        }

        self.assertEqual(len(scorer), 11)
        self.assertTrue(all(record.get("output_type") == "code" for record in scorer))
        self.assertTrue(all(
            (record["question"], record["answer"]) in training_pairs
            for record in scorer[:5]
        ))
        self.assertTrue(all(record["question"] not in curriculum_questions for record in scorer[5:]))
        self.assertIn("sorting", scorer[-1]["question"])
        self.assertEqual(scorer[-1]["answer"], "[1, 3, 7, 9, 12]")

    def test_copy_pointer_scores_start_and_continuation_candidates(self) -> None:
        model = RelationalGraphPredictor(10, 4, 1)
        with torch.no_grad():
            for head in (model.copy_start_head, model.copy_continuation_head):
                head.weight.zero_()
                head.bias.zero_()
                head.weight[:, 0] = 1.0
        prediction_features = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        start_graph = SimpleNamespace(
            node_ids=torch.tensor([0, 0]),
            target_nodes=(0,),
            copy_start_candidates=((0, 3), (1, 5)),
            copy_start_targets=(True,),
            copy_start_contexts=(0,),
            copy_continuation_candidates=((),),
        )
        result = _apply_copy_pointer(
            model, prediction_features, torch.tensor([0]), torch.zeros((1, 10)),
            [start_graph],
        )
        self.assertEqual(result[0, 3].item(), 1.0)
        self.assertEqual(result[0, 5].item(), 1.0)
        self.assertEqual(result[0, 4].item(), 0.0)
        continuation_graph = SimpleNamespace(
            node_ids=torch.tensor([0, 0]),
            target_nodes=(0,),
            copy_start_candidates=(),
            copy_start_targets=(False,),
            copy_start_contexts=(0,),
            copy_continuation_candidates=(((2, 7),),),
        )
        continued = _apply_copy_pointer(
            model, prediction_features, torch.tensor([0]), torch.zeros((1, 10)),
            [continuation_graph],
        )
        self.assertEqual(continued[0, 7].item(), 1.0)
        no_candidates = SimpleNamespace(
            node_ids=torch.tensor([0, 0]),
            target_nodes=(0,),
            copy_start_candidates=(),
            copy_start_targets=(False,),
            copy_start_contexts=(0,),
            copy_continuation_candidates=((),),
        )
        unchanged = _apply_copy_pointer(
            model, prediction_features, torch.tensor([0]), torch.zeros((1, 10)),
            [no_candidates],
        )
        self.assertEqual(unchanged.abs().sum().item(), 0.0)
        self.assertEqual(SYMBOL_COPY_RELATION, "symbol_copy")

    def test_copy_pointer_loss_supervises_copy_and_no_copy_targets(self) -> None:
        model = RelationalGraphPredictor(10, 4, 1)
        with torch.no_grad():
            for head in (model.copy_start_head, model.copy_continuation_head):
                head.weight.zero_()
                head.bias.zero_()
                head.bias[0] = 2.0
        features = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        hit_graph = SimpleNamespace(
            node_ids=torch.tensor([0, 0]),
            target_nodes=(0,),
            copy_start_candidates=((0, 3), (1, 5)),
            copy_start_targets=(True,),
            copy_start_contexts=(0,),
            copy_continuation_candidates=((),),
        )
        miss_graph = SimpleNamespace(
            node_ids=torch.tensor([0, 0]),
            target_nodes=(0,),
            copy_start_candidates=((0, 3), (1, 5)),
            copy_start_targets=(True,),
            copy_start_contexts=(0,),
            copy_continuation_candidates=((),),
        )
        hit_loss = _copy_pointer_loss(
            model, features, torch.tensor([0]), [hit_graph], torch.tensor([3]),
        )
        miss_loss = _copy_pointer_loss(
            model, features, torch.tensor([0]), [miss_graph], torch.tensor([4]),
        )
        self.assertLess(hit_loss.item(), miss_loss.item())
        hit_loss.backward()
        self.assertIsNotNone(model.copy_start_head.weight.grad)

    def test_coding_algorithm_dataset_covers_families_with_disjoint_names(self) -> None:
        families = {
            "quick_sort", "merge_sort", "binary_search", "heap_search", "bfs", "dfs",
            "bplus_search", "binary_tree", "heap", "bplus_tree",
        }
        train_records = generate_coding_algorithms.records("train")
        validation_records = generate_coding_algorithms.records("validation")
        self.assertEqual(len(train_records), 40)
        self.assertEqual(len(validation_records), 20)
        self.assertEqual(set(generate_coding_algorithms.TRAIN_VARIANTS), families)
        self.assertEqual(set(generate_coding_algorithms.VALIDATION_VARIANTS), families)
        for record in (*train_records, *validation_records):
            self.assertEqual(record["output_type"], "code")
        self.assertEqual(
            {record["question"].split()[2] for record in train_records},
            {"Python", "C++"},
        )
        train_names = {
            value
            for variants in generate_coding_algorithms.TRAIN_VARIANTS.values()
            for variant in variants
            for value in variant.values()
        }
        validation_names = {
            value
            for variants in generate_coding_algorithms.VALIDATION_VARIANTS.values()
            for variant in variants
            for value in variant.values()
        }
        self.assertFalse(train_names & validation_names)
        self.assertFalse(
            (ROOT / "curriculum_qa" / "coding_algorithms_train.jsonl").exists()
        )
        validation_path = (
            ROOT / "curriculum_qa" / "coding_algorithms_validation.jsonl"
        )
        committed = [
            json.loads(line)
            for line in validation_path.read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(committed, validation_records)
        self.assertTrue(_qa_training_groups([validation_path]))

    def test_randomized_coding_algorithms_hold_out_names_each_epoch(self) -> None:
        variants = generate_coding_algorithms.random_variants(101, 2)
        self.assertEqual(variants, generate_coding_algorithms.random_variants(101, 2))
        self.assertNotEqual(variants, generate_coding_algorithms.random_variants(102, 2))
        generated_names = {
            value
            for family_variants in variants.values()
            for variant in family_variants
            for value in variant.values()
        }
        self.assertFalse(
            generated_names & generate_coding_algorithms._FIXED_NAMES,
        )
        self.assertFalse(
            {name.casefold() for name in generated_names} & prose_patch_sources(),
        )
        expected_placeholders = {
            "binary_tree": {"node", "tree", "value", "left", "right", "insert", "search", "root"},
            "heap": {"cls", "items", "value", "push", "pop"},
            "bplus_tree": {"cls", "keys", "value", "insert", "search", "low", "high", "mid", "order"},
        }
        for family, placeholders in expected_placeholders.items():
            for variant in variants[family]:
                self.assertEqual(set(variant), placeholders)
        self.assertEqual(
            set(variants), set(generate_coding_algorithms.GENERATED_FAMILIES),
        )
        self.assertEqual(
            set(variants) - set(generate_coding_algorithms.TRAIN_VARIANTS),
            set(generate_coding_algorithms.DATA_STRUCTURE_VARIANTS),
        )
        records = generate_coding_algorithms.random_records(101, 2)
        self.assertEqual(len(records), 72)
        self.assertEqual(len(generate_coding_algorithms.random_records(101)), 108)
        self.assertEqual(records, generate_coding_algorithms.random_records(101, 2))
        self.assertNotEqual(records, generate_coding_algorithms.random_records(102, 2))
        self.assertTrue(all(record["output_type"] == "code" for record in records))
        self.assertTrue(all("$" not in record["question"] and "$" not in record["answer"] for record in records))

        groups = _generated_example_groups(
            EpochGenerator("coding_algorithms", 0, "general", 1), 1, 42,
        )
        self.assertEqual(len(groups), 36)
        self.assertTrue(all(
            group[0].source.startswith("generated:coding_algorithms:1:")
            for group in groups
        ))
        self.assertEqual(
            groups,
            _generated_example_groups(
                EpochGenerator("coding_algorithms", 0, "general", 1), 1, 42,
            ),
        )

    def test_code_datasets_render_from_templates_and_regenerate_identifiers(self) -> None:
        epoch_only = (
            generate_code_answers,
            generate_code_generation,
            generate_code_translation_examples,
            generate_code_json_conversion,
        )
        for module in epoch_only:
            with self.subTest(dataset=module.__name__):
                first = module.random_records(101, 1)
                second = module.random_records(102, 1)
                self.assertNotEqual(first, second)

        committed_datasets = (
            (generate_coding_dynamic_programming, "coding_dynamic_programming.jsonl"),
            (generate_coding_functions, "coding_functions.jsonl"),
            (generate_coding_python_arithmetic, "coding_python_arithmetic.jsonl"),
        )
        for module, filename in committed_datasets:
            with self.subTest(dataset=filename):
                committed = [
                    json.loads(line)
                    for line in (ROOT / "curriculum_qa" / filename).read_text(
                        encoding="utf-8",
                    ).splitlines()
                ]
                self.assertEqual(module.records(), committed)
                first = module.random_records(101, 1)
                second = module.random_records(102, 1)
                self.assertEqual(first, module.random_records(101, 1))
                self.assertNotEqual(first, second)
                self.assertEqual(len(first), len(module.FAMILIES))
                static_names = {
                    value.casefold()
                    for spec in module.FAMILIES.values()
                    for value in spec["static"].values()
                }
                generated_names = {
                    value.casefold()
                    for variants in module.random_variants(101, 1).values()
                    for variant in variants
                    for value in variant.values()
                }
                self.assertFalse(static_names & generated_names)
                for record in first:
                    self.assertEqual(record["output_type"], "code")
                    self.assertTrue(record["question"])
                    self.assertTrue(record["answer"])

    def test_coding_config_regenerates_algorithm_names_each_epoch(self) -> None:
        config = json.loads(
            (ROOT / "configs" / "train-focused-coding.json").read_text(encoding="utf-8")
        )
        data_paths = {source["path"] for source in config["data"]}
        self.assertNotIn("curriculum_qa/coding_algorithms_train.jsonl", data_paths)
        self.assertIn("curriculum_qa/coding_algorithms_validation.jsonl", data_paths)
        self.assertEqual(config["epoch_generators"], [
            {
                "name": "coding_algorithms",
                "priority": 0,
                "grammar": "general",
                "variants": 3,
            },
            {
                "name": "coding_basics",
                "priority": 0,
                "grammar": "general",
                "variants": 64,
            },
            {
                "name": "coding_sorting",
                "priority": 0,
                "grammar": "general",
                "variants": 24,
            },
            {
                "name": "file_io",
                "priority": 0,
                "grammar": "general",
                "variants": 3,
            },
            {
                "name": "design_patterns",
                "priority": 0,
                "grammar": "general",
                "variants": 3,
            },
            {
                "name": "code_classes",
                "priority": 0,
                "grammar": "general",
                "variants": 3,
            },
            {
                "name": "code_composition",
                "priority": 0,
                "grammar": "general",
                "variants": 10,
            },
            {
                "name": "code_refactorings",
                "priority": 0,
                "grammar": "general",
                "variants": 3,
            },
            {
                "name": "code_run_requests",
                "priority": 0,
                "grammar": "general",
                "variants": 8,
            },
            {
                "name": "code_translations",
                "priority": 0,
                "grammar": "general",
                "variants": 3,
            },
            {
                "name": "networking",
                "priority": 0,
                "grammar": "general",
                "variants": 3,
            },
            {
                "name": "unit_tests",
                "priority": 0,
                "grammar": "general",
                "variants": 3,
            },
            {
                "name": "stack_trace_fixes",
                "priority": 0,
                "grammar": "general",
                "variants": 24,
            },
            {
                "name": "code_answers",
                "priority": 0,
                "grammar": "general",
                "variants": 3,
            },
            {
                "name": "code_generation",
                "priority": 0,
                "grammar": "general",
                "variants": 3,
            },
            {
                "name": "code_translation_examples",
                "priority": 0,
                "grammar": "general",
                "variants": 3,
            },
            {
                "name": "code_json_conversion",
                "priority": 0,
                "grammar": "general",
                "variants": 3,
            },
            {
                "name": "coding_dynamic_programming",
                "priority": 0,
                "grammar": "general",
                "variants": 1,
            },
            {
                "name": "coding_functions",
                "priority": 0,
                "grammar": "general",
                "variants": 1,
            },
            {
                "name": "coding_python_arithmetic",
                "priority": 0,
                "grammar": "general",
                "variants": 1,
            },
            {
                "name": "python_exceptions",
                "priority": 0,
                "grammar": "general",
                "variants": 16,
            },
            {
                "name": "cpp_exceptions",
                "priority": 0,
                "grammar": "general",
                "variants": 16,
            },
            {
                "name": "openmp",
                "priority": 0,
                "grammar": "general",
                "variants": 8,
            },
        ])
        self.assertEqual(
            config["bpe_exclude"],
            [
                "curriculum_qa/coding_file_io_train.jsonl",
                "curriculum_qa/coding_run_requests.jsonl",
                "curriculum_qa/coding_composition.jsonl",
            ],
        )
        data_paths = {source["path"] for source in config["data"]}
        for removed in (
            "curriculum_qa/coding_design_patterns_train.jsonl",
            "curriculum_qa/coding_networking_train.jsonl",
            "curriculum_qa/coding_unit_tests_train.jsonl",
        ):
            self.assertNotIn(removed, data_paths)
        for kept in (
            "curriculum_qa/coding_design_patterns_validation.jsonl",
            "curriculum_qa/coding_networking_validation.jsonl",
            "curriculum_qa/coding_unit_tests_validation.jsonl",
        ):
            self.assertIn(kept, data_paths)

    def test_code_generator_templates_are_external_jinja_files(self) -> None:
        for package in (
            "coding_algorithms", "coding_basics", "coding_sorting", "file_io",
            "design_patterns", "code_classes", "code_composition", "code_refactorings", "code_run_requests", "code_translations",
            "networking", "unit_tests", "stack_trace_fixes",
            "code_answers", "code_generation", "code_translation_examples",
            "code_json_conversion",
            "coding_dynamic_programming", "coding_functions",
            "coding_python_arithmetic", "python_exceptions", "cpp_exceptions",
        ):
            directory = ROOT / "templates" / package
            self.assertTrue(directory.is_dir(), directory)
            self.assertTrue(list(directory.glob("*.j2")), directory)
        for name in (
            "generate_coding_algorithms.py",
            "generate_coding_basics.py",
            "generate_coding_sorting.py",
            "generate_file_io.py",
            "generate_design_patterns.py",
            "generate_code_classes.py",
            "generate_code_composition.py",
            "generate_code_refactorings.py",
            "generate_code_run_requests.py",
            "generate_code_translations.py",
            "generate_networking.py",
            "generate_stack_trace_fixes.py",
            "generate_unit_tests.py",
            "generate_code_answers.py",
            "generate_code_generation.py",
            "generate_code_translation_examples.py",
            "generate_code_json_conversion.py",
            "generate_coding_dynamic_programming.py",
            "generate_coding_functions.py",
            "generate_coding_python_arithmetic.py",
            "generate_python_exceptions.py",
            "generate_cpp_exceptions.py",
        ):
            source = (ROOT / name).read_text(encoding="utf-8")
            self.assertNotIn("from string import Template", source)
            self.assertNotIn("Template(", source)

    def test_file_io_examples_cover_languages_operations_and_validation(self) -> None:
        families = {
            "read_file", "write_file", "append_file", "create_empty_file",
            "create_empty_json", "read_json", "write_json", "open_csv",
            "read_csv", "write_csv",
        }
        train_records = generate_file_io.records("train")
        validation_records = generate_file_io.records("validation")
        self.assertEqual(len(train_records), 40)
        self.assertEqual(len(validation_records), 20)
        self.assertEqual(set(generate_file_io.TRAIN_VARIANTS), families)
        self.assertEqual(set(generate_file_io.VALIDATION_VARIANTS), families)
        self.assertTrue(
            {"read_json", "write_json", "read_csv", "write_csv"}
            <= set(generate_file_io.VALIDATION_VARIANTS),
        )
        self.assertTrue(
            all(record["output_type"] == "code" for record in (*train_records, *validation_records)),
        )
        self.assertEqual(
            {record["question"].split()[2] for record in train_records},
            {"Python", "C++"},
        )
        train_names = {
            value
            for variants in generate_file_io.TRAIN_VARIANTS.values()
            for variant in variants
            for value in variant.values()
        }
        validation_names = {
            value
            for variants in generate_file_io.VALIDATION_VARIANTS.values()
            for variant in variants
            for value in variant.values()
        }
        self.assertFalse(train_names & validation_names)
        for split, split_records in (
            ("train", train_records),
            ("validation", validation_records),
        ):
            path = ROOT / "curriculum_qa" / f"coding_file_io_{split}.jsonl"
            committed = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(committed, split_records)
            self.assertTrue(_qa_training_groups([path]))

    def test_randomized_file_io_changes_names_and_contents_per_epoch(self) -> None:
        variants = generate_file_io.random_variants(101, 2)
        self.assertEqual(variants, generate_file_io.random_variants(101, 2))
        self.assertNotEqual(variants, generate_file_io.random_variants(102, 2))
        generated_names = {
            value
            for family_variants in variants.values()
            for variant in family_variants
            for value in variant.values()
        }
        self.assertFalse(generated_names & generate_file_io._FIXED_NAMES)
        identifier_names = {
            value.casefold()
            for family_variants in variants.values()
            for variant in family_variants
            for key, value in variant.items()
            if key not in {"filename", "text", "value"}
        }
        self.assertFalse(identifier_names & prose_patch_sources())
        records = generate_file_io.random_records(101, 2)
        self.assertEqual(len(records), 40)
        self.assertEqual(len(generate_file_io.random_records(101)), 60)
        self.assertEqual(records, generate_file_io.random_records(101, 2))
        self.assertNotEqual(records, generate_file_io.random_records(102, 2))
        self.assertTrue(all(record["output_type"] == "code" for record in records))
        self.assertTrue(all("$" not in record["question"] and "$" not in record["answer"] for record in records))
        first_question = records[0]["question"]
        second_question = generate_file_io.random_records(102, 2)[0]["question"]
        self.assertNotEqual(first_question, second_question)
        groups = _generated_example_groups(
            EpochGenerator("file_io", 0, "general", 1), 1, 42,
        )
        self.assertEqual(len(groups), 20)
        self.assertTrue(all(
            group[0].source.startswith("generated:file_io:1:")
            for group in groups
        ))

    def test_networking_examples_regenerate_names_and_hold_out_validation_names(self) -> None:
        variants = generate_networking.random_variants(101, 2)
        self.assertEqual(
            set(variants),
            {"tcp_client", "tcp_server", "flask_server", "flask_sequence"},
        )
        self.assertEqual(variants, generate_networking.random_variants(101, 2))
        self.assertNotEqual(variants, generate_networking.random_variants(102, 2))
        generated_names = {
            str(value).casefold()
            for family_variants in variants.values()
            for variant in family_variants
            for key, value in variant.items()
            if key not in {"host", "port", "message", "prefix", "start", "end"}
        }
        self.assertFalse(generated_names & generate_networking._FIXED_NAMES)
        self.assertFalse(generated_names & prose_patch_sources())
        records = generate_networking.random_records(101, 2)
        self.assertEqual(len(records), 12)
        self.assertEqual(len(generate_networking.random_records(101)), 18)
        answers = "\n".join(record["answer"] for record in records)
        self.assertIn("socket.create_connection", answers)
        self.assertIn("send(", answers)
        self.assertIn("listen(", answers)
        self.assertIn("recv(", answers)
        self.assertIn("from flask import Flask, request", answers)
        self.assertIn("print(", answers)
        self.assertIn('.replace(" ", "")', answers)
        self.assertFalse(
            (ROOT / "curriculum_qa" / "coding_networking_train.jsonl").exists()
        )
        validation_path = (
            ROOT / "curriculum_qa" / "coding_networking_validation.jsonl"
        )
        committed = [
            json.loads(line)
            for line in validation_path.read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(committed, generate_networking.records("validation"))
        groups = _generated_example_groups(
            EpochGenerator("networking", 0, "general", 1), 1, 42,
        )
        self.assertEqual(len(groups), 6)

    def test_unit_test_examples_regenerate_generator_and_test_identifiers(self) -> None:
        variants = generate_unit_tests.random_variants(101, 2)
        self.assertEqual(variants, generate_unit_tests.random_variants(101, 2))
        self.assertNotEqual(variants, generate_unit_tests.random_variants(102, 2))
        generated_names = {
            value.casefold() for variant in variants for value in variant.values()
        }
        self.assertFalse(generated_names & generate_unit_tests._FIXED_NAMES)
        self.assertFalse(generated_names & prose_patch_sources())
        records = generate_unit_tests.random_records(101, 2)
        self.assertEqual(len(records), 6)
        self.assertEqual(len(generate_unit_tests.random_records(101)), 9)
        answers = "\n".join(record["answer"] for record in records)
        self.assertIn("yield ", answers)
        self.assertIn("@pytest.mark.parametrize", answers)
        self.assertIn("#include <gtest/gtest.h>", answers)
        self.assertIn("ASSERT_LE", answers)
        self.assertIn("EXPECT_EQ", answers)
        self.assertFalse(
            (ROOT / "curriculum_qa" / "coding_unit_tests_train.jsonl").exists()
        )
        validation_path = (
            ROOT / "curriculum_qa" / "coding_unit_tests_validation.jsonl"
        )
        committed = [
            json.loads(line)
            for line in validation_path.read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(committed, generate_unit_tests.records("validation"))
        groups = _generated_example_groups(
            EpochGenerator("unit_tests", 0, "general", 1), 1, 42,
        )
        self.assertEqual(len(groups), 3)

    def test_design_pattern_examples_cover_patterns_validation_and_interface(self) -> None:
        families = {
            "visitor", "decorator", "factory", "singleton", "builder",
            "prototype", "map_reduce", "adapter", "memento", "state",
            "strategy", "proxy", "facade", "template_method", "interface",
        }
        self.assertEqual(set(generate_design_patterns._PATTERNS), families)
        self.assertEqual(set(generate_design_patterns.VALIDATION_VARIANTS), {"state"})
        self.assertIn("interface", generate_design_patterns.TRAIN_VARIANTS)
        train_records = generate_design_patterns.records("train")
        validation_records = generate_design_patterns.records("validation")
        self.assertEqual(len(train_records), 4)
        self.assertEqual(len(validation_records), 2)
        self.assertFalse(
            (ROOT / "curriculum_qa" / "coding_design_patterns_train.jsonl").exists()
        )
        validation_path = (
            ROOT / "curriculum_qa" / "coding_design_patterns_validation.jsonl"
        )
        committed = [
            json.loads(line)
            for line in validation_path.read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(committed, validation_records)
        self.assertTrue(_qa_training_groups([validation_path]))
        self.assertTrue(any(
            "state pattern" in record["question"] for record in validation_records
        ))
        self.assertTrue(any(
            "abstract interface" in record["question"] for record in train_records
        ))

    def test_randomized_design_patterns_and_interfaces_change_each_epoch(self) -> None:
        variants = generate_design_patterns.random_variants(101, 2)
        self.assertEqual(
            variants, generate_design_patterns.random_variants(101, 2),
        )
        self.assertNotEqual(
            variants, generate_design_patterns.random_variants(102, 2),
        )
        for seed in (101, 102, 42 * 100003 + 19):
            names = {
                value.casefold()
                for family_variants in generate_design_patterns.random_variants(seed, 3).values()
                for variant in family_variants
                for key, value in variant.items()
                if key not in {"py_type", "cpp_type", "type_label"}
            }
            self.assertFalse(names & LANGUAGE_KEYWORDS)
        for seed in (101, 102, 42 * 100003 + 9):
            names = {
                value.casefold()
                for family_variants in generate_design_patterns.random_variants(seed, 2).values()
                for variant in family_variants
                for key, value in variant.items()
                if key not in {"py_type", "cpp_type", "type_label"}
            }
            self.assertFalse(names & prose_patch_sources())
        self.assertEqual(set(variants), set(generate_design_patterns._PATTERNS))
        records = generate_design_patterns.random_records(101, 2)
        self.assertEqual(len(records), 60)
        self.assertEqual(len(generate_design_patterns.random_records(101)), 90)
        self.assertEqual(records, generate_design_patterns.random_records(101, 2))
        self.assertNotEqual(records, generate_design_patterns.random_records(102, 2))
        self.assertTrue(all(record["output_type"] == "code" for record in records))
        self.assertTrue(all("$" not in record["question"] and "$" not in record["answer"] for record in records))
        interface_records = [
            record for record in records if "abstract interface" in record["question"]
        ]
        self.assertEqual(len(interface_records), 4)
        for record in interface_records:
            concrete_count = sum(
                1 for name in ("concrete1", "concrete2", "concrete3")
                if name in record["question"] or name in record["answer"]
            )
            self.assertGreaterEqual(concrete_count, 0)
            self.assertIn(" and " if "concrete classes" in record["question"] else "", record["question"])
            self.assertIn(("new " if record["question"].startswith("Write a C++") else "("), record["answer"])
        for language in ("Python", "C++"):
            language_records = [
                record for record in interface_records
                if record["question"].startswith(f"Write a {language}")
            ]
            self.assertTrue(language_records)
            for record in language_records:
                self.assertTrue(
                    "class " in record["answer"]
                    and ("->" in record["answer"] or "->" in record["answer"])
                )
        groups = _generated_example_groups(
            EpochGenerator("design_patterns", 0, "general", 1), 1, 42,
        )
        self.assertEqual(len(groups), 30)
        self.assertTrue(all(
            group[0].source.startswith("generated:design_patterns:1:")
            for group in groups
        ))

    def test_code_translations_cover_functions_classes_globals_and_types(self) -> None:
        families = {
            f"{program}_{direction}"
            for program in ("function_int", "function_string_list", "class_properties", "globals")
            for direction in ("cpp_to_python", "python_to_cpp")
        }
        self.assertEqual(set(generate_code_translations.FAMILY_LANGUAGES), families)
        variants = generate_code_translations.random_variants(101, 2)
        self.assertEqual(variants, generate_code_translations.random_variants(101, 2))
        self.assertNotEqual(variants, generate_code_translations.random_variants(102, 2))
        records = generate_code_translations.random_records(101, 2)
        self.assertEqual(records, generate_code_translations.random_records(101, 2))
        self.assertNotEqual(records, generate_code_translations.random_records(102, 2))
        self.assertEqual(len(records), 16)
        self.assertEqual(len(generate_code_translations.random_records(101)), 24)
        cpp_to_python = [
            record for record in records
            if record["question"].startswith("Translate the following C++")
        ]
        python_to_cpp = [
            record for record in records
            if record["question"].startswith("Translate the following Python")
        ]
        self.assertEqual(len(cpp_to_python), 8)
        self.assertEqual(len(python_to_cpp), 8)
        for record in cpp_to_python:
            self.assertIn("to Python.", record["question"])
            self.assertIn(": int", record["answer"])
        for record in python_to_cpp:
            self.assertIn("to C++.", record["question"])
            self.assertIn(";", record["answer"])
        class_records = [record for record in records if " class " in record["question"]]
        self.assertEqual(len(class_records), 4)
        for record in class_records:
            source = record["context"][0]["text"]
            answer = record["answer"]
            self.assertIn("int", source + answer)
            if "to Python." in record["question"]:
                self.assertIn("std::vector<std::string>", source)
                self.assertIn("list[str]", answer)
                self.assertIn("self.", answer)
            else:
                self.assertIn("list[str]", source)
                self.assertIn("std::vector<std::string>", answer)
                self.assertIn("this->", answer)
        global_records = [
            record for record in records if " program " in record["question"]
        ]
        self.assertEqual(len(global_records), 4)
        for record in global_records:
            combined = record["context"][0]["text"] + record["answer"]
            self.assertIn("int", combined)
            self.assertTrue("std::vector<std::string>" in combined and "list[str]" in combined)
            self.assertIn("global ", combined)
        string_function_records = [
            record for record in records
            if "function" in record["question"]
            and "list[str]" in record["context"][0]["text"] + record["answer"]
        ]
        self.assertEqual(len(string_function_records), 4)
        groups = _generated_example_groups(
            EpochGenerator("code_translations", 0, "general", 1), 1, 42,
        )
        self.assertEqual(len(groups), 8)
        self.assertTrue(all(
            group[0].source.startswith("generated:code_translations:1:")
            for group in groups
        ))

    def test_code_refactorings_cover_move_out_renames_and_type_changes(self) -> None:
        families = {
            "move_out_1", "move_out_2", "move_out_3",
            "rename_property", "rename_method", "rename_class",
            "rename_local", "rename_parameter", "rename_loop_variable",
            "change_parameter_int_to_double", "change_parameter_char_to_character",
            "change_field_int_to_double", "change_field_char_to_character",
            "change_local_int_to_double", "change_local_char_to_character",
            "flatten_nested_loop", "unroll_loop", "inline_function",
            "array_of_objects_to_arrays", "global_variables_to_object",
            "global_variable_to_atomic", "for_loop_to_for_each",
            "raw_pointer_global_to_shared_ptr", "raw_pointer_local_to_unique_ptr",
            "for_loop_to_list_comprehension", "split_single_line_statements",
            "use_frozen_dict",
        }
        self.assertEqual(set(generate_code_refactorings.FAMILY_LANGUAGES), families)
        variants = generate_code_refactorings.random_variants(101, 2)
        self.assertEqual(variants, generate_code_refactorings.random_variants(101, 2))
        self.assertNotEqual(variants, generate_code_refactorings.random_variants(102, 2))
        records = generate_code_refactorings.random_records(101, 2)
        self.assertEqual(records, generate_code_refactorings.random_records(101, 2))
        self.assertNotEqual(records, generate_code_refactorings.random_records(102, 2))
        self.assertEqual(len(records), 68)
        self.assertEqual(len(generate_code_refactorings.random_records(101)), 102)
        self.assertTrue(all(record["output_type"] == "code" for record in records))
        move_records = [record for record in records if "out of the class definition" in record["question"]]
        self.assertEqual(len(move_records), 6)
        for record in move_records:
            self.assertIn("::", record["answer"])
        self.assertEqual(sum("Rename property" in record["question"] for record in records), 4)
        self.assertEqual(sum("Rename method" in record["question"] for record in records), 4)
        self.assertEqual(sum("leaving class" in record["question"] for record in records), 4)
        self.assertEqual(sum("Rename local variable" in record["question"] for record in records), 4)
        self.assertEqual(sum("Rename parameter" in record["question"] for record in records), 4)
        self.assertEqual(sum("Rename loop variable" in record["question"] for record in records), 4)
        self.assertEqual(sum("from int to double" in record["question"] for record in records), 6)
        self.assertEqual(sum("from char to class Character" in record["question"] for record in records), 6)
        self.assertTrue(any("class Character" in record["answer"] for record in records))
        self.assertTrue(any("Rename the Python class" in record["question"] for record in records))
        self.assertTrue(any("Rename the C++ class" in record["question"] for record in records))
        flatten_records = [
            record for record in records if "Optimize the nested loop" in record["question"]
        ]
        self.assertEqual(len(flatten_records), 2)
        for record in flatten_records:
            source = record["context"][0]["text"]
            self.assertEqual(source.count("for ("), 2)
            self.assertEqual(record["answer"].count("for ("), 1)
            self.assertIn("/", record["answer"])
            self.assertIn("%", record["answer"])
        unroll_records = [
            record for record in records if "Unroll the loop" in record["question"]
        ]
        self.assertEqual(len(unroll_records), 2)
        for record in unroll_records:
            self.assertEqual(record["answer"].count("for ("), 2)
            self.assertIn("+= 4", record["answer"])
            self.assertIn("+ 3 <", record["answer"])
        inline_records = [
            record for record in records if "Inline the C++ function" in record["question"]
        ]
        self.assertEqual(len(inline_records), 2)
        for record in inline_records:
            self.assertEqual(record["context"][0]["text"].count("return"), 2)
            self.assertEqual(record["answer"].count("return"), 1)
        separate_records = [
            record for record in records if "separate arrays" in record["question"]
        ]
        self.assertEqual(len(separate_records), 2)
        for record in separate_records:
            source = record["context"][0]["text"]
            self.assertEqual(source.count("array<"), 1)
            self.assertEqual(record["answer"].count("array<"), 2)
            self.assertIn("1024", record["answer"])
            self.assertRegex(source, r"\[\w+\]\.\w+ =")
            self.assertRegex(record["answer"], r"\.\w+\[\w+\] =")
        global_records = [
            record for record in records
            if "global variable" in record["question"] and "atomic" not in record["question"]
        ]
        self.assertEqual(len(global_records), 2)
        for record in global_records:
            source = record["context"][0]["text"]
            self.assertNotIn("class ", source)
            self.assertNotIn("this->", source)
            self.assertIn("++", source)
            self.assertIn("class ", record["answer"])
            self.assertIn("public:", record["answer"])
            self.assertIn("private:", record["answer"])
            self.assertIn("this->", record["answer"])
            self.assertIn("++", record["answer"])
        atomic_records = [
            record for record in records if "atomic integer" in record["question"]
        ]
        self.assertEqual(len(atomic_records), 2)
        atomic_variants = variants["global_variable_to_atomic"]
        self.assertTrue(atomic_variants[0]["local_before"])
        self.assertTrue(atomic_variants[0]["local_after"])
        self.assertTrue(atomic_variants[1]["local_before"])
        self.assertFalse(atomic_variants[1]["local_after"])
        for record, variant in zip(atomic_records, atomic_variants):
            source = record["context"][0]["text"]
            self.assertNotIn("std::atomic", source)
            self.assertEqual(source.count("std::thread"), 2)
            self.assertIn("std::atomic<int>", record["answer"])
            self.assertEqual(record["answer"].count("std::thread"), 2)
            self.assertIn("++;", record["answer"])
            self.assertIn("+= 3;", record["answer"])
            local_count = 4 if variant["local_before"] == variant["local_after"] else 2
            self.assertEqual(source.count("int "), local_count + 1)
            self.assertEqual(record["answer"].count("int "), local_count)
            if variant["local_after"]:
                self.assertGreaterEqual(source.count("++;"), 5)
            else:
                self.assertEqual(source.count("++;"), 3)
        lambda_records = [
            record for record in records if "call with a lambda" in record["question"]
        ]
        self.assertEqual(len(lambda_records), 4)
        for record in lambda_records:
            source = record["context"][0]["text"]
            answer = record["answer"]
            if "Python" in record["question"]:
                self.assertIn("for ", source)
                self.assertNotIn("for_each", source)
                self.assertNotIn("lambda", source)
                self.assertNotIn("for ", answer)
                self.assertIn("for_each(", answer)
                self.assertIn("lambda ", answer)
                self.assertIn(".append(", answer)
            else:
                self.assertIn("for (", source)
                self.assertNotIn("std::for_each", source)
                self.assertIn("std::for_each(", answer)
                self.assertNotIn("for (", answer)
                self.assertIn("[&](", answer)
        shared_pointer_records = [
            record for record in records if "shared pointer" in record["question"]
        ]
        self.assertEqual(len(shared_pointer_records), 2)
        for record in shared_pointer_records:
            source = record["context"][0]["text"]
            answer = record["answer"]
            self.assertIn("int*", source)
            self.assertNotIn("shared_ptr", source)
            self.assertIn("std::shared_ptr<int>", answer)
            self.assertNotIn("int*", answer)
            self.assertIn("global", record["question"])
        unique_pointer_records = [
            record for record in records if "unique pointer" in record["question"]
        ]
        self.assertEqual(len(unique_pointer_records), 2)
        for record in unique_pointer_records:
            source = record["context"][0]["text"]
            answer = record["answer"]
            self.assertIn("int*", source)
            self.assertIn("new int(", source)
            self.assertNotIn("unique_ptr", source)
            self.assertIn("std::unique_ptr<int>", answer)
            self.assertIn("std::move(", answer)
            self.assertNotIn("int*", answer)
            self.assertIn("allocated with new", record["question"])
            self.assertIn("passed to", record["question"])
        comprehension_records = [
            record for record in records
            if "list comprehension" in record["question"]
        ]
        self.assertEqual(len(comprehension_records), 2)
        for record in comprehension_records:
            source = record["context"][0]["text"]
            answer = record["answer"]
            self.assertIn("for ", source)
            self.assertIn(".append(", source)
            self.assertNotIn(".append(", answer)
            self.assertRegex(answer, r"\[.* for .* in .*\]")
        split_records = [
            record for record in records
            if "on a separate line" in record["question"]
        ]
        self.assertEqual(len(split_records), 2)
        for record in split_records:
            source = record["context"][0]["text"]
            answer = record["answer"]
            self.assertIn(";", source)
            self.assertEqual(source.count(";"), 1)
            self.assertNotIn(";", answer)
            self.assertEqual(answer.count("\n"), source.count("\n") + 1)
            self.assertEqual(answer.count('"distance"'), 1)
            self.assertEqual(answer.count('"time"'), 1)
        frozen_dict_records = [
            record for record in records if "frozen_dict" in record["question"]
        ]
        self.assertEqual(len(frozen_dict_records), 2)
        for record, variant in zip(
            frozen_dict_records, variants["use_frozen_dict"], strict=True,
        ):
            source = record["context"][0]["text"]
            answer = record["answer"]
            self.assertIn(variant["mapping"], record["question"])
            self.assertIn(variant["fn"], record["question"])
            self.assertNotIn("frozen_dict", source)
            self.assertIn("frozen_dict(", answer)
            self.assertNotIn("= {", answer)
            self.assertIn(f'{{"{variant["key"]}": "{variant["value"]}"}}', answer)
        groups = _generated_example_groups(
            EpochGenerator("code_refactorings", 0, "general", 1), 1, 42,
        )
        self.assertEqual(len(groups), 34)
        self.assertTrue(all(
            group[0].source.startswith("generated:code_refactorings:1:")
            for group in groups
        ))

    def test_stack_trace_fixes_answer_key_error_with_membership_check(self) -> None:
        variants = generate_stack_trace_fixes.random_variants(101, 2)
        self.assertEqual(variants, generate_stack_trace_fixes.random_variants(101, 2))
        self.assertNotEqual(variants, generate_stack_trace_fixes.random_variants(102, 2))
        records = generate_stack_trace_fixes.random_records(101, 2)
        self.assertEqual(records, generate_stack_trace_fixes.random_records(101, 2))
        self.assertEqual(len(records), 2)
        self.assertEqual(len(generate_stack_trace_fixes.random_records(101)), 3)
        for record in records:
            self.assertEqual(
                [entry["type"] for entry in record["context"]],
                ["stack_trace"],
            )
            trace = parse_stack_trace(record["context"][0]["text"])
            self.assertEqual(trace.exception_type, "KeyError")
            self.assertIsNotNone(trace.failure_frame)
            assert trace.failure_frame is not None
            self.assertIn("return ", trace.failure_frame.code or "")
            self.assertIn(" in ", record["answer"])
            self.assertIn("if ", record["answer"])
            self.assertEqual(
                record["question"], "Fix the bug shown by this Python stack trace.",
            )
        groups = _generated_example_groups(
            EpochGenerator("stack_trace_fixes", 0, "general", 1), 1, 42,
        )
        self.assertEqual(len(groups), 1)
        self.assertTrue(
            groups[0][0].source.startswith("generated:stack_trace_fixes:1:")
        )
        for group in groups:
            for example in group:
                graph = example.graphs(BYTE_TOKENIZER)[0]
                self.assertIn("syntax:python_stack_trace", graph.labels)
                self.assertIn("<CONTEXT_STACK_TRACE>", graph.labels)

    def test_python_and_cpp_exception_generators_vary_names_types_and_calls(self) -> None:
        cases = (
            (generate_python_exceptions, "python_exceptions", "try_except", "python", "try", "except", "raise"),
            (generate_cpp_exceptions, "cpp_exceptions", "try_catch", "cpp", "try", "catch", "throw"),
        )
        for module, generator_name, family, language, try_kw, catch_kw, raise_kw in cases:
            first = module.random_variants(101, 16)
            second = module.random_variants(102, 16)
            self.assertEqual(first, module.random_variants(101, 16))
            self.assertNotEqual(first, second)
            self.assertEqual(set(first), {family})
            variants = first[family]
            self.assertEqual(len(variants), 16)
            caught = {variant["caught_exception"] for variant in variants}
            raised = {variant["raised_exception"] for variant in variants}
            calls = {
                call for variant in variants for call in variant["calls"]
            }
            self.assertGreater(len(caught), 1)
            self.assertGreater(len(raised), 1)
            self.assertGreater(len(calls), 4)
            records = module.random_records(101, 16)
            self.assertEqual(len(records), 16)
            for variant, record in zip(variants, records, strict=True):
                self.assertGreaterEqual(len(variant["calls"]), 2)
                self.assertLessEqual(len(variant["calls"]), 4)
                self.assertEqual(len(variant["calls"]), len(set(variant["calls"])))
                self.assertIn(f"{try_kw}", record["answer"])
                self.assertIn(f"{catch_kw}", record["answer"])
                self.assertIn(f"{raise_kw}", record["answer"])
                self.assertIn(variant["local"], record["answer"])
                self.assertIn(variant["error_local"], record["answer"])
                self.assertIn(variant["caught_exception"], record["answer"])
                self.assertIn(variant["raised_exception"], record["answer"])
                for call in variant["calls"]:
                    self.assertIn(f"{call}({variant['local']})", record["answer"])
                self.assertIn(variant["fn"], record["question"])
                self.assertIn(variant["local"], record["question"])
                self.assertIn(variant["error_local"], record["question"])
                self.assertIn(variant["caught_exception"], record["question"])
                self.assertIn(variant["raised_exception"], record["question"])
                for call in variant["calls"]:
                    self.assertIn(call, record["question"])
                self.assertEqual(record["output_type"], "code")
                self.assertEqual(record["context"], [])
            groups = _generated_example_groups(
                EpochGenerator(generator_name, 0, "general", 1), 1, 42,
            )
            self.assertEqual(len(groups), 1)
            for group in groups:
                for example in group:
                    example.graphs(BYTE_TOKENIZER)

    def test_code_class_generator_reuses_earliest_class_after_window(self) -> None:
        first = generate_code_classes.random_variants(101, 2)
        second = generate_code_classes.random_variants(102, 2)
        self.assertEqual(first, generate_code_classes.random_variants(101, 2))
        self.assertNotEqual(first, second)
        self.assertEqual(set(first), {"classes"})
        records = generate_code_classes.random_records(101, 2)
        self.assertEqual(len(records), 4)
        languages = set()
        for record in records:
            answer = record["answer"]
            question = record["question"]
            class_names = re.findall(r"^class (\w+)", answer, re.M)
            self.assertEqual(len(class_names), 3)
            instances = re.findall(
                r"^\s*(?:\w+\s+)?(\w+)\s*="
                r"|^\s*" + re.escape(class_names[0]) + r"\s+(\w+)\(",
                answer,
                re.M,
            )
            self.assertTrue(instances)
            earliest = class_names[0]
            declaration_start = answer.index(f"class {earliest}")
            reuse_positions = [
                match.start()
                for match in re.finditer(
                    rf"\b{re.escape(earliest)}\b", answer,
                )
            ]
            final_reuse = reuse_positions[-1]
            declaration_tokens = len(BYTE_TOKENIZER.encode(answer[:declaration_start]))
            reuse_tokens = len(BYTE_TOKENIZER.encode(answer[:final_reuse]))
            self.assertGreater(
                reuse_tokens - declaration_tokens,
                TEXT_COMPLETION_WINDOW,
            )
            is_python = "def " in answer
            for name in class_names:
                self.assertIn(name, question)
                if is_python:
                    instantiations = re.findall(
                        rf"=\s*{re.escape(name)}\(", answer,
                    )
                else:
                    instantiations = re.findall(
                        rf"\b{re.escape(name)}\s+\w+\(", answer,
                    )
                self.assertEqual(len(instantiations), 2)
            for name in re.findall(r"instances (.*), result ", question):
                for instance in name.replace(" and ", ", ").split(", "):
                    self.assertIn(instance, answer)
            language = "python" if "class " in answer and "def " in answer else "cpp"
            languages.add(language)
            example = CompletionExample(
                "<test>", [], question, answer, "code", -1,
            )
            graphs = example.graphs(BYTE_TOKENIZER, answer_memory_slots=ANSWER_MEMORY_SLOTS)
            self.assertGreater(len(graphs), 2)
            self.assertTrue(any(
                relation == ANSWER_MEMORY_RELATION
                for graph in graphs[1:]
                for relation, _, _, _ in graph.edges
            ))
        self.assertEqual(languages, {"python", "cpp"})
        groups = _generated_example_groups(
            EpochGenerator("code_classes", 0, "general", 1), 1, 42,
        )
        self.assertEqual(len(groups), 2)
        self.assertTrue(all(
            group[0].source.startswith("generated:code_classes:1:")
            for group in groups
        ))

    def test_coding_basics_generator_pairs_calculator_calls_with_replies(self) -> None:
        variants = generate_coding_basics.random_variants(101, 2)
        self.assertEqual(variants, generate_coding_basics.random_variants(101, 2))
        self.assertNotEqual(variants, generate_coding_basics.random_variants(102, 2))
        records = generate_coding_basics.random_records(101, 2)
        self.assertEqual(records, generate_coding_basics.random_records(101, 2))
        self.assertEqual(len(records), 78)
        self.assertEqual(len(generate_coding_basics.random_records(101)), 117)
        index = 0
        while index < len(records):
            call_record = records[index]
            if not call_record["answer"].startswith("<tool>"):
                index += 1
                continue
            reply_record = records[index + 1]
            index += 2
            self.assertEqual(call_record["context"], [])
            self.assertEqual(call_record["output_type"], "code")
            self.assertEqual(call_record["question"], reply_record["question"])
            self.assertEqual(reply_record["output_type"], "prose")
            self.assertEqual(reply_record["context"][0]["type"], "tool_reply")
            call = parse_tool_call(call_record["answer"])
            self.assertEqual(call.name, "calculate")
            result = run_workspace_tool(call.name, call.arguments, ROOT)
            self.assertEqual(result.return_code, 0)
            self.assertEqual(result.stdout.strip(), reply_record["answer"])
        groups = _generated_example_groups(
            EpochGenerator("coding_basics", 0, "general", 1), 1, 42,
        )
        self.assertEqual(len(groups), 39)
        for group in groups:
            for example in group:
                example.graphs(BYTE_TOKENIZER)

    def test_coding_basics_epochs_generate_range_counts_with_literals_and_locals(self) -> None:
        first = generate_coding_basics.random_variants(101, 12)
        second = generate_coding_basics.random_variants(102, 12)
        for generated in (first, second):
            for family in ("range_count", "range_count_local", "range_count_step"):
                self.assertEqual(len(generated[family]), 12)
            for family in ("range_count", "range_count_local"):
                pairs = [
                    (variant["start"], variant["stop"])
                    for variant in generated[family]
                ]
                self.assertEqual(len(pairs), len(set(pairs)))
            for variant in generated["range_count"]:
                start, stop = variant["start"], variant["stop"]
                self.assertIn(
                    f"for step in range({variant['range_arguments_literal']})?",
                    variant["question"],
                )
                self.assertEqual(
                    variant["expression"],
                    f"len(range({variant['range_arguments_literal']}))",
                )
                self.assertEqual(variant["answer"], str(max(0, stop - start)))
            for variant in generated["range_count_local"]:
                start, stop = variant["start"], variant["stop"]
                self.assertIn(f"def {variant['fn']}():", variant["question"])
                self.assertIn(
                    f"{variant['start_local']} = {variant['start_literal']}",
                    variant["question"],
                )
                self.assertIn(
                    f"{variant['stop_local']} = {variant['stop_literal']}",
                    variant["question"],
                )
                self.assertIn(
                    "for step in range("
                    f"{variant['start_local']}, {variant['stop_local']}):",
                    variant["question"],
                )
                self.assertEqual(
                    variant["expression"],
                    f"len(range({variant['start_literal']}, {variant['stop_literal']}))",
                )
                self.assertEqual(variant["answer"], str(max(0, stop - start)))
            for variant in generated["range_count_step"]:
                start, stop, step = (
                    variant["start"], variant["stop"], variant["step"],
                )
                self.assertIn(
                    f"for step in range({variant['range_arguments_literal']})?",
                    variant["question"],
                )
                self.assertEqual(
                    variant["expression"],
                    f"len(range({variant['range_arguments_literal']}))",
                )
                self.assertEqual(
                    variant["answer"],
                    str(max(0, (stop - start + step - 1) // step)),
                )
        self.assertNotEqual(
            [(variant["start"], variant["stop"]) for variant in first["range_count"]],
            [(variant["start"], variant["stop"]) for variant in second["range_count"]],
        )
        first_names = {
            variant[key]
            for variant in first["range_count_local"]
            for key in ("fn", "start_local", "stop_local")
        }
        second_names = {
            variant[key]
            for variant in second["range_count_local"]
            for key in ("fn", "start_local", "stop_local")
        }
        self.assertFalse(first_names & second_names)

    def test_coding_basics_epochs_balance_literal_and_local_list_lengths(self) -> None:
        first = generate_coding_basics.random_variants(101, 12)
        second = generate_coding_basics.random_variants(102, 12)
        for generated in (first, second):
            for family in ("len", "len_local"):
                self.assertEqual(
                    [len(variant["values"]) for variant in generated[family]],
                    list(range(12)),
                )
        first_locals = {variant["local"] for variant in first["len_local"]}
        second_locals = {variant["local"] for variant in second["len_local"]}
        self.assertEqual(len(first_locals), 12)
        self.assertFalse(first_locals & second_locals)
        self.assertNotEqual(
            [variant["values"] for variant in first["len_local"]],
            [variant["values"] for variant in second["len_local"]],
        )
        for variant in first["len_local"]:
            self.assertIn(
                f"{variant['local']} = {variant['values_literal']}", variant["question"],
            )
            self.assertIn(f"len({variant['local']})", variant["question"])
            self.assertEqual(variant["expression"], f"len({variant['values_literal']})")

    def test_coding_basics_epochs_generate_direct_and_local_list_indexing(self) -> None:
        first = generate_coding_basics.random_variants(101, 12)
        second = generate_coding_basics.random_variants(102, 12)
        for generated in (first, second):
            for family in ("index", "index_local"):
                lengths = {len(variant["values"]) for variant in generated[family]}
                self.assertGreaterEqual(len(lengths), 3)
                for variant in generated[family]:
                    self.assertLess(variant["index"], len(variant["values"]))
                    self.assertEqual(
                        variant["answer"], str(variant["values"][variant["index"]]),
                    )
                    self.assertIn(f"def {variant['fn']}():", variant["question"])
                    self.assertEqual(
                        variant["expression"],
                        f"{variant['values_literal']}[{variant['index_literal']}]",
                    )
            for variant in generated["index_local"]:
                self.assertIn(
                    f"{variant['local']} = {variant['values_literal']}",
                    variant["question"],
                )
                self.assertIn(
                    f"return {variant['local']}[{variant['index_literal']}]",
                    variant["question"],
                )
            for variant in generated["index_inline"]:
                self.assertEqual(
                    variant["question"],
                    f"In Python, what is the value of "
                    f"{variant['values_literal']}[{variant['index_literal']}]? "
                    "Reply with just the value.",
                )
                self.assertEqual(
                    variant["expression"],
                    f"{variant['values_literal']}[{variant['index_literal']}]",
                )
                _text_answer_graph(
                    "<test>",
                    _qa_jsonl_record(
                        [], variant["question"], "", output_type="code",
                    ),
                    complete_answer=False,
                )
        first_names = {
            variant[key]
            for family in ("index", "index_local")
            for variant in first[family]
            for key in (("fn", "local") if family == "index_local" else ("fn",))
        }
        second_names = {
            variant[key]
            for family in ("index", "index_local")
            for variant in second[family]
            for key in (("fn", "local") if family == "index_local" else ("fn",))
        }
        self.assertFalse(first_names & second_names)
        self.assertNotEqual(
            [variant["values"] for variant in first["index_local"]],
            [variant["values"] for variant in second["index_local"]],
        )

    def test_coding_basics_epochs_generate_tuple_lengths_and_indexing(self) -> None:
        first = generate_coding_basics.random_variants(101, 12)
        second = generate_coding_basics.random_variants(102, 12)
        for generated in (first, second):
            for family in ("tuple_len", "tuple_len_local"):
                self.assertEqual(
                    [len(variant["values"]) for variant in generated[family]],
                    list(range(12)),
                )
                self.assertTrue(all(
                    isinstance(variant["values"], tuple)
                    for variant in generated[family]
                ))
            for family in ("tuple_index", "tuple_index_local"):
                lengths = {len(variant["values"]) for variant in generated[family]}
                self.assertGreaterEqual(len(lengths), 3)
                for variant in generated[family]:
                    self.assertIsInstance(variant["values"], tuple)
                    self.assertLess(variant["index"], len(variant["values"]))
                    self.assertEqual(
                        variant["answer"], str(variant["values"][variant["index"]]),
                    )
                    self.assertIn(f"def {variant['fn']}():", variant["question"])
            for family in ("tuple_len_local", "tuple_index_local"):
                for variant in generated[family]:
                    self.assertIn(
                        f"{variant['local']} = {variant['values_literal']}",
                        variant["question"],
                    )
        self.assertNotEqual(
            [variant["values"] for variant in first["tuple_index_local"]],
            [variant["values"] for variant in second["tuple_index_local"]],
        )
        first_names = {
            variant[key]
            for family in ("tuple_len_local", "tuple_index", "tuple_index_local")
            for variant in first[family]
            for key in (
                ("local",) if family == "tuple_len_local"
                else (("fn", "local") if family == "tuple_index_local" else ("fn",))
            )
        }
        second_names = {
            variant[key]
            for family in ("tuple_len_local", "tuple_index", "tuple_index_local")
            for variant in second[family]
            for key in (
                ("local",) if family == "tuple_len_local"
                else (("fn", "local") if family == "tuple_index_local" else ("fn",))
            )
        }
        self.assertFalse(first_names & second_names)

    def test_coding_basics_epochs_generate_cpp_loop_iteration_counts(self) -> None:
        first = generate_coding_basics.random_variants(101, 12)
        second = generate_coding_basics.random_variants(102, 12)
        for generated in (first, second):
            for family in ("cpp_loop", "cpp_loop_local"):
                variants = generated[family]
                self.assertEqual(len(variants), 12)
                self.assertEqual(
                    {variant["start"] for variant in variants},
                    {-1, 0, 1, 2, 3},
                )
                self.assertEqual(
                    {variant["call_count"] for variant in variants},
                    {0, 1, 2, 3},
                )
                for variant in variants:
                    start = variant["start"]
                    limit = variant["limit"]
                    index_var = variant["index_var"]
                    self.assertGreater(limit, start)
                    self.assertEqual(variant["answer"], str(limit - start))
                    self.assertEqual(
                        variant["expression"],
                        f"len(range({variant['start_literal']}, {variant['limit_literal']}))",
                    )
                    self.assertTrue(variant["question"].startswith(
                        "In C++, how many iterations does this loop have: "
                    ))
                    self.assertTrue(variant["question"].endswith(
                        " Reply with just the number."
                    ))
                    self.assertIn(
                        f"for (int {index_var} = {variant['start_literal']};",
                        variant["question"],
                    )
                    function_names = variant["function_names"]
                    self.assertEqual(len(function_names), variant["call_count"])
                    for name in function_names:
                        self.assertIn(
                            f"{name}({index_var});", variant["question"],
                        )
                    if variant["call_count"] == 0:
                        self.assertIn("{ }", variant["question"])
            for variant in generated["cpp_loop"]:
                self.assertIsNone(variant["limit_local"])
                self.assertIn(
                    f"{variant['index_var']} < {variant['limit_literal']};",
                    variant["question"],
                )
            for variant in generated["cpp_loop_local"]:
                limit_local = variant["limit_local"]
                self.assertIsNotNone(limit_local)
                self.assertIn(
                    f"int {limit_local} = {variant['limit_literal']};",
                    variant["question"],
                )
                self.assertIn(
                    f"{variant['index_var']} < {limit_local};",
                    variant["question"],
                )
        first_names = {
            name
            for family in ("cpp_loop", "cpp_loop_local")
            for variant in first[family]
            for name in (
                variant["index_var"],
                *variant["function_names"],
                *([variant["limit_local"]] if variant["limit_local"] else []),
            )
        }
        second_names = {
            name
            for family in ("cpp_loop", "cpp_loop_local")
            for variant in second[family]
            for name in (
                variant["index_var"],
                *variant["function_names"],
                *([variant["limit_local"]] if variant["limit_local"] else []),
            )
        }
        self.assertFalse(first_names & second_names)

    def test_coding_basics_epochs_generate_cpp_vector_size_and_indexing(self) -> None:
        first = generate_coding_basics.random_variants(101, 12)
        second = generate_coding_basics.random_variants(102, 12)
        for generated in (first, second):
            size_variants = generated["cpp_vector_size"]
            self.assertEqual(
                [len(variant["values"]) for variant in size_variants[:7]],
                list(range(7)),
            )
            for variant in size_variants:
                self.assertEqual(variant["answer"], str(len(variant["values"])))
                self.assertIn(
                    f"std::vector<int> {variant['local']} = {variant['initializer']};",
                    variant["question"],
                )
                self.assertIn(
                    f"{variant['local']}.size()", variant["question"],
                )
            for variant in generated["cpp_vector_index"]:
                self.assertLess(variant["index"], len(variant["values"]))
                self.assertEqual(
                    variant["answer"], str(variant["values"][variant["index"]]),
                )
                self.assertIn(
                    f"std::vector<int> {variant['local']} = {variant['initializer']};",
                    variant["question"],
                )
                self.assertIn(
                    f"return {variant['local']}[{variant['index_literal']}];",
                    variant["question"],
                )
        for family in ("cpp_vector_size", "cpp_vector_index"):
            self.assertNotEqual(
                [variant["values"] for variant in first[family]],
                [variant["values"] for variant in second[family]],
            )
        first_names = {
            variant[key]
            for family in ("cpp_vector_size", "cpp_vector_index")
            for variant in first[family]
            for key in ("fn", "local")
        }
        second_names = {
            variant[key]
            for family in ("cpp_vector_size", "cpp_vector_index")
            for variant in second[family]
            for key in ("fn", "local")
        }
        self.assertFalse(first_names & second_names)

    def test_coding_basics_generates_encoded_numbers_and_string_indexing(self) -> None:
        first = generate_coding_basics.random_variants(101, 12)
        second = generate_coding_basics.random_variants(102, 12)
        self.assertEqual(
            {variant["encoding"] for variant in first["index"]},
            {"decimal", "hex", "octal", "binary"},
        )
        self.assertEqual(
            {variant["encoding"] for variant in first["cpp_loop"]},
            {"decimal", "hex", "binary"},
        )
        for family in ("string_index", "string_index_local"):
            variants = first[family]
            self.assertEqual(len(variants), 12)
            self.assertEqual(len({variant["text"] for variant in variants}), 12)
            for variant in variants:
                self.assertEqual(variant["answer"], variant["text"][variant["index"]])
                self.assertIn(variant["text_literal"], variant["question"])
                self.assertIn(variant["index_literal"], variant["question"])
                result = run_workspace_tool(
                    "calculate",
                    {"expression": variant["expression"]},
                    ROOT,
                )
                self.assertEqual(result.return_code, 0)
                self.assertEqual(result.stdout.strip(), variant["answer"])
        self.assertTrue(all(
            f"{variant['local']} = {variant['text_literal']}" in variant["question"]
            for variant in first["string_index_local"]
        ))
        self.assertFalse(
            {variant["local"] for variant in first["string_index_local"]}
            & {variant["local"] for variant in second["string_index_local"]}
        )
        self.assertFalse(
            {variant["text"] for variant in first["string_index"]}
            & {variant["text"] for variant in second["string_index"]}
        )

    def test_static_coding_basics_numeric_examples_use_calculator_calls(self) -> None:
        path = ROOT / "curriculum_qa" / "coding_basics.jsonl"
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        tool_records = [record for record in records if record["answer"].startswith("<tool>")]
        self.assertTrue(tool_records)
        for record in tool_records:
            call = parse_tool_call(record["answer"])
            self.assertEqual(call.name, "calculate")
            result = run_workspace_tool(call.name, call.arguments, ROOT)
            self.assertEqual(result.return_code, 0)
            self.assertRegex(result.stdout.strip(), r"^-?[0-9]+$")

    def test_dynamic_programming_curriculum_has_fibonacci_and_eight_variations(self) -> None:
        path = ROOT / "curriculum_qa" / "coding_dynamic_programming.jsonl"
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(records), 10)
        self.assertIn("def fibonacci_recursive(n):", records[0]["answer"])
        self.assertIn("fibonacci_recursive(n - 1)", records[0]["answer"])
        self.assertIn("def fibonacci_iterative(n):", records[1]["answer"])
        self.assertNotIn("fibonacci_iterative(", records[1]["answer"].splitlines()[-1])
        self.assertEqual(len(records[2:]), 8)
        self.assertTrue(_qa_training_groups([path]))

    def test_training_saves_checkpoint_and_validation_diagnostics(self) -> None:
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pt"
            omitted_log = Path(directory) / "omitted.log"
            qa_examples = Path(directory) / "qa.jsonl"
            qa_examples.write_text(
                '{"context":[],"question":"What is 2 + 3?","answer":"5","epoch":-1,"output_type":"prose"}\n'
                '{"context":[],"question":"What is 1 + 4?","answer":"5","epoch":-1,"output_type":"prose"}\n'
                '{"context":[],"question":"What is 3 + 3?","answer":"6","epoch":-1,"output_type":"prose"}\n'
                '{"context":[],"question":"What is 2 + 4?","answer":"6","epoch":-1,"output_type":"prose"}\n',
                encoding="utf-8",
            )
            config = Path(directory) / "train.json"
            settings = {
                "device": "cpu",
                "precision": "float32",
                "skip_unparseable": True,
                "output": str(checkpoint),
                "omitted_log": str(omitted_log),
                "hidden_dim": 16,
                "layers": 2,
                "data": [{
                    "path": str(qa_examples), "priority": 0,
                    "split": "random", "grammar": "general",
                }],
            }
            config.write_text(json.dumps(settings), encoding="utf-8")
            command = [
                sys.executable,
                str(ROOT / "train.py"),
                "--config",
                str(config),
                "--epochs",
                "1",
            ]

            completed = subprocess.run(
                command,
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
            )

            diagnostics = checkpoint.with_name("model.diagnostics.json")
            self.assertTrue(checkpoint.is_file())
            self.assertTrue(diagnostics.is_file())
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.assertIsInstance(payload["bpe_merges"], list)
            self.assertTrue(all(f"{ANSWER_TOKEN_PREFIX}{byte}" in payload["vocabulary"] for byte in range(256)))
            inference = subprocess.run(
                [sys.executable, str(ROOT / "cli.py"), str(checkpoint),
                 "--question", "What is 2 + 3?"],
                cwd=ROOT, capture_output=True, text=True, timeout=120, check=False,
            )
            if inference.returncode:
                self.assertRegex(
                    inference.stderr, r"Could not answer question: .+",
                )
            plateau = checkpoint.with_suffix(".plateau.json")
            self.assertFalse(plateau.exists())
            metrics = checkpoint.with_suffix(".metrics.csv")
            with metrics.open(encoding="utf-8", newline="") as stream:
                [epoch] = csv.DictReader(stream)
            self.assertEqual(epoch["epoch"], "1")
            self.assertEqual(epoch["parser_warnings"], "0")
            self.assertEqual(epoch["tree_sitter_fallbacks"], "0")
            self.assertEqual(epoch["parse_timeout_warnings"], "0")
            for split in ("train", "validation"):
                self.assertGreater(int(epoch[f"{split}_qa_targets"]), 0)
                self.assertEqual(float(epoch[f"{split}_loss"]), float(epoch[f"{split}_qa_loss"]))
            self.assertAlmostEqual(
                float(epoch["train_perplexity"]), math.exp(float(epoch["train_loss"])),
            )
            self.assertAlmostEqual(
                float(epoch["validation_perplexity"]), math.exp(float(epoch["validation_loss"])),
            )
            plot = metrics.with_suffix(".png")
            model_config = checkpoint.with_suffix(".config.json")
            saved_config = json.loads(model_config.read_text(encoding="utf-8"))
            self.assertEqual(saved_config, {**payload["config"], "metrics": metrics.name})
            subprocess.run(
                [sys.executable, str(ROOT / "visualize.py"), str(model_config), "--output", str(plot)],
                check=True, capture_output=True, text=True,
            )
            self.assertEqual(plot.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            report = json.loads(diagnostics.read_text(encoding="utf-8"))
            self.assertEqual(report["best_epoch"], 1)
            self.assertEqual(
                report["validation_accuracy"], float(epoch["validation_qa_accuracy"]),
            )
            self.assertIn("by_parent_rule", report)
            self.assertIn("by_relation", report)
            self.assertEqual(report["parser_warnings"], [])
            self.assertEqual(
                set(report["latest_validation"]["by_target_category"]), {"answer"},
            )
            self.assertEqual(report["latest_validation"]["epoch"], 1)
            workload = report["latest_validation"]["by_workload"]["qa"]
            self.assertEqual(workload["targets"], int(epoch["validation_qa_targets"]))
            self.assertEqual(workload["accuracy"], float(epoch["validation_qa_accuracy"]))
            self.assertEqual(
                set(report["latest_validation"]["by_target_vocabulary"]), {"in_vocabulary"},
            )
            self.assertIn("best checkpoint", completed.stdout)
            self.assertIn(
                "Loaded 4 QA groups",
                completed.stderr,
            )
            self.assertEqual(omitted_log.read_text(encoding="utf-8"), "")
            checked = subprocess.run(
                [*command, "--check-data"], cwd=ROOT, check=True, capture_output=True, text=True,
            )
            self.assertEqual(checked.stdout.strip(), "4")

            config.write_text(json.dumps({**settings, "patience": 1}), encoding="utf-8")
            plateau_run = subprocess.run(
                [*command, "--epochs", "2", "--min-improvement", "0.99"],
                cwd=ROOT, check=True, capture_output=True, text=True,
            )
            plateau_report = json.loads(plateau.read_text(encoding="utf-8"))
            self.assertIn("plateau report:", plateau_run.stdout)
            self.assertEqual(plateau_report["epoch"], 2)
            self.assertEqual(plateau_report["best_epoch"], 1)
            rules = plateau_report["highest_loss_rules"]
            losses = [rule["mean_loss"] for rule in rules]
            self.assertTrue(losses)
            self.assertEqual(losses, sorted(losses, reverse=True))
            self.assertTrue(all(rule["count"] > 0 for rule in rules))

            qa_examples.write_text(
                qa_examples.read_text(encoding="utf-8")
                + '{"context":[],"question":"Broken?","answer":"@@@ %%%","epoch":-1,"output_type":"prose"}\n',
                encoding="utf-8",
            )
            rejected = subprocess.run(
                [*command, "--check-data"], cwd=ROOT, capture_output=True, text=True,
                check=False,
            )
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn(f"{qa_examples}:5: answer: no prose grammar matched", rejected.stderr)


class CheckpointSelectionTests(unittest.TestCase):
    def test_higher_accuracy_wins_even_when_loss_rises(self) -> None:
        # The failure mode that discarded 9 of 11 correct tool routes: the
        # epoch-5 checkpoint had lower loss than epoch 20, but far worse accuracy.
        self.assertTrue(
            _checkpoint_improved(
                best_epoch=5, best_validation_accuracy=0.44, best_validation_loss=0.442,
                validation_accuracy=0.94, validation_loss=0.492, min_improvement=0.005,
            )
        )

    def test_equal_accuracy_improves_only_on_loss(self) -> None:
        common = {
            "best_epoch": 5, "best_validation_accuracy": 0.90, "best_validation_loss": 0.50,
            "validation_accuracy": 0.90, "min_improvement": 0.005,
        }
        self.assertTrue(_checkpoint_improved(**common, validation_loss=0.49))
        self.assertFalse(_checkpoint_improved(**common, validation_loss=0.50))

    def test_accuracy_below_the_first_epoch_is_rejected(self) -> None:
        self.assertFalse(
            _checkpoint_improved(
                best_epoch=5, best_validation_accuracy=0.90, best_validation_loss=0.50,
                validation_accuracy=0.89, validation_loss=0.30, min_improvement=0.005,
            )
        )

    def test_first_epoch_with_finite_metrics_is_saved(self) -> None:
        self.assertTrue(
            _checkpoint_improved(
                best_epoch=0, best_validation_accuracy=-1.0, best_validation_loss=float("inf"),
                validation_accuracy=0.0, validation_loss=1.5, min_improvement=0.005,
            )
        )

    def test_nonfinite_validation_is_never_saved(self) -> None:
        for best_epoch in (0, 5):
            common = {
                "best_epoch": best_epoch, "best_validation_accuracy": 0.90,
                "best_validation_loss": 0.50, "min_improvement": 0.005,
            }
            self.assertFalse(
                _checkpoint_improved(**common, validation_accuracy=0.95, validation_loss=float("nan"))
            )
            self.assertFalse(
                _checkpoint_improved(**common, validation_accuracy=float("nan"), validation_loss=0.10)
            )
            self.assertFalse(
                _checkpoint_improved(**common, validation_accuracy=0.95, validation_loss=float("inf"))
            )

    def test_training_loss_improves_only_beyond_min_improvement(self) -> None:
        self.assertTrue(_training_improved(float("inf"), 2.0, 0.005))
        self.assertTrue(_training_improved(1.0, 0.99, 0.005))
        self.assertFalse(_training_improved(1.0, 0.995, 0.005))
        self.assertFalse(_training_improved(1.0, 1.0, 0.005))

    def test_stale_epochs_reset_when_either_metric_improves(self) -> None:
        self.assertEqual(_next_stale_epochs(2, True, False), 0)
        self.assertEqual(_next_stale_epochs(2, False, True), 0)
        self.assertEqual(_next_stale_epochs(2, False, False), 3)

    def test_early_stopping_waits_for_final_curriculum_stage(self) -> None:
        priorities = (100, 0)
        self.assertFalse(_can_early_stop(0, priorities))
        self.assertTrue(_can_early_stop(1, priorities))


class NonfiniteStreakBreakerTests(unittest.TestCase):
    def test_finite_loss_resets_the_streak(self) -> None:
        breaker = NonfiniteStreakBreaker(3)
        breaker.record(False, epoch=1, batch=1)
        breaker.record(False, epoch=1, batch=2)
        breaker.record(True, epoch=1, batch=3)
        breaker.record(False, epoch=1, batch=4)
        self.assertEqual(breaker.streak, 1)

    def test_streak_at_the_limit_aborts_training(self) -> None:
        breaker = NonfiniteStreakBreaker(3)
        breaker.record(False, epoch=1, batch=1)
        breaker.record(False, epoch=1, batch=2)
        with self.assertRaises(RuntimeError) as context:
            breaker.record(False, epoch=2, batch=7)
        message = str(context.exception)
        self.assertIn("epoch=2 batch=7", message)
        self.assertIn("3 consecutive non-finite losses", message)

    def test_streak_below_the_limit_keeps_training(self) -> None:
        breaker = NonfiniteStreakBreaker(3)
        breaker.record(False, epoch=1, batch=1)
        breaker.record(False, epoch=1, batch=2)
        self.assertEqual(breaker.streak, 2)


class IntervalLossTests(unittest.TestCase):
    def test_interval_loss_covers_only_new_targets(self) -> None:
        loss = _interval_loss(
            {"qa": 30.0}, {"qa": 10.0},
            {"qa": 10.0}, {"qa": 5.0},
        )
        self.assertAlmostEqual(loss, 4.0)

    def test_interval_loss_is_none_without_new_targets(self) -> None:
        self.assertIsNone(
            _interval_loss({"qa": 10.0}, {"qa": 5.0}, {"qa": 10.0}, {"qa": 5.0})
        )


if __name__ == "__main__":
    unittest.main()
