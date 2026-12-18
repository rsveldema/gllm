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

import generate_tool_routing
import generate_prose_grounding
import generate_coding_algorithms
from gllm.bpe import ByteBPE
from gllm.logic_graph import LOGIC_RELATIONS
from gllm.physics_graph import PHYSICS_RELATIONS

from train import (
    ANSWER_END,
    ANSWER_HISTORY_RELATION,
    ANSWER_HISTORY_WIDTH,
    ANSWER_TOKEN_PREFIX,
    BYTE_TOKENIZER,
    CONTEXT_INPUT_RELATION,
    INPUT_RELATIONS,
    QUESTION_INPUT_RELATION,
    OUTPUT_TYPE_INPUT_RELATION,
    QUESTION_SYNTAX_RELATION,
    ROTARY_RELATIONS,
    TOOL_CONTENT_WEIGHT,
    TOOL_TEMPLATE_WEIGHT,
    _answer_target_metadata,
    _arguments,
    _candidate_loss,
    _checkpoint_improved,
    _qa_training_groups,
    _relocate_uncovered_random_validation_groups,
    _split_graphs,
    _move_batch,
    _generated_example_groups,
    EpochGenerator,
    _parse_qa_record,
    ParseValueError,
    requested_output_type,
    _qa_example_groups,
    _tensorize_graphs,
    _text_answer_graph,
    _validate_validation_answer_vocabulary,
    _qa_jsonl_record,
    RelationalGraphPredictor,
    UNKNOWN_LABEL,
    UNKNOWN_RELATION,
)


ROOT = Path(__file__).resolve().parents[1]


class TrainingScriptTests(unittest.TestCase):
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

    def test_initial_learning_rate_comes_from_config_unless_cli_overrides_it(self) -> None:
        cases = (
            (["train.py", "--check-data"], 0.001),
            ([
                "train.py", "--config", str(ROOT / "configs/train-focused-logic.json"),
                "--check-data",
            ], 0.0001),
            ([
                "train.py", "--config", str(ROOT / "configs/train-focused-logic.json"),
                "--learning-rate", "0.0002", "--check-data",
            ], 0.0002),
        )
        for arguments, expected in cases:
            with self.subTest(arguments=arguments), patch("sys.argv", arguments):
                self.assertEqual(_arguments().learning_rate, expected)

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

    def test_synthetic_tool_routing_corpus_is_reproducible_and_self_contained(self) -> None:
        path = ROOT / "curriculum_qa" / "tool_routing_synthetic.jsonl"
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(records, generate_tool_routing.generate())

        answers = [json.loads(record["answer"][len("<tool>"):-len("</tool>")]) for record in records]
        rotating = [
            (record, answer) for record, answer in zip(records, answers)
            if record["epoch"] >= 0
        ]
        self.assertEqual(len(rotating) % 2, 0)
        swaps = 0
        for (original, left), (variant, right) in zip(rotating[::2], rotating[1::2]):
            self.assertEqual(original["epoch"], variant["epoch"])
            self.assertEqual(left["name"], right["name"])
            self.assertEqual(left["arguments"].keys(), right["arguments"].keys())
            changes = []
            for key, old in left["arguments"].items():
                new = right["arguments"][key]
                if isinstance(old, list):
                    self.assertEqual(len(old), len(new))
                    changes.extend((a, b) for a, b in zip(old, new) if a != b)
                elif old != new:
                    changes.append((old, new))
            if len(changes) == 2:
                self.assertEqual(changes[0], changes[1][::-1])
                self.assertIn(
                    generate_tool_routing.Generator.parameter_phrase(
                        right["arguments"]["args"],
                    ),
                    variant["question"],
                )
                swaps += 1
                continue
            self.assertEqual(len(changes), 1)
            old, new = changes[0]
            self.assertIn(str(old), original["question"])
            self.assertIn(str(new), variant["question"])
        self.assertGreater(swaps, 0)
        per_tool = Counter(answer["name"] for answer in answers)
        self.assertGreaterEqual(len(per_tool), 100)
        invented_counts = {
            name: count for name, count in per_tool.items()
            if name not in generate_tool_routing.BODIES
        }
        real_counts = {
            name: count for name, count in per_tool.items()
            if name in generate_tool_routing.BODIES
        }
        self.assertEqual(
            set(invented_counts.values()),
            {
                generate_tool_routing.ANCHOR_RECORDS_PER_INVENTED_TOOL
                + generate_tool_routing.EPOCHS * (
                    generate_tool_routing.RECORDS_PER_INVENTED_TOOL
                    - generate_tool_routing.ANCHOR_RECORDS_PER_INVENTED_TOOL
                )
            },
        )
        self.assertEqual(set(real_counts), set(generate_tool_routing.BODIES))
        self.assertTrue(all(
            record["epoch"] == -1
            for record, answer in zip(records, answers) if answer["name"] == "ulimit"
        ))
        self.assertLessEqual(
            max(real_counts.values()),
            generate_tool_routing.ANCHOR_RECORDS_PER_REAL_TOOL
            + generate_tool_routing.EPOCHS * (
                generate_tool_routing.RECORDS_PER_REAL_TOOL
                - generate_tool_routing.ANCHOR_RECORDS_PER_REAL_TOOL
            ),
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
            self.assertTrue(generate_tool_routing.MIN_PARAMETERS <= len(parameters) <= generate_tool_routing.MAX_PARAMETERS)
            for parameter in parameters:
                self.assertIn(parameter, record["question"])

        # Every invented tool the scorer asks about must be trained, and no
        # generated question may duplicate a scored one.
        scorer_source = (ROOT / "tests" / "score_checkpoint.py").read_text(encoding="utf-8")
        scored_invented = set(re.findall(r'id="invented-([a-z0-9-]+)"', scorer_source))
        self.assertTrue(scored_invented)
        self.assertTrue(scored_invented <= set(per_tool))
        self.assertFalse(any(record["question"] in scorer_source for record in records))

        argument_lists = Counter(
            (answer["name"], json.dumps(answer["arguments"], sort_keys=True))
            for answer in answers
            if answer["name"] not in generate_tool_routing.BODIES
        )
        for name in scored_invented:
            distinct = sum(tool == name for tool, _ in argument_lists)
            self.assertGreaterEqual(
                distinct,
                generate_tool_routing.EPOCHS * (
                    generate_tool_routing.RECORDS_PER_INVENTED_TOOL
                    - generate_tool_routing.ANCHOR_RECORDS_PER_INVENTED_TOOL
                ) + 1,
            )

    def test_coding_score_separates_reproduction_and_unseen_basics(self) -> None:
        scorer = [
            json.loads(line)
            for line in (ROOT / "tests" / "score_coding.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        manifest = json.loads(
            (ROOT / "configs" / "focused-learning.example.json").read_text(encoding="utf-8")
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

        self.assertEqual(len(scorer), 10)
        self.assertTrue(all(record.get("output_type") == "code" for record in scorer))
        self.assertTrue(all(
            (record["question"], record["answer"]) in training_pairs
            for record in scorer[:5]
        ))
        self.assertTrue(all(record["question"] not in curriculum_questions for record in scorer[5:]))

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
        for split, split_records in (
            ("train", train_records),
            ("validation", validation_records),
        ):
            path = ROOT / "curriculum_qa" / f"coding_algorithms_{split}.jsonl"
            committed = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(committed, split_records)
            self.assertTrue(_qa_training_groups([path]))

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
        expected_placeholders = {
            "binary_tree": {"node", "tree", "value", "left", "right", "insert", "search", "root"},
            "heap": {"cls", "items", "value", "push", "pop"},
            "bplus_tree": {"cls", "keys", "value", "insert", "search", "low", "high", "mid", "order"},
        }
        for family, placeholders in expected_placeholders.items():
            for variant in variants[family]:
                self.assertEqual(set(variant), placeholders)
        records = generate_coding_algorithms.random_records(101, 2)
        self.assertEqual(len(records), 40)
        self.assertEqual(records, generate_coding_algorithms.random_records(101, 2))
        self.assertNotEqual(records, generate_coding_algorithms.random_records(102, 2))
        self.assertTrue(all(record["output_type"] == "code" for record in records))
        self.assertTrue(all("$" not in record["question"] and "$" not in record["answer"] for record in records))

        groups = _generated_example_groups(
            EpochGenerator("coding_algorithms", 0, "general", 1), 1, 42,
        )
        self.assertEqual(len(groups), 20)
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

    def test_coding_config_regenerates_algorithm_names_each_epoch(self) -> None:
        config = json.loads(
            (ROOT / "configs" / "train-focused-coding.json").read_text(encoding="utf-8")
        )
        self.assertEqual(config["epoch_generators"], [{
            "name": "coding_algorithms",
            "priority": 0,
            "grammar": "general",
            "variants": 2,
        }])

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
                cwd=ROOT, capture_output=True, text=True, timeout=120,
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
            subprocess.run(
                [sys.executable, str(ROOT / "visualize.py"), str(metrics), "--output", str(plot)],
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
        common = dict(
            best_epoch=5, best_validation_accuracy=0.90, best_validation_loss=0.50,
            validation_accuracy=0.90, min_improvement=0.005,
        )
        self.assertTrue(_checkpoint_improved(**common, validation_loss=0.49))
        self.assertFalse(_checkpoint_improved(**common, validation_loss=0.50))

    def test_accuracy_below_the_first_epoch_is_rejected(self) -> None:
        self.assertFalse(
            _checkpoint_improved(
                best_epoch=5, best_validation_accuracy=0.90, best_validation_loss=0.50,
                validation_accuracy=0.89, validation_loss=0.30, min_improvement=0.005,
            )
        )

    def test_first_epoch_is_always_saved(self) -> None:
        self.assertTrue(
            _checkpoint_improved(
                best_epoch=0, best_validation_accuracy=-1.0, best_validation_loss=float("inf"),
                validation_accuracy=0.0, validation_loss=float("inf"), min_improvement=0.005,
            )
        )


if __name__ == "__main__":
    unittest.main()
