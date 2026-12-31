import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch

import cli
from cli import NextWordPredictor, main
from gllm.completion_syntax import syntax_trees
from gllm.cpp_recovery import recover_cpp_tree
from gllm.parse_warnings import take_parser_warnings
from gllm.parser import ParseError
from gllm.tool_call import ToolReply
from gllm.tree_sitter_recovery import recover_source_tree
from train import (
    ANSWER_END,
    ANSWER_TOKEN_PREFIX,
    BYTE_TOKENIZER,
    INPUT_RELATIONS,
    MASK_LABEL,
    UNKNOWN_LABEL,
    UNKNOWN_RELATION,
    _qa_jsonl_record,
    _text_answer_graph,
    _validate_answer,
)
import pytest

pytestmark = pytest.mark.smoke


def fork_payload(context, question, output_type="prose"):
    return json.dumps({"context": context, "question": question, "output_type": output_type})


class AutoregressiveGenerationTests(unittest.TestCase):
    def test_strict_and_recovery_trees_share_code_relations(self) -> None:
        cases = (
            ("python", "def f(x):\n    if x:\n        return g(x + 2)\n", recover_source_tree),
            ("cpp", "int f(int x) { if (x) { return g(x + 2); } return 0; }",
             lambda source, **kw: recover_cpp_tree(source, None, **kw)),
        )

        def relations(tree):
            return {(edge.name, edge.source_text, edge.target_text)
                    for node in tree.iter_subtrees() for edge in getattr(node.meta, "relations", ())}

        for language, source, recover in cases:
            with self.subTest(language=language):
                (strict,) = syntax_trees(source, language=language)
                expected = relations(strict)
                self.assertEqual(relations(recover(source, language=language)), expected)
                self.assertTrue({"calls", "controls", "operand", "has_body"} <= {name for name, *_ in expected})

    def test_interactive_help_lists_commands_without_calling_model(self) -> None:
        with (
            patch("sys.argv", ["cli.py", "checkpoint.pt"]),
            patch("builtins.input", side_effect=["/help", "/?", "/quit"]),
            patch("sys.stdout", new_callable=io.StringIO) as stdout,
            patch("cli.NextWordPredictor") as predictor_class,
        ):
            main()

        for command in ("/help, /?", "/quit"):
            self.assertEqual(stdout.getvalue().count(command), 2)
        predictor_class.return_value.answer.assert_not_called()

    def test_interactive_git_status_uses_workspace_tool(self) -> None:
        predictor = NextWordPredictor.__new__(NextWordPredictor)
        with tempfile.TemporaryDirectory() as temporary:
            whitelist = Path(temporary) / "whitelist.json"
            whitelist.write_text('["git"]\n', encoding="utf-8")
            with (
                patch("sys.argv", ["cli.py", "checkpoint.pt"]),
                patch("builtins.input", side_effect=["git status", "/quit"]),
                patch("sys.stdout", new_callable=io.StringIO) as stdout,
                patch("cli.TOOL_WHITELIST_PATH", whitelist),
                patch("cli.NextWordPredictor", return_value=predictor),
                patch("cli.run_workspace_tool", return_value=ToolReply("working tree clean", "", 0)) as run,
                patch.object(predictor, "_generate_completion", side_effect=[
                    'I can check. <tool>{"name":"git","arguments":{"args":["status"]}}</tool>',
                    "The working tree is clean.",
                ]) as complete,
            ):
                main()

        self.assertEqual(stdout.getvalue(), "The working tree is clean.\n")
        self.assertEqual(run.call_args.args[:2], ("git", {"args": ["status"]}))
        self.assertEqual(complete.call_args_list[0].args[:3], ([], "git status", ""))
        self.assertEqual(complete.call_args_list[-1].args[:3], (
            [
                {"type": "tool_reply",
                 "text": "<reply><stdout>working tree clean</stdout><stderr></stderr><code>0</code></reply>"},
            ],
            "git status",
            "",
        ))

    @pytest.mark.math
    def test_arithmetic_question_uses_model_generation(self) -> None:
        predictor = NextWordPredictor.__new__(NextWordPredictor)
        with patch.object(predictor, "_generate_completion", return_value="5") as complete:
            self.assertEqual(predictor.answer("What is 2 plus 3?"), "5")
        self.assertEqual(complete.call_args.args[:3], ([], "What is 2 plus 3?", ""))

    @pytest.mark.math
    def test_calculator_reply_is_the_answer_without_a_second_model_pass(self) -> None:
        predictor = NextWordPredictor.__new__(NextWordPredictor)
        request = '<tool>{"name":"calculate","arguments":{"expression":"34 + 56"}}</tool>'
        with patch.object(predictor, "_generate_completion", return_value=request) as complete:
            self.assertEqual(predictor.answer("What is 34 + 56?"), "90")
        complete.assert_called_once()

    @pytest.mark.math
    def test_failed_calculator_reply_still_goes_back_to_the_model(self) -> None:
        predictor = NextWordPredictor.__new__(NextWordPredictor)
        request = '<tool>{"name":"calculate","arguments":{"expression":"34 +"}}</tool>'
        with (
            patch.object(predictor, "_generate_completion", side_effect=[request, "That is not an expression."]),
            patch("cli.run_workspace_tool", return_value=ToolReply("", "invalid expression", 1)),
        ):
            self.assertEqual(predictor.answer("What is 34 +?"), "That is not an expression.")

    def test_executed_tool_call_is_replaced_by_its_result_in_context(self) -> None:
        predictor = NextWordPredictor.__new__(NextWordPredictor)
        history = [{"type": "exchange", "question": "Earlier?", "answer": "Yes."}]
        request = '<tool>{"name":"git","arguments":{"args":["status"]}}</tool>'
        reply = "<reply><stdout>clean</stdout><stderr></stderr><code>0</code></reply>"
        with (
            patch.object(predictor, "_generate_completion", side_effect=[request, "Clean."]) as complete,
            patch("cli.run_workspace_tool", return_value=ToolReply("clean", "", 0)),
        ):
            policy = Mock()
            policy.authorize.return_value = True
            self.assertEqual(predictor.answer("Status?", history=history, policy=policy), "Clean.")

        self.assertEqual(history, [{"type": "exchange", "question": "Earlier?", "answer": "Yes."}])
        self.assertEqual(complete.call_args_list[-1].args[0], [
            history[0], {"type": "tool_reply", "text": reply},
        ])

    def test_unapproved_tool_request_is_returned_without_running(self) -> None:
        predictor = NextWordPredictor.__new__(NextWordPredictor)
        request = '<tool>{"name":"zip","arguments":{"args":["-r","backup.zip","reports"]}}</tool>'
        with (
            patch.object(predictor, "_generate_completion", return_value=request),
            patch("cli.run_workspace_tool") as run,
        ):
            self.assertEqual(
                predictor.answer("Zip the reports directory.", policy=cli.ToolPolicy(execute=False)),
                request,
            )
        run.assert_not_called()

    def test_allowed_tool_request_is_added_to_the_whitelist(self) -> None:
        predictor = NextWordPredictor.__new__(NextWordPredictor)
        request = '<tool>{"name":"zip","arguments":{"args":["-r","backup.zip","reports"]}}</tool>'
        with tempfile.TemporaryDirectory() as temporary:
            whitelist = Path(temporary) / "whitelist.json"
            policy = cli.ToolPolicy(whitelist_path=whitelist, prompt=lambda name, arguments: True)
            with (
                patch.object(predictor, "_generate_completion", side_effect=[request, "Zipped."]),
                patch("cli.run_workspace_tool", return_value=ToolReply("added 1 file", "", 0)) as run,
            ):
                self.assertEqual(predictor.answer("Zip the reports directory.", policy=policy), "Zipped.")
            self.assertEqual(json.loads(whitelist.read_text(encoding="utf-8")), ["zip"])
        run.assert_called_once_with("zip", {"args": ["-r", "backup.zip", "reports"]}, Path(__file__).resolve().parents[1])

    def test_refused_tool_request_is_added_to_the_denylist(self) -> None:
        predictor = NextWordPredictor.__new__(NextWordPredictor)
        request = '<tool>{"name":"rm","arguments":{"args":["-rf","build"]}}</tool>'
        with tempfile.TemporaryDirectory() as temporary:
            whitelist = Path(temporary) / "whitelist.json"
            denylist = Path(temporary) / "denylist.json"
            policy = cli.ToolPolicy(
                whitelist_path=whitelist,
                denylist_path=denylist,
                denied=(),
                prompt=lambda name, arguments: False,
            )
            with (
                patch.object(predictor, "_generate_completion", return_value=request),
                patch("cli.run_workspace_tool") as run,
            ):
                self.assertEqual(predictor.answer("Delete the build directory.", policy=policy), request)
            self.assertFalse(whitelist.exists())
            self.assertEqual(json.loads(denylist.read_text(encoding="utf-8")), [["rm", "-rf", "build"]])
        run.assert_not_called()

    def test_denied_command_is_not_asked_about_again(self) -> None:
        predictor = NextWordPredictor.__new__(NextWordPredictor)
        request = '<tool>{"name":"rm","arguments":{"args":["-rf","build"]}}</tool>'
        with tempfile.TemporaryDirectory() as temporary:
            denylist = Path(temporary) / "denylist.json"
            denylist.write_text('[["rm", "-rf"]]\n', encoding="utf-8")
            policy = cli.ToolPolicy(
                whitelist_path=Path(temporary) / "whitelist.json",
                denylist_path=denylist,
                denied=(),
                prompt=lambda name, arguments: self.fail("asked"),
            )
            with (
                patch.object(predictor, "_generate_completion", return_value=request),
                patch("cli.run_workspace_tool") as run,
            ):
                self.assertEqual(predictor.answer("Delete the build directory.", policy=policy), request)
        run.assert_not_called()

    def test_built_in_denied_commands_are_never_run(self) -> None:
        requests = {
            "git restore": '<tool>{"name":"git","arguments":{"args":["restore","src/app.py"]}}</tool>',
            "rm -rf": '<tool>{"name":"rm","arguments":{"args":["-rf","build"]}}</tool>',
        }
        with tempfile.TemporaryDirectory() as temporary:
            whitelist = Path(temporary) / "whitelist.json"
            whitelist.write_text('["git", "rm"]\n', encoding="utf-8")
            denylist = Path(temporary) / "denylist.json"
            policy = cli.ToolPolicy(
                whitelist_path=whitelist,
                denylist_path=denylist,
                prompt=lambda name, arguments: self.fail("asked"),
            )
            for question, request in requests.items():
                predictor = NextWordPredictor.__new__(NextWordPredictor)
                with (
                    patch.object(predictor, "_generate_completion", return_value=request),
                    patch("cli.run_workspace_tool") as run,
                ):
                    self.assertEqual(predictor.answer(question, policy=policy), request)
                run.assert_not_called()
            self.assertFalse(denylist.exists())

    def test_denylist_entries_are_prefix_matched(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            policy = cli.ToolPolicy(
                whitelist_path=Path(temporary) / "whitelist.json",
                denylist_path=Path(temporary) / "denylist.json",
                prompt=lambda name, arguments: self.fail("asked"),
            )
            policy.whitelist.update({"git", "rm"})
            cases = (
                # The denied vector is a prefix of the request.
                (("rm", {"args": ["-rf", "abc"]}), False),
                (("rm", {"args": ["-rf", "build", "dist"]}), False),
                (("rm", {"args": ["-rf"]}), False),
                (("git", {"args": ["restore", "src/app.py"]}), False),
                (("git", {"args": ["restore", "--staged", "src/app.py"]}), False),
                # A denied vector must match whole arguments from the start.
                (("rm", {"args": ["abc"]}), True),
                (("rm", {"args": ["-fr", "abc"]}), True),
                (("rm", {"args": ["--recursive", "--force", "abc"]}), True),
                (("git", {"args": ["restore", "--help"]}), False),
                (("git", {"args": ["status"]}), True),
            )
            for (name, arguments), expected in cases:
                with self.subTest(name=name, **arguments):
                    self.assertEqual(policy.authorize(name, arguments), expected)

    def test_other_commands_of_a_denied_program_still_run(self) -> None:

        predictor = NextWordPredictor.__new__(NextWordPredictor)
        request = '<tool>{"name":"git","arguments":{"args":["status", "--short"]}}</tool>'
        with tempfile.TemporaryDirectory() as temporary:
            whitelist = Path(temporary) / "whitelist.json"
            whitelist.write_text('["git"]\n', encoding="utf-8")
            policy = cli.ToolPolicy(
                whitelist_path=whitelist,
                denylist_path=Path(temporary) / "denylist.json",
                prompt=lambda name, arguments: self.fail("asked"),
            )
            with (
                patch.object(predictor, "_generate_completion", side_effect=[request, "Clean."]),
                patch("cli.run_workspace_tool", return_value=ToolReply("", "", 0)) as run,
            ):
                self.assertEqual(predictor.answer("Is the tree clean?", policy=policy), "Clean.")
        run.assert_called_once_with("git", {"args": ["status", "--short"]}, Path(__file__).resolve().parents[1])

    def test_whitelisted_command_runs_without_asking(self) -> None:
        predictor = NextWordPredictor.__new__(NextWordPredictor)
        request = '<tool>{"name":"zip","arguments":{"args":["-r","backup.zip","reports"]}}</tool>'
        with tempfile.TemporaryDirectory() as temporary:
            whitelist = Path(temporary) / "whitelist.json"
            whitelist.write_text('["zip"]\n', encoding="utf-8")
            policy = cli.ToolPolicy(whitelist_path=whitelist, prompt=lambda name, arguments: self.fail("asked"))
            with (
                patch.object(predictor, "_generate_completion", side_effect=[request, "Zipped."]),
                patch("cli.run_workspace_tool", return_value=ToolReply("added 1 file", "", 0)),
            ):
                self.assertEqual(predictor.answer("Zip the reports directory.", policy=policy), "Zipped.")

    def test_invalid_whitelist_file_is_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            for contents in ("not json", '{"zip": true}', '["zip", 5]'):
                whitelist = Path(temporary) / "whitelist.json"
                whitelist.write_text(contents, encoding="utf-8")
                with patch("sys.stderr", new_callable=io.StringIO) as stderr:
                    self.assertEqual(cli.ToolPolicy(whitelist_path=whitelist).whitelist, set())
                self.assertIn("whitelist", stderr.getvalue())

    def test_invalid_denylist_file_is_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            for contents in ("not json", '["rm -rf"]', '[["rm", ""]]'):
                denylist = Path(temporary) / "denylist.json"
                denylist.write_text(contents, encoding="utf-8")
                with patch("sys.stderr", new_callable=io.StringIO) as stderr:
                    policy = cli.ToolPolicy(denylist_path=denylist)
                    self.assertEqual(policy.denylist, set())
                    self.assertEqual(policy.denied, set(cli.DENIED_COMMANDS))
                self.assertIn("denylist", stderr.getvalue())

    def test_join_drains_fork_stack_and_preserves_plan_order(self) -> None:
        predictor = NextWordPredictor.__new__(NextWordPredictor)
        processed = []

        def complete(context, question, prefix, limit, *, output_type):
            if question == "Is X or Y true?":
                if not context:
                    return (
                        f"<fork>{fork_payload([], 'Check X.', 'logic')}</fork>."
                        f"<fork>{fork_payload([], 'Check Y.', 'code')}</fork><join>"
                    )
                self.assertEqual(set(processed), {"Check X.", "Check Y."})
                self.assertEqual(context, [
                    {"type": "exchange", "question": "Check X.", "answer": "X is true."},
                    {"type": "exchange", "question": "Check Y.", "answer": "Y is false."},
                ])
                return "X is true and Y is false."
            self.assertEqual(context, [])
            self.assertEqual(output_type, {"Check X.": "logic", "Check Y.": "code"}[question])
            processed.append(question)
            return {"Check X.": "X is true.", "Check Y.": "Y is false."}[question]

        with patch.object(predictor, "_generate_completion", side_effect=complete):
            self.assertEqual(predictor.answer("Is X or Y true?"), "X is true and Y is false.")

    def test_nested_fork_joins_before_resuming_parent_stack(self) -> None:
        predictor = NextWordPredictor.__new__(NextWordPredictor)
        extra_context = [{"type": "text", "text": "Z is given as true."}]
        calls = []

        def generate(context, question, prefix, limit, *, output_type):
            calls.append((list(context), question))
            if question == "Check both.":
                if context:
                    return "Only Y is true."
                return (
                    f"<fork>{fork_payload([], 'Check X.')}</fork>"
                    f"<fork>{fork_payload([], 'Check Y.', 'logic')}</fork><join>"
                )
            if question == "Check X.":
                return "X is false."
            if question == "Check Y.":
                self.assertEqual(output_type, "logic")
                if context:
                    return "Y is true."
                return f"<fork>{fork_payload(extra_context, 'Check Z.', 'code')}</fork><join>"
            if question == "Check Z.":
                self.assertEqual(output_type, "code")
                return "Z is true."
            self.fail(question)

        with patch.object(predictor, "_generate_completion", side_effect=generate):
            self.assertEqual(predictor.answer("Check both."), "Only Y is true.")
        y_join = next(context for context, question in calls if question == "Check Y." and context)
        self.assertEqual([entry["question"] for entry in y_join], ["Check Z."])
        self.assertIn((extra_context, "Check Z."), calls)
        parent_join = next(context for context, question in calls if question == "Check both." and context)
        self.assertEqual([entry["question"] for entry in parent_join], ["Check X.", "Check Y."])

    def test_fork_requires_exactly_the_three_request_fields(self) -> None:
        self.assertEqual(cli._fork_questions(f"<fork>{fork_payload([], 'Check X.', 'logic')}</fork><join>"),
                         [([], "Check X.", "logic")])
        for body in ("Check X.", _qa_jsonl_record([], "Check X.", ""),
                     json.dumps({"context": [], "question": "Check X."}),
                     fork_payload([], "Check X.", "invalid")):
            with self.subTest(body=body), self.assertRaises(ValueError):
                cli._fork_questions(f"<fork>{body}</fork><join>")
        _validate_answer("Check both.", f"<fork>{fork_payload([], 'Check X.')}</fork><join>")
        with self.assertRaisesRegex(ValueError, "fork requests require exactly"):
            _validate_answer("Check both.", f"<fork>{_qa_jsonl_record([], 'Check X.', '')}</fork><join>")

    def test_fork_workers_fetch_separate_evidence_before_joining(self) -> None:
        predictor = NextWordPredictor.__new__(NextWordPredictor)
        path = Path(__file__).resolve().parents[1] / "curriculum_qa/logic_fork_train.jsonl"
        rows = [
            row for row in map(json.loads, path.read_text(encoding="utf-8").splitlines())
            if row["context"][0]["text"].startswith("Use two independent mock evidence feeds.")
        ]
        def complete(context, question, prefix, limit, *, output_type):
            if question == rows[0]["question"]:
                row = rows[0] if len(context) == 1 else rows[5]
            elif question == rows[1]["question"]:
                row = rows[1] if len(context) == 1 else rows[2]
            elif question == rows[3]["question"]:
                row = rows[3] if len(context) == 1 else rows[4]
            else:
                self.fail(question)
            self.assertEqual(context, row["context"])
            self.assertEqual(output_type, row["output_type"])
            return row["answer"]

        def run_tool(name, arguments, workspace):
            url = arguments["args"][-1]
            return ToolReply(
                "archive=open" if url.endswith("/archive") else "ferry=cancelled", "", 0,
            )

        policy = cli.ToolPolicy()
        with (
            patch.object(predictor, "_generate_completion", side_effect=complete),
            patch.object(policy, "authorize", return_value=True) as authorize,
            patch("cli.run_workspace_tool", side_effect=run_tool) as run,
        ):
            result = predictor.answer(rows[0]["question"], rows[0]["context"][0]["text"],
                                      policy=policy, output_type=rows[0]["output_type"])
        self.assertEqual(result, rows[-1]["answer"])
        self.assertEqual(authorize.call_count, 2)
        self.assertEqual({call.args[1]["args"][-1] for call in run.call_args_list}, {
            "https://evidence.example.org/ferry", "https://evidence.example.org/archive",
        })

    def test_one_fork_and_parent_tool_implicitly_join(self) -> None:
        predictor = NextWordPredictor.__new__(NextWordPredictor)
        policy = cli.ToolPolicy()
        plan = (
            f"<fork>{fork_payload([], 'Check archive.')}</fork>"
            '<tool>{"name":"curl","arguments":{"args":["https://evidence.example.org/ferry"]}}</tool>'
        )
        reply = ToolReply("ferry=cancelled", "", 0)
        with (
            patch.object(predictor, "_generate_completion", side_effect=[plan, "Archive is open.", "Yes."]) as complete,
            patch.object(policy, "authorize", return_value=True),
            patch("cli.run_workspace_tool", return_value=reply) as run,
        ):
            self.assertEqual(predictor.answer("Check both.", policy=policy), "Yes.")
        run.assert_called_once()
        self.assertEqual(complete.call_args_list[1].args[:2], ([], "Check archive."))
        self.assertEqual(complete.call_args_list[2].args[0], [
            {"type": "exchange", "question": "Check archive.", "answer": "Archive is open."},
            {"type": "tool_reply", "text": reply.envelope()},
        ])

    def test_code_context_tree_sitter_fallback_emits_warning(self) -> None:
        syntax_trees.cache_clear()
        take_parser_warnings()
        try:
            with tempfile.TemporaryDirectory() as directory:
                log_path = Path(directory) / "parser_warnings.log"
                with (
                    patch("gllm.completion_syntax._cpp_parser") as cpp_parser,
                    patch.dict(os.environ, {"GLLM_PARSER_WARNING_LOG": str(log_path)}),
                ):
                    cpp_parser.return_value.parse.side_effect = ParseError("unsupported")
                    with self.assertWarnsRegex(UserWarning, "reverting to Tree-sitter"):
                        trees = syntax_trees("int x;", language="code")
                self.assertTrue(trees)
                [logged] = [
                    json.loads(line)
                    for line in log_path.read_text(encoding="utf-8").splitlines()
                ]
                self.assertEqual(logged["kind"], "tree_sitter_fallback")
                self.assertEqual(logged["language"], "cpp")
                self.assertIn("reverting to Tree-sitter", logged["message"])
                self.assertEqual(logged["text"], "int x;")
                [captured] = take_parser_warnings()
                self.assertEqual(captured["message"], logged["message"])
        finally:
            take_parser_warnings()
            syntax_trees.cache_clear()

    def test_incomplete_model_tool_call_is_rejected(self) -> None:
        predictor = NextWordPredictor.__new__(NextWordPredictor)
        with (
            patch.object(predictor, "_generate_completion", return_value="<tool>{}"),
            patch("cli.run_workspace_tool") as run,
            self.assertRaisesRegex(ValueError, "one complete tool call"),
        ):
            predictor.answer("git status")
        run.assert_not_called()

    def test_device_selection_and_failure_are_explicit(self) -> None:
        with patch("cli.torch.cuda.is_available", return_value=False):
            self.assertEqual(cli._select_device("auto").type, "cpu")
            self.assertEqual(cli.device_label(), "cpu")
            with self.assertRaisesRegex(ValueError, "CUDA requested"):
                cli._select_device("cuda")
        with (
            patch("cli.torch.cuda.is_available", return_value=True),
            patch("cli.torch.cuda.get_device_name", return_value="Test GPU"),
        ):
            self.assertEqual(cli._select_device("auto").type, "cuda")
            self.assertEqual(cli.device_label(), "cuda (Test GPU)")
            self.assertEqual(cli._select_device("cuda").type, "cuda")

    def test_profile_log_records_phase_timings(self) -> None:
        from gllm.profiling import write_profile
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.log"
            with patch.dict(os.environ, {"GLLM_PROFILE_LOG": str(path)}):
                write_profile(
                    "cli.generate", device="cuda", parsing_seconds=1.5,
                    gpu_seconds=2.5, cpu_seconds=0.5, total_seconds=4.5,
                )
            [record] = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
            ]
        self.assertEqual(record["event"], "cli.generate")
        self.assertEqual(record["device"], "cuda")
        self.assertEqual(record["parsing_seconds"], 1.5)
        self.assertEqual(record["gpu_seconds"], 2.5)
        self.assertEqual(record["cpu_seconds"], 0.5)
        self.assertEqual(record["total_seconds"], 4.5)

    def test_answer_memory_only_crosses_completed_windows(self) -> None:
        predictor = NextWordPredictor.__new__(NextWordPredictor)
        predictor.vocabulary = {
            UNKNOWN_LABEL: 0,
            MASK_LABEL: 1,
            ANSWER_END: 2,
            f"{ANSWER_TOKEN_PREFIX}{ord('a')}": 3,
        }
        predictor.tokenizer = BYTE_TOKENIZER
        predictor.relations = {UNKNOWN_RELATION: 0}
        predictor.model = Mock()
        predictor.model.answer_projection = None
        predictor.model.copy_start_head = None
        predictor.model.copy_continuation_head = None
        predictor.model.encode.side_effect = lambda nodes, *_: torch.zeros(len(nodes), 1)
        predictor.model.output_projection.return_value = torch.tensor([[0., 0., 0., 1.]])
        predictor.model.memory_write_head = torch.nn.Identity()
        predictor.device = torch.device("cpu")
        memory_calls: list[list[int] | None] = []
        original = cli._text_answer_graph

        def graph_without_history(source, record, **kwargs):
            memory_calls.append(kwargs.get("answer_memory_tokens"))
            kwargs["answer_tokens"] = []
            return original(source, record, **kwargs)

        with (
            patch("cli._text_answer_graph", side_effect=graph_without_history),
            patch("cli._validate_answer"),
            patch("cli.TEXT_COMPLETION_WINDOW", 4),
        ):
            predictor._generate_completion([], "What is 2 + 3?", "", 6)

        self.assertEqual(len(memory_calls), 6)
        self.assertTrue(all(memory is None for memory in memory_calls[:4]))
        self.assertEqual(memory_calls[4:], [[ord("a")], [ord("a")]])

    def test_beam_search_returns_ranked_distinct_completions(self) -> None:
        predictor = NextWordPredictor.__new__(NextWordPredictor)
        predictor.vocabulary = {
            UNKNOWN_LABEL: 0,
            MASK_LABEL: 1,
            ANSWER_END: 2,
            f"{ANSWER_TOKEN_PREFIX}{ord('a')}": 3,
            f"{ANSWER_TOKEN_PREFIX}{ord('b')}": 4,
        }
        predictor.tokenizer = BYTE_TOKENIZER
        predictor.relations = {UNKNOWN_RELATION: 0}
        predictor.model = Mock()
        predictor.model.encode.side_effect = lambda nodes, *_: torch.zeros(len(nodes), 1)
        predictor.device = torch.device("cpu")
        predictor.answer_history_width = 8
        predictor.answer_memory_slots = 0
        predictor.pause_tokens = 0
        first = Mock(
            logits=torch.tensor([[0.0, 0.0, -10.0, 3.0, 2.0]]),
            scores=None, memory_scores=None,
        )
        finish = Mock(
            logits=torch.tensor([[0.0, 0.0, 4.0, -10.0, -10.0]]),
            scores=None, memory_scores=None,
        )
        with (
            patch("cli._decode_qa", side_effect=[first, finish, finish]),
            patch("cli._validate_answer"),
        ):
            answers = predictor._generate_completions(
                [], "She reads a book.", "", 2, output_type="prose",
                num_alternatives=2, beam_width=3,
            )
        self.assertEqual(answers, ["a", "b"])

    def test_answer_memory_update_is_bounded_and_grammar_filtered(self) -> None:
        memory: list[tuple[int, float]] = []
        memory = cli._update_answer_memory(
            memory, ord("a"), 0.2, 2, BYTE_TOKENIZER,
        )
        memory = cli._update_answer_memory(
            memory, ord("b"), 0.9, 2, BYTE_TOKENIZER,
        )
        memory = cli._update_answer_memory(
            memory, ord("c"), 0.1, 2, BYTE_TOKENIZER,
        )
        self.assertEqual([token for token, _ in memory], [ord("a"), ord("b")])
        unchanged = cli._update_answer_memory(
            memory, ord(" "), 1.0, 2, BYTE_TOKENIZER,
        )
        self.assertEqual(unchanged, memory)

    def test_max_generated_tokens_cli_override(self) -> None:
        with (
            patch("sys.argv", [
                "cli.py", "checkpoint.pt", "--question", "What is 2 + 3?",
                "--max-generated-tokens", "16384",
            ]),
            patch("cli.NextWordPredictor") as predictor_class,
            patch("sys.stdout", new_callable=io.StringIO),
        ):
            predictor = predictor_class.return_value
            predictor.answer.return_value = "5"
            main()

        self.assertEqual(
            predictor.answer.call_args.kwargs["max_generated_tokens"], 16384,
        )

    def test_interactive_questions_use_answer_path(self) -> None:
        with (
            patch("sys.argv", ["cli.py", "checkpoint.pt"]),
            patch("builtins.input", side_effect=["hello", "/quit"]),
            patch("sys.stdout", new_callable=io.StringIO) as stdout,
            patch("cli.NextWordPredictor") as predictor_class,
        ):
            predictor = predictor_class.return_value
            predictor.answer.return_value = "Hello!"
            main()

        self.assertEqual(stdout.getvalue(), "Hello!\n")
        self.assertEqual(predictor.answer.call_args.args, ("hello", None))

    def test_interactive_triangle_question_uses_answer_path(self) -> None:
        question = "How many sides to a triangle?"
        with (
            patch("sys.argv", ["cli.py", "checkpoint.pt"]),
            patch("builtins.input", side_effect=[question, "/quit"]),
            patch("sys.stdout", new_callable=io.StringIO) as stdout,
            patch("cli.NextWordPredictor") as predictor_class,
        ):
            predictor = predictor_class.return_value
            predictor.answer.return_value = "3"
            main()

        self.assertEqual(stdout.getvalue(), "3\n")
        self.assertEqual(predictor.answer.call_args.args, (question, None))
        predictor.generate.assert_not_called()

    def test_jsonl_qa_uses_same_graph_for_training_and_inference(self) -> None:
        question = "Solve for x: x + 1 = 7?"
        context = [{"type": "text", "text": "x + 1 = 7."}]
        training = _text_answer_graph("<train>", _qa_jsonl_record(context, question, "x = 6"))
        inference = _text_answer_graph("<cli>", _qa_jsonl_record(context, question, "x = "), complete_answer=False)

        question_start = inference.labels.index("<QUESTION>")
        self.assertIn("<CONTEXT_TEXT>", inference.labels[:question_start])
        self.assertIn(f"{ANSWER_TOKEN_PREFIX}{ord('7')}", inference.labels[:question_start])
        self.assertIn("syntax:prose_paragraph", inference.labels[question_start:])
        self.assertEqual(training.labels[:len(inference.labels) - 1], inference.labels[:-1])
        self.assertEqual(training.target_nodes[:-1], inference.target_nodes)
        self.assertEqual(training.labels[inference.target_nodes[-1]], f"{ANSWER_TOKEN_PREFIX}{ord('6')}")

    def test_markdown_question_embeds_cpp_syntax(self) -> None:
        question = "Translate the following function to Python.\n\n```cpp\nint square(int x) { return x * x; }\n```"
        graph = _text_answer_graph("<test>", _qa_jsonl_record([], question, "def square(x):\n    return x * x\n"))
        start, end = graph.labels.index("<QUESTION>"), graph.labels.index("<ANSWER>")
        labels = graph.labels[start:end]
        self.assertIn("syntax:technical_sentence", labels)
        self.assertIn("syntax:cpp_function_definition", labels)
        self.assertIn("syntax:prose_fenced_code_block", labels)

    def test_code_answer_normalizes_indentation_and_keeps_newlines(self) -> None:
        code = 'def f():\n    return "x"\n'
        record = _qa_jsonl_record([], "Complete the code.", code)
        graph = _text_answer_graph("<code>", record)
        tokens = [int(graph.labels[index].removeprefix(ANSWER_TOKEN_PREFIX))
                  for index in graph.target_nodes[:-1]]
        self.assertEqual(BYTE_TOKENIZER.decode(tokens), 'def f():\n\treturn "x"\n')
        self.assertIn("syntax:python_function_definition", graph.labels)

    def test_markdown_translation_question_embeds_python_syntax(self) -> None:
        question = "Translate the following Python function to Rust.\n\n```python\ndef square(x):\n    return x * x\n```"
        graph = _text_answer_graph("<test>", _qa_jsonl_record([], question, "fn square(x: i32) -> i32 { x * x }"))
        start, end = graph.labels.index("<QUESTION>"), graph.labels.index("<ANSWER>")
        self.assertIn("syntax:python_function_definition", graph.labels[start:end])
        self.assertIn("syntax:prose_fenced_code_block", graph.labels[start:end])
        question_tokens = [
            int(label.removeprefix(ANSWER_TOKEN_PREFIX))
            for label in graph.labels[start:end]
            if label.startswith(ANSWER_TOKEN_PREFIX)
        ]
        self.assertEqual(
            BYTE_TOKENIZER.decode(question_tokens),
            question.replace("    ", "\t"),
        )

    def test_markdown_translation_question_embeds_rust_syntax(self) -> None:
        question = "Translate the following Rust function to Python.\n\n```rust\nfn square(x: i64) -> i64 { x * x }\n```"
        graph = _text_answer_graph("<test>", _qa_jsonl_record([], question, "def square(x):\n    return x * x\n"))
        start, end = graph.labels.index("<QUESTION>"), graph.labels.index("<ANSWER>")
        self.assertIn("syntax:rust_function_item", graph.labels[start:end])
        self.assertIn("syntax:prose_fenced_code_block", graph.labels[start:end])

    def test_syntax_is_encoded_without_exposing_the_answer_suffix(self) -> None:
        context = [{"type": "code", "text": "int x = 1;"}]
        question = "She reads a book."
        training = _text_answer_graph("<train>", _qa_jsonl_record(context, question, "2 + 3"))
        inference = _text_answer_graph("<cli>", _qa_jsonl_record(context, question, "2"))
        target = inference.target_nodes[-1]
        self.assertIn("syntax:cpp_declaration", inference.labels[:inference.labels.index("<QUESTION>")])
        question_labels = inference.labels[inference.labels.index("<QUESTION>"):inference.labels.index("<ANSWER>")]
        for label in ("pronoun", "transitive_verb", "noun", "noun_phrase", "verb_phrase"):
            self.assertIn(f"syntax:{label}", question_labels)
        self.assertIn('production:pronoun -> "She"', question_labels)
        self.assertIn("production:verb_phrase -> verb:transitive_verb object:noun_phrase", question_labels)
        self.assertIn("grammar_relation:patient", question_labels)
        self.assertTrue(any(relation == "production_result" for relation, _, _, _ in inference.edges))
        self.assertIn("syntax:python_integer", inference.labels[inference.labels.index("<ANSWER>"):])
        self.assertEqual(training.labels[:target], inference.labels[:target])
        self.assertEqual(
            {edge for edge in training.edges if edge[2] <= target},
            {edge for edge in inference.edges if edge[2] <= target},
        )
        self.assertTrue(all(source < destination for _, source, destination, _ in training.edges))

    def test_qa_answer_preserves_markdown_and_hides_future_tokens(self) -> None:
        markdown = "# Heading\n\nthe curious child reads a book."
        graph = _text_answer_graph("sample.jsonl", _qa_jsonl_record(
            [], "Return the requested Markdown passage.", markdown,
        ))
        tokens = [int(graph.labels[index].removeprefix(ANSWER_TOKEN_PREFIX))
                  for index in graph.target_nodes[:-1]]
        self.assertEqual(BYTE_TOKENIZER.decode(tokens), markdown)
        first_target = graph.target_nodes[0]
        self.assertTrue(all(
            source < target or (
                relation in INPUT_RELATIONS and max(source, target) < first_target
            )
            for relation, source, target, _ in graph.edges
        ))

    def test_grounded_question_passes_context_separately(self) -> None:
        predictor = NextWordPredictor.__new__(NextWordPredictor)
        exchange = {"type": "exchange", "question": "What is 2 + 3?", "answer": "5"}
        with patch.object(predictor, "_generate_completion", return_value="x") as complete:
            self.assertEqual(predictor.answer(
                "Which function returns int?", "int x;", source_type="code", history=[exchange],
            ), "x")
        context, question, prefix, _ = complete.call_args.args
        self.assertEqual(context, [{"type": "code", "text": "int x;"}, exchange])
        self.assertEqual((question, prefix), ("Which function returns int?", ""))
        graph = _text_answer_graph("<cli>", _qa_jsonl_record(context, question, prefix))
        markers = ("<CONTEXT_CODE>", "<HISTORY_QUESTION>", "<HISTORY_ANSWER>", "<QUESTION>")
        self.assertEqual([label for label in graph.labels if label in markers], list(markers))

    def test_pasted_stack_trace_is_parsed_and_asked_for_a_fix(self) -> None:
        predictor = NextWordPredictor.__new__(NextWordPredictor)
        trace = (
            "Traceback (most recent call last):\n"
            '  File "app.py", line 2, in load\n'
            "    return cache[key]\n"
            "KeyError: 'missing'"
        )
        with patch.object(predictor, "_generate_completion", return_value="fixed") as complete:
            self.assertEqual(predictor.answer(trace), "fixed")
        context, question, prefix, _ = complete.call_args.args
        self.assertEqual(context, [{"type": "stack_trace", "text": trace}])
        self.assertEqual(question, "Fix the bug shown by this Python stack trace.")
        self.assertEqual(prefix, "")
        self.assertEqual(complete.call_args.kwargs["output_type"], "code")

    def test_completed_fields_without_a_grammar_raise(self) -> None:
        question = "What is 2 + 3?"
        invalid = "@@@ %%%"
        cases = (
            ("context text", [{"type": "text", "text": invalid}], question, "5"),
            ("context code", [{"type": "code", "text": "int = ;"}], question, "5"),
            ("question", [], invalid, "5"),
            ("answer", [], question, invalid),
        )
        for field, context, prompt, answer in cases:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, f"^{field}:"):
                _text_answer_graph("<test>", _qa_jsonl_record(context, prompt, answer))

    def test_unparseable_generated_answer_is_rejected(self) -> None:
        predictor = NextWordPredictor.__new__(NextWordPredictor)
        predictor.vocabulary = {label: index for index, label in enumerate(
            (UNKNOWN_LABEL, MASK_LABEL, ANSWER_END, f"{ANSWER_TOKEN_PREFIX}{ord('@')}")
        )}
        predictor.tokenizer = BYTE_TOKENIZER
        predictor.relations = {UNKNOWN_RELATION: 0}
        predictor.model = Mock()
        predictor.model.answer_projection = None
        predictor.model.encode.side_effect = lambda nodes, *_: torch.zeros(len(nodes), 1)
        predictor.model.output_projection.return_value = torch.tensor([[0., 0., 0., 1.]])
        predictor.device = torch.device("cpu")
        with self.assertRaisesRegex(ValueError, "answer: no prose grammar matched"):
            predictor._generate_completion([], "Answer this question.", "", 1)

    def test_interactive_questions_carry_successful_pairs_into_context(self) -> None:
        predictor = NextWordPredictor.__new__(NextWordPredictor)
        with (
            patch("cli.NextWordPredictor", return_value=predictor),
            patch("sys.argv", ["cli.py", "model.pt"]),
            patch("sys.stdout", new_callable=io.StringIO),
            patch("sys.stderr", new_callable=io.StringIO),
            patch("cli.torch.set_num_threads"),
            patch("builtins.input", side_effect=["First?", "Failed?", "Second?", "Third?", "/quit"]),
            patch.object(predictor, "_generate_completion",
                         side_effect=['Line one\n"Line two"', ValueError("failed"), "Two", "Three"]) as complete,
        ):
            main()

        calls = [call.args for call in complete.call_args_list]
        self.assertEqual(calls[0][:3], ([], "First?", ""))
        self.assertEqual(calls[-1][1:3], ("Third?", ""))
        first = {"type": "exchange", "question": "First?", "answer": 'Line one\n"Line two"'}
        self.assertEqual(calls[2][0], [first])
        self.assertEqual(calls[3][0], [first, {"type": "exchange", "question": "Second?", "answer": "Two"}])

    def test_threads_option_sets_torch_thread_count(self) -> None:
        predictor = NextWordPredictor.__new__(NextWordPredictor)
        with (
            patch("cli.NextWordPredictor", return_value=predictor),
            patch("sys.argv", ["cli.py", "model.pt", "--threads", "4"]),
            patch("sys.stdout", new_callable=io.StringIO),
            patch("sys.stderr", new_callable=io.StringIO),
            patch("cli.torch.set_num_threads") as set_threads,
            patch("builtins.input", side_effect=["/quit"]),
        ):
            main()

        set_threads.assert_called_once_with(4)


if __name__ == "__main__":
    unittest.main()
