import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cli
from cli import NextWordPredictor
from gllm.tool_call import ToolReply
from gllm.workspace_tools import run_workspace_tool
import pytest

pytestmark = pytest.mark.smoke


class WorkspaceToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.workspace = Path(self.temporary_directory.name)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def make_policy(self, *names: str) -> cli.ToolPolicy:
        """Build a policy whose whitelist.json already contains ``names``."""
        path = self.workspace / "whitelist.json"
        path.write_text(json.dumps(sorted(names)), encoding="utf-8")
        return cli.ToolPolicy(whitelist_path=path)

    def test_calculate_evaluates_bounded_integer_expressions_without_permission(self) -> None:
        expressions = {
            "(34 + 56) * 2": "180",
            "len([2, 4])": "2",
            "[22, 31, 47, 58][2]": "47",
            "len(range(3, 12, 3))": "3",
            "5 + 4": "9",
        }
        for expression, expected in expressions.items():
            with self.subTest(expression=expression):
                self.assertEqual(
                    run_workspace_tool(
                        "calculate", {"expression": expression}, self.workspace,
                    ).stdout,
                    expected,
                )
        policy = cli.ToolPolicy(
            calculator_only=True,
            whitelist_path=self.workspace / "missing.json",
            prompt=lambda *_: self.fail("calculator requested permission"),
        )
        self.assertTrue(policy.authorize("calculate", {"expression": "2 + 3"}))
        self.assertFalse(policy.authorize("git", {"args": ["status"]}))

    def test_calculate_rejects_code_floats_and_unbounded_results(self) -> None:
        for expression in (
            "open('secret')", "1.5 + 2", "1 / 0", "2 ** 1001", "[1, 2][5]",
            'sorted([1, "a"])', "sorted('cba')", "sorted(5)",
        ):
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                run_workspace_tool("calculate", {"expression": expression}, self.workspace)

    def test_calculate_sorts_bounded_number_and_string_lists(self) -> None:
        expressions = {
            "sorted([5, 3, 4, 1])": "[1, 3, 4, 5]",
            "sorted([2.5, -1.5, 0.25])": "[-1.5, 0.25, 2.5]",
            'sorted(["pear", "apple", "fig"])': '["apple", "fig", "pear"]',
        }
        for expression, expected in expressions.items():
            with self.subTest(expression=expression):
                self.assertEqual(
                    run_workspace_tool(
                        "calculate", {"expression": expression}, self.workspace,
                    ).stdout,
                    expected,
                )

    def test_calculate_keeps_pi_symbolic(self) -> None:
        expressions = {
            "pi": "pi",
            "2 * 3 * pi": "6 * pi",
            "pi * 4": "4 * pi",
            "-pi": "-pi",
            "pi + pi": "2 * pi",
            "3 * pi - pi": "2 * pi",
            "pi - pi": "0",
            "pi / 2": "0.5 * pi",
            "4 * pi / 2": "2 * pi",
        }
        for expression, expected in expressions.items():
            with self.subTest(expression=expression):
                self.assertEqual(
                    run_workspace_tool(
                        "calculate", {"expression": expression}, self.workspace,
                    ).stdout,
                    expected,
                )
        for expression in (
            "pi * pi", "pi ** 2", "2 ** pi", "pi + 1", "1 + pi",
            "6 / pi", "pi // 2", "pi % 2", "[pi]", "sorted([pi])",
        ):
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                run_workspace_tool("calculate", {"expression": expression}, self.workspace)

    def test_wikipedia_returns_a_bounded_plain_text_extract_without_permission(self) -> None:
        response = {
            "query": {"pages": [{
                "title": "Photosynthesis",
                "extract": "Photosynthesis converts light energy into chemical energy.",
            }]},
        }
        stream = io.BytesIO(json.dumps(response).encode())
        policy = cli.ToolPolicy(
            whitelist_path=self.workspace / "missing.json",
            prompt=lambda *_: self.fail("wikipedia requested permission"),
        )
        with patch("gllm.workspace_tools.urlopen", return_value=stream) as fetch:
            result = run_workspace_tool("wikipedia", {"query": "photosynthesis"}, self.workspace)
        self.assertTrue(policy.authorize("wikipedia", {"query": "photosynthesis"}))
        self.assertEqual(result.return_code, 0)
        self.assertIn("Title: Photosynthesis", result.stdout)
        self.assertIn("Extract: Photosynthesis converts", result.stdout)
        self.assertEqual(fetch.call_args.kwargs["timeout"], 15)

    def test_wikipedia_reports_no_search_result(self) -> None:
        stream = io.BytesIO(b"{}")
        with patch("gllm.workspace_tools.urlopen", return_value=stream):
            result = run_workspace_tool("wikipedia", {"query": "missing topic"}, self.workspace)
        self.assertEqual(result.return_code, 1)
        self.assertIn("no result", result.stderr)

    def test_local_database_answers_graph_lookups_without_permission(self) -> None:
        knowledge = self.workspace / "knowledge"
        knowledge.mkdir()
        (knowledge / "graph.jsonl").write_text(
            json.dumps({
                "subject": "Abraham Lincoln",
                "relation": "when",
                "object": "Abraham Lincoln was born on February 12, 1809.",
            }) + "\n",
            encoding="utf-8",
        )
        policy = cli.ToolPolicy(
            whitelist_path=self.workspace / "missing.json",
            prompt=lambda *_: self.fail("local database requested permission"),
        )
        arguments = {"subject": "Abraham Lincoln", "relation": "when"}
        result = run_workspace_tool("local_database", arguments, self.workspace)
        self.assertTrue(policy.authorize("local_database", arguments))
        self.assertEqual(result.return_code, 0)
        self.assertIn("February 12, 1809", result.stdout)

    def test_local_database_matches_subjects_case_and_article_insensitively(self) -> None:
        knowledge = self.workspace / "knowledge"
        knowledge.mkdir()
        (knowledge / "graph.jsonl").write_text(
            json.dumps({
                "subject": "The Great Wall of China",
                "relation": "why",
                "object": "It was built to defend against invasions.",
            }) + "\n",
            encoding="utf-8",
        )
        result = run_workspace_tool(
            "local_database",
            {"subject": "great wall of china", "relation": "WHY"},
            self.workspace,
        )
        self.assertEqual(result.return_code, 0)
        self.assertIn("defend against invasions", result.stdout)

    def test_local_database_returns_not_found_reply(self) -> None:
        result = run_workspace_tool(
            "local_database", {"subject": "abc of xyz", "relation": "who"}, self.workspace,
        )
        self.assertEqual(result, ToolReply("", "not found", 1))

    def test_local_database_rejects_unknown_relations(self) -> None:
        with self.assertRaisesRegex(ValueError, "relation must be one of"):
            run_workspace_tool(
                "local_database",
                {"subject": "Abraham Lincoln", "relation": "birthday"},
                self.workspace,
            )

    def test_awk_prints_selected_field(self) -> None:
        (self.workspace / "foo.txt").write_text("a\tfirst\nb second\nc", encoding="utf-8")
        args = {"path": "foo.txt", "field": 2}
        self.assertEqual(run_workspace_tool("awk", args, self.workspace).stdout, "first\nsecond")
        with self.assertRaisesRegex(ValueError, "positive field number"):
            run_workspace_tool("awk", {**args, "field": 0}, self.workspace)

    def test_cat_reads_workspace_text_and_rejects_directory(self) -> None:
        (self.workspace / "foo.txt").write_bytes(b"first\r\nsecond\n")
        self.assertEqual(
            run_workspace_tool("cat", {"path": "foo.txt"}, self.workspace).stdout,
            "first\r\nsecond",
        )
        with self.assertRaisesRegex(ValueError, "regular workspace file"):
            run_workspace_tool("cat", {"path": "."}, self.workspace)

    def test_sed_replaces_literal_matches_and_preserves_line_endings(self) -> None:
        path = self.workspace / "foo.txt"
        path.write_bytes(b"f.o foo\r\nf.o\n")
        arguments = {"path": "foo.txt", "old": "f.o", "new": ""}
        self.assertEqual(
            run_workspace_tool("sed", arguments, self.workspace).stdout,
            "Replaced 2 occurrence(s) in foo.txt.",
        )
        self.assertEqual(path.read_bytes(), b" foo\r\n\n")
        with self.assertRaisesRegex(ValueError, "must stay inside"):
            run_workspace_tool("sed", {**arguments, "path": "../foo.txt"}, self.workspace)

    def test_model_generated_sed_requires_permission(self) -> None:
        predictor = object.__new__(NextWordPredictor)
        question = "replace foo with bar in foo.txt"
        answer = '<tool>{"name":"sed","arguments":{"path":"foo.txt","old":"foo","new":"bar"}}</tool>'
        with tempfile.TemporaryDirectory() as temporary:
            denied = cli.ToolPolicy(
                whitelist_path=Path(temporary) / "whitelist.json",
                denylist_path=Path(temporary) / "denylist.json",
                prompt=lambda name, arguments: False,
            )
            approved = cli.ToolPolicy(
                whitelist_path=Path(temporary) / "whitelist.json",
                denylist_path=Path(temporary) / "denylist-unused.json",
                prompt=lambda name, arguments: True,
            )
            with (
                patch.object(predictor, "_generate_completion",
                             side_effect=[answer, answer, "Done."]) as generate,
                patch("cli.run_workspace_tool", return_value=ToolReply("updated", "", 0)) as run,
            ):
                self.assertEqual(predictor.answer(question, policy=denied), answer)
                run.assert_not_called()
                self.assertEqual(predictor.answer(question, policy=approved), "Done.")
                run.assert_called_once()
            self.assertEqual(generate.call_args_list[-1].args[0][-2:], [
                {"type": "tool_reply",
                 "text": "<reply><stdout>updated</stdout><stderr></stderr><code>0</code></reply>"},
            ])
            self.assertEqual(json.loads((Path(temporary) / "whitelist.json").read_text(encoding="utf-8")), ["sed"])

    def test_grep_searches_repository_files_and_skips_environment_dirs(self) -> None:
        source = self.workspace / "src" / "sample.py"
        source.parent.mkdir()
        source.write_text("needle found\nnothing here\n", encoding="utf-8")
        ignored = self.workspace / ".venv" / "sample.py"
        ignored.parent.mkdir()
        ignored.write_text("needle hidden\n", encoding="utf-8")
        (self.workspace / "binary.dat").write_bytes(b"\xff\x00")

        result = run_workspace_tool(
            "grep",
            {"pattern": "needle", "path": "."},
            self.workspace,
        )

        self.assertIn("src/sample.py:1:needle found", result.stdout)
        self.assertNotIn(".venv", result.stdout)
        self.assertIn("Skipped 1 non-UTF-8 file(s)", result.stdout)

    def test_find_matches_names_within_the_requested_path(self) -> None:
        target = self.workspace / "src" / "module.py"
        target.parent.mkdir()
        target.touch()
        (self.workspace / "src" / "notes.txt").touch()

        result = run_workspace_tool(
            "find",
            {"name": "*.py", "path": "src"},
            self.workspace,
        )

        self.assertEqual(result.stdout, "src/module.py")

    def test_python_runs_a_workspace_script_and_returns_its_output(self) -> None:
        script = self.workspace / "scripts" / "example.py"
        script.parent.mkdir()
        script.write_text(
            "from pathlib import Path\nprint(Path.cwd())\n",
            encoding="utf-8",
        )

        result = run_workspace_tool(
            "python",
            {"path": "scripts/example.py"},
            self.workspace,
        )

        self.assertEqual(result.stdout, str(self.workspace))

    def test_paths_cannot_escape_the_repository(self) -> None:
        for name, arguments in (
            ("grep", {"pattern": "needle", "path": "../outside"}),
            ("find", {"name": "*.py", "path": "../outside"}),
            ("python", {"path": "../outside.py"}),
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                run_workspace_tool(name, arguments, self.workspace)

    def test_run_executes_python_source_in_workspace(self) -> None:
        code = (
            "from pathlib import Path\n"
            "Path('result.txt').write_text('done\\n', encoding='utf-8')\n"
            "print('ok')\n"
        )
        result = run_workspace_tool("run", {"code": code}, self.workspace)
        self.assertEqual(result.return_code, 0)
        self.assertEqual(result.stdout, "ok")
        self.assertEqual(
            (self.workspace / "result.txt").read_text(encoding="utf-8"), "done\n",
        )
        with self.assertRaises(ValueError):
            run_workspace_tool("run", {"path": "foo.py"}, self.workspace)

    def test_python_rejects_non_python_files(self) -> None:
        (self.workspace / "example.txt").touch()

        with self.assertRaisesRegex(ValueError, r"path of a \.py file"):
            run_workspace_tool("python", {"path": "example.txt"}, self.workspace)

    def test_git_runs_the_requested_command_in_the_workspace(self) -> None:
        subprocess.run(
            ["git", "init", str(self.workspace)],
            check=True,
            capture_output=True,
            text=True,
        )
        (self.workspace / "notes.txt").write_text("local file\n", encoding="utf-8")

        result = run_workspace_tool(
            "git",
            {"args": ["status", "--short"]},
            self.workspace,
        )

        self.assertIn("?? notes.txt", result.stdout)
        (self.workspace / "foo.txt").touch()
        self.assertEqual(
            run_workspace_tool("git", {"args": ["status", "--short", "--", "foo.txt"]}, self.workspace).stdout,
            "?? foo.txt",
        )
        self.assertEqual(run_workspace_tool("git", {"args": ["add", "foo.txt"]}, self.workspace).return_code, 0)
        self.assertEqual(
            run_workspace_tool("git", {"args": ["status", "--short", "--", "foo.txt"]}, self.workspace).stdout,
            "A  foo.txt",
        )
        failed = run_workspace_tool("git", {"args": ["log"]}, self.workspace)
        self.assertNotEqual(failed.return_code, 0)
        self.assertIn("does not have any commits yet", failed.stderr)

    def test_approved_commands_run_with_the_requested_arguments(self) -> None:
        (self.workspace / "names.txt").write_text("ann\nann\nbo\n", encoding="utf-8")

        counted = run_workspace_tool("uniq", {"args": ["-c", "names.txt"]}, self.workspace)
        self.assertEqual((counted.stdout, counted.stderr, counted.return_code), ("      2 ann\n      1 bo", "", 0))

        failed = run_workspace_tool("cmp", {"args": ["names.txt", "missing.txt"]}, self.workspace)
        self.assertNotEqual(failed.return_code, 0)
        self.assertIn("missing.txt", failed.stderr)

        with self.assertRaisesRegex(ValueError, "array of argument strings"):
            run_workspace_tool("uniq", {"args": ["-c", 1]}, self.workspace)
        with self.assertRaisesRegex(ValueError, "missing: args"):
            run_workspace_tool("uniq", {}, self.workspace)

    def test_tool_names_cannot_address_paths(self) -> None:
        for name in ("./evil", "../evil", "rm -rf", ""):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "program name"):
                run_workspace_tool(name, {"args": []}, self.workspace)

    def test_workspace_tool_calls_do_not_require_context(self) -> None:
        predictor = object.__new__(NextWordPredictor)
        workspace = Path(__file__).resolve().parents[1]
        policy = cli.ToolPolicy(whitelist_path=Path("/nonexistent/whitelist.json"))
        policy.whitelist.update({"awk", "cat", "grep", "find", "git"})
        for name, tool_arguments in (
            ("awk", {"path": "foo.txt", "field": 2}),
            ("cat", {"path": "foo.txt"}),
            ("grep", {"pattern": "TODO"}),
            ("find", {"name": "*.py"}),
            ("git", {"args": ["status"]}),
        ):
            request = f"<tool>{json.dumps({'name': name, 'arguments': tool_arguments})}</tool>"
            with (
                self.subTest(name=name),
                patch("cli.run_workspace_tool", return_value=ToolReply("result", "", 0)) as run_tool,
                patch.object(predictor, "_generate_completion", side_effect=[request, "The answer."]),
            ):
                self.assertEqual(predictor.answer("Check the workspace.", policy=policy), "The answer.")
                run_tool.assert_called_once_with(name, tool_arguments, workspace)

    def test_natural_language_requests_route_to_workspace_tools(self) -> None:
        predictor = object.__new__(NextWordPredictor)
        workspace = Path(__file__).resolve().parents[1]
        policy = cli.ToolPolicy(whitelist_path=Path("/nonexistent/whitelist.json"))
        policy.whitelist.update({"git", "grep", "find"})
        cases = (
            ("git status --short", "git", {"args": ["status", "--short"]}),
            (
                "Does this project use PyTorch?",
                "grep",
                {"pattern": "PyTorch", "path": "."},
            ),
            (
                "Does the project contain Java code?",
                "find",
                {"name": "*.java", "path": "."},
            ),
        )
        for request, name, tool_arguments in cases:
            response = f"<tool>{json.dumps({'name': name, 'arguments': tool_arguments})}</tool>"
            with (
                self.subTest(request=request),
                patch("cli.run_workspace_tool", return_value=ToolReply("result", "", 0)) as run_tool,
                patch.object(predictor, "_generate_completion", side_effect=[response, "The answer."]) as generate,
            ):
                self.assertEqual(predictor.answer(request, policy=policy), "The answer.")
                self.assertEqual(generate.call_args_list[0].args[:3], ([], request, ""))
                run_tool.assert_called_once_with(name, tool_arguments, workspace)


if __name__ == "__main__":
    unittest.main()
