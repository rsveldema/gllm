import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cli import NextWordPredictor
from gllm.workspace_tools import run_workspace_tool


class WorkspaceToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.workspace = Path(self.temporary_directory.name)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_awk_prints_selected_field(self) -> None:
        (self.workspace / "foo.txt").write_text("a\tfirst\nb second\nc", encoding="utf-8")
        args = {"path": "foo.txt", "field": 2}
        self.assertEqual(run_workspace_tool("awk", args, self.workspace), "first\nsecond\n\n")
        with self.assertRaisesRegex(ValueError, "positive field number"):
            run_workspace_tool("awk", {**args, "field": 0}, self.workspace)

    def test_cat_reads_workspace_text_and_rejects_directory(self) -> None:
        (self.workspace / "foo.txt").write_bytes(b"first\r\nsecond\n")
        self.assertEqual(
            run_workspace_tool("cat", {"path": "foo.txt"}, self.workspace),
            "first\r\nsecond\n",
        )
        with self.assertRaisesRegex(ValueError, "regular workspace file"):
            run_workspace_tool("cat", {"path": "."}, self.workspace)

    def test_sed_replaces_literal_matches_and_preserves_line_endings(self) -> None:
        path = self.workspace / "foo.txt"
        path.write_bytes(b"f.o foo\r\nf.o\n")
        arguments = {"path": "foo.txt", "old": "f.o", "new": ""}
        self.assertEqual(
            run_workspace_tool("sed", arguments, self.workspace),
            "Replaced 2 occurrence(s) in foo.txt.",
        )
        self.assertEqual(path.read_bytes(), b" foo\r\n\n")
        with self.assertRaisesRegex(ValueError, "must stay inside"):
            run_workspace_tool("sed", {**arguments, "path": "../foo.txt"}, self.workspace)

    def test_model_generated_sed_requires_edit_permission(self) -> None:
        predictor = object.__new__(NextWordPredictor)
        question = "replace foo with bar in foo.txt"
        answer = '<tool>{"name":"sed","arguments":{"path":"foo.txt","old":"foo","new":"bar"}}</tool>'
        with (
            patch.object(predictor, "_generate_completion", return_value=answer),
            patch("cli.run_workspace_tool", return_value="updated") as run,
        ):
            with self.assertRaisesRegex(ValueError, "--allow-edits"):
                predictor.answer(question)
            run.assert_not_called()
            self.assertEqual(predictor.answer(question, allow_edits=True), "updated")
            run.assert_called_once()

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

        self.assertIn("src/sample.py:1:needle found", result)
        self.assertNotIn(".venv", result)
        self.assertIn("Skipped 1 non-UTF-8 file(s)", result)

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

        self.assertEqual(result, "src/module.py")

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

        self.assertEqual(result, str(self.workspace))

    def test_paths_cannot_escape_the_repository(self) -> None:
        for name, arguments in (
            ("grep", {"pattern": "needle", "path": "../outside"}),
            ("find", {"name": "*.py", "path": "../outside"}),
            ("python", {"path": "../outside.py"}),
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                run_workspace_tool(name, arguments, self.workspace)

    def test_python_rejects_non_python_files(self) -> None:
        (self.workspace / "example.txt").touch()

        with self.assertRaisesRegex(ValueError, r"path of a \.py file"):
            run_workspace_tool("python", {"path": "example.txt"}, self.workspace)

    def test_git_runs_read_only_status_and_rejects_mutating_commands(self) -> None:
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

        self.assertIn("?? notes.txt", result)
        (self.workspace / "foo.txt").touch()
        self.assertEqual(
            run_workspace_tool("git", {"args": ["status", "--short", "--", "foo.txt"]}, self.workspace),
            "?? foo.txt",
        )
        with self.assertRaisesRegex(ValueError, "repository-relative"):
            run_workspace_tool("git", {"args": ["status", "--", "../foo.txt"]}, self.workspace)
        with self.assertRaisesRegex(ValueError, "read-only commands"):
            run_workspace_tool("git", {"args": ["reset", "--hard"]}, self.workspace)
        with self.assertRaisesRegex(ValueError, "unsupported or unsafe"):
            run_workspace_tool("git", {"args": ["diff", "--output=patch.txt"]}, self.workspace)

    def test_workspace_tool_calls_do_not_require_context(self) -> None:
        predictor = object.__new__(NextWordPredictor)
        workspace = Path(__file__).resolve().parents[1]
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
                patch("cli.run_workspace_tool", return_value="result") as run_tool,
                patch.object(predictor, "_generate_completion", return_value=request),
            ):
                self.assertEqual(predictor.answer("Check the workspace."), "result")
                run_tool.assert_called_once_with(name, tool_arguments, workspace)

    def test_natural_language_requests_route_to_workspace_tools(self) -> None:
        predictor = object.__new__(NextWordPredictor)
        workspace = Path(__file__).resolve().parents[1]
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
                patch("cli.run_workspace_tool", return_value="result") as run_tool,
                patch.object(predictor, "_generate_completion", return_value=response) as generate,
            ):
                self.assertEqual(predictor.answer(request), "result")
                self.assertEqual(generate.call_args.args[:3], ([], request, ""))
                run_tool.assert_called_once_with(name, tool_arguments, workspace)


if __name__ == "__main__":
    unittest.main()
