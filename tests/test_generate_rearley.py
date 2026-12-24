import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from gllm.parse_warnings import record_rearley_stderr, take_parser_warnings
from gllm.parser import load_bnf
from gllm.rearley_backend import RearleyBackend

ROOT = Path(__file__).resolve().parents[1]
import pytest

pytestmark = pytest.mark.comprehensive


class GeneratedRearleyTests(unittest.TestCase):
    def test_nonempty_reduction_repeat_is_not_an_epsilon_cycle(self) -> None:
        grammar = load_bnf(ROOT / "grammars/json.bnf")
        with TemporaryDirectory() as directory:
            backend = RearleyBackend(grammar)
            binary = backend.build(Path(directory))

            records = backend.parse_batch(binary, ["[1,2,3]"])

        self.assertEqual(records[0]["status"], 0)

    def test_binary_reuse_and_ambiguous_forest(self) -> None:
        grammar = load_bnf(ROOT / "grammars/ambiguous_expression.bnf")
        with TemporaryDirectory() as directory:
            cache = Path(directory)
            backend = RearleyBackend(grammar)
            binary = backend.build(cache)
            work = binary.parent.parent
            self.assertEqual(binary.parent.name, "build")
            self.assertTrue((work / "Makefile").is_file())
            self.assertTrue((work / "grammar.json").is_file())
            generated_cpp = binary.parent / "grammar.cpp"
            self.assertTrue(generated_cpp.is_file())
            original_mtime = binary.stat().st_mtime_ns
            self.assertEqual(RearleyBackend(grammar).build(cache), binary)
            self.assertEqual(binary.stat().st_mtime_ns, original_mtime)
            generated_cpp.unlink()
            self.assertEqual(subprocess.run(["make", "-q"], cwd=work, check=False).returncode, 1)
            subprocess.run(["make", "--no-print-directory"], cwd=work, check=True, capture_output=True)
            self.assertTrue(generated_cpp.is_file())
            records = backend.parse_batch(binary, ["n + n * n", "n +"])
            self.assertEqual([record["status"] for record in records], [0, 1])
            recovered = backend.parse("n + + n")
            self.assertEqual([str(token) for token in recovered.errors], ["+"])
            tree = recovered.tree()
            self.assertEqual([str(token) for token in tree.meta.parse_errors], ["+"])
            self.assertEqual((tree.meta.parse_errors[0].start_pos,
                              tree.meta.parse_errors[0].end_pos), (4, 5))

            tree = backend.tree(records[0], "n + n * n", resolve_ambiguity=False)
            self.assertEqual(tree.data, "_ambig")
            self.assertEqual(len(tree.children), 2)

    def test_build_reuses_cached_source_digest(self) -> None:
        grammar = load_bnf(ROOT / "grammars/ambiguous_expression.bnf")
        with TemporaryDirectory() as directory:
            cache = Path(directory)
            binary = RearleyBackend(grammar).build(cache)
            with patch.object(
                RearleyBackend, "generate_source",
                side_effect=AssertionError("cached digest should avoid source generation"),
            ):
                self.assertEqual(RearleyBackend(grammar).build(cache), binary)

    def test_timeout_warning_is_recorded_from_parser_stderr(self) -> None:
        with TemporaryDirectory() as directory:
            log_path = Path(directory) / "parser_warnings.log"
            line = (
                'rearley warning: request 1 parse exceeded 0s after 0.25s '
                '(length=5, spans=1): source="n + n"'
            )
            with (
                patch.dict(os.environ, {"GLLM_PARSER_WARNING_LOG": str(log_path)}),
                patch("sys.stderr"),
            ):
                take_parser_warnings()
                warning = record_rearley_stderr(line)
            self.assertEqual(warning["kind"], "parse_timeout")
            self.assertEqual(warning["text"], "n + n")
            self.assertIn("parse exceeded 0s", warning["message"])
            self.assertEqual(take_parser_warnings(), [warning])
            [logged] = [
                json.loads(entry)
                for entry in log_path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(logged, warning)

    def test_rearley_backend_drains_timeout_stderr(self) -> None:
        backend = RearleyBackend.__new__(RearleyBackend)
        with tempfile.TemporaryFile() as stream:
            backend._stderr_stream = stream
            backend._stderr_offset = 0
            backend._stderr_pending = b""
            stream.write(
                b'rearley warning: request 1 parse exceeded 0s after 0.25s '
                b'(length=5, spans=1): source="n + n"\n'
            )
            stream.flush()
            take_parser_warnings()
            with (
                TemporaryDirectory() as directory,
                patch.dict(
                    os.environ,
                    {"GLLM_PARSER_WARNING_LOG": str(Path(directory) / "parser_warnings.log")},
                ),
                patch("sys.stderr"),
            ):
                backend._drain_stderr()
            [warning] = take_parser_warnings()
        self.assertEqual(warning["kind"], "parse_timeout")
        self.assertEqual(warning["text"], "n + n")

    def test_timeout_warns_and_still_prints_parse(self) -> None:
        grammar = load_bnf(ROOT / "grammars/ambiguous_expression.bnf")
        with TemporaryDirectory() as directory:
            backend = RearleyBackend(grammar)
            binary = backend.build(Path(directory))
            request = backend.request("n + n * n")
            result = subprocess.run(
                [str(binary), "--timeout", "0"],
                input=request, capture_output=True, text=True, check=True,
            )

        self.assertIn("rearley warning", result.stderr)
        self.assertIn("exceeded 0s", result.stderr)
        self.assertIn('source="n + n * n"', result.stderr)
        record = json.loads(result.stdout)
        self.assertEqual(record["status"], 0)
