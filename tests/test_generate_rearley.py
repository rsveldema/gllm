import json
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from gllm.rearley_backend import RearleyBackend
from gllm.parser import load_bnf


ROOT = Path(__file__).resolve().parents[1]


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
            self.assertEqual(subprocess.run(["make", "-q"], cwd=work).returncode, 1)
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

            _, spans, _ = backend.request("n + n * n")
            tree = backend.tree(records[0], "n + n * n", spans, resolve_ambiguity=False)
            self.assertEqual(tree.data, "_ambig")
            self.assertEqual(len(tree.children), 2)

    def test_timeout_warns_and_still_prints_parse(self) -> None:
        grammar = load_bnf(ROOT / "grammars/ambiguous_expression.bnf")
        with TemporaryDirectory() as directory:
            backend = RearleyBackend(grammar)
            binary = backend.build(Path(directory))
            request, _, _ = backend.request("n + n * n")
            result = subprocess.run(
                [str(binary), "--timeout", "0"],
                input=request, capture_output=True, text=True, check=True,
            )

        self.assertIn("rearley warning", result.stderr)
        self.assertIn("exceeded 0s", result.stderr)
        self.assertIn('source="n + n * n"', result.stderr)
        record = json.loads(result.stdout)
        self.assertEqual(record["status"], 0)
