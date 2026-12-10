import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from gllm.bison_backend import BisonBackend
from gllm.parser import load_bnf


ROOT = Path(__file__).resolve().parents[1]


class GeneratedBisonTests(unittest.TestCase):
    def test_binary_reuse_and_ambiguous_forest(self) -> None:
        grammar = load_bnf(ROOT / "grammars/ambiguous_expression.bnf")
        with TemporaryDirectory() as directory:
            cache = Path(directory)
            backend = BisonBackend(grammar)
            binary = backend.build(cache)
            work = binary.parent.parent
            self.assertEqual(binary.parent.name, "build")
            self.assertTrue((work / "Makefile").is_file())
            self.assertTrue((work / "grammar.json").is_file())
            self.assertTrue((binary.parent / "grammar.y").is_file())
            generated_cpp = binary.parent / "grammar.cpp"
            self.assertTrue(generated_cpp.is_file())
            original_mtime = binary.stat().st_mtime_ns
            self.assertEqual(BisonBackend(grammar).build(cache), binary)
            self.assertEqual(binary.stat().st_mtime_ns, original_mtime)
            generated_cpp.unlink()
            self.assertEqual(subprocess.run(["make", "-q"], cwd=work).returncode, 1)
            subprocess.run(["make", "--no-print-directory"], cwd=work, check=True, capture_output=True)
            self.assertTrue(generated_cpp.is_file())
            records = backend.parse_batch(binary, ["n + n * n", "n +"])
            self.assertEqual([record["status"] for record in records], [0, 1])
            _, spans, _ = backend.request("n + n * n")
            tree = backend.tree(records[0], "n + n * n", spans, resolve_ambiguity=False)
            self.assertEqual(tree.data, "_ambig")
            self.assertEqual(len(tree.children), 2)
