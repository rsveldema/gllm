import unittest
from pathlib import Path

from gllm import GrammarParser, ParseError
from gllm.stack_trace import parse_stack_trace

ROOT = Path(__file__).resolve().parents[1]
import pytest

pytestmark = pytest.mark.smoke


class StackTraceParserTests(unittest.TestCase):
    def test_parses_frames_exception_and_failure_location(self) -> None:
        trace = parse_stack_trace(
            'Traceback (most recent call last):\n'
            '  File "app.py", line 5, in main\n'
            '    return load(cache, "missing")\n'
            '  File "app.py", line 2, in load\n'
            '    return cache[key]\n'
            "KeyError: 'missing'\n"
        )
        self.assertEqual(
            [(frame.function, frame.line) for frame in trace.frames],
            [("main", 5), ("load", 2)],
        )
        self.assertEqual(trace.exception_type, "KeyError")
        self.assertEqual(trace.exception_message, "'missing'")
        self.assertEqual(trace.exception, "KeyError: 'missing'")
        failure = trace.failure_frame
        self.assertIsNotNone(failure)
        assert failure is not None
        self.assertEqual(failure.filename, "app.py")
        self.assertEqual(failure.function, "load")
        self.assertEqual(failure.code, "return cache[key]")
        self.assertIsNone(failure.column)

    def test_parses_syntax_error_caret_column(self) -> None:
        trace = parse_stack_trace(
            '  File "/tmp/bad.py", line 1\n'
            "    def foo(:\n"
            "            ^\n"
            "SyntaxError: invalid syntax\n"
        )
        self.assertEqual(trace.exception_type, "SyntaxError")
        self.assertEqual(trace.exception_message, "invalid syntax")
        self.assertEqual(len(trace.frames), 1)
        failure = trace.failure_frame
        self.assertIsNotNone(failure)
        assert failure is not None
        self.assertIsNone(failure.function)
        self.assertEqual(failure.code, "def foo(:")
        self.assertEqual(failure.column, 9)

    def test_preserves_chained_exceptions_in_order(self) -> None:
        trace = parse_stack_trace(
            'Traceback (most recent call last):\n'
            '  File "x.py", line 10, in f\n'
            "    a()\n"
            "ValueError: first\n"
            "\n"
            "During handling of the above exception, another exception occurred:\n"
            "\n"
            'Traceback (most recent call last):\n'
            '  File "x.py", line 20, in g\n'
            "    b()\n"
            "TypeError: second\n"
        )
        self.assertEqual(trace.exception, "TypeError: second")
        self.assertEqual([item.exception for item in trace.chained], ["ValueError: first"])
        self.assertEqual(trace.failure_frame.function if trace.failure_frame else None, "g")

    def test_stack_trace_grammar_parses_directly(self) -> None:
        parser = GrammarParser.from_file(ROOT / "grammars" / "python_stack_trace.bnf")
        tree = parser.parse(
            'Traceback (most recent call last):\n'
            '  File "app.py", line 2, in load\n'
            '    return cache[key]\n'
            "KeyError: 'missing'\n"
        ).to_annotated_tree(resolve_ambiguity=True)
        self.assertEqual(str(tree.data), "python_stack_trace")
        self.assertTrue(list(tree.find_data("frame")))
        self.assertTrue(list(tree.find_data("exception_line")))

    def test_rejects_non_stack_trace_text(self) -> None:
        with self.assertRaisesRegex(ParseError, "not a Python stack trace"):
            parse_stack_trace("hello world\n")


if __name__ == "__main__":
    unittest.main()
