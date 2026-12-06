import unittest
from pathlib import Path

from gllm import GrammarParser, ParseError
from gllm.tool_call import ToolCall, parse_tool_call


class ToolCallTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        grammar = Path(__file__).resolve().parents[1] / "grammars" / "tool_call.bnf"
        cls.parser = GrammarParser.from_file([grammar])

    def test_decodes_nested_json_and_escaped_strings(self) -> None:
        request = r'<tool>{"arguments":{"values":[true,null,-1.2e3,"<\/tool>"]},"name":"demo"}</tool>'
        self.assertEqual(
            parse_tool_call(request, self.parser),
            ToolCall("demo", {"values": [True, None, -1200, "</tool>"]}),
        )

    def test_requires_one_complete_call(self) -> None:
        request = '<tool>{"name":"demo","arguments":{}}</tool>'
        for invalid in (request + request, request.removesuffix("</tool>")):
            with self.subTest(invalid=invalid), self.assertRaises(ParseError):
                parse_tool_call(invalid, self.parser)

    def test_validates_envelope_and_rejects_duplicate_keys(self) -> None:
        for payload in (
            '{"name":"demo","arguments":[]}',
            '{"name":"demo","arguments":{"x":1,"x":2}}',
            '{"name":"demo","arguments":{},"extra":true}',
        ):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                parse_tool_call(f"<tool>{payload}</tool>", self.parser)
