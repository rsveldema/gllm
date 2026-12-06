import unittest

from gllm import ParseError
from gllm.tool_call import ToolCall, parse_tool_call


class ToolCallTests(unittest.TestCase):
    def test_decodes_nested_json_and_escaped_strings(self) -> None:
        request = r'<tool>{"arguments":{"values":[true,null,-1.2e3,"<\/tool>"]},"name":"demo"}</tool>'
        self.assertEqual(
            parse_tool_call(request),
            ToolCall("demo", {"values": [True, None, -1200, "</tool>"]}),
        )

    def test_requires_one_complete_call(self) -> None:
        request = '<tool>{"name":"demo","arguments":{}}</tool>'
        for invalid in (request + request, request.removesuffix("</tool>")):
            with self.subTest(invalid=invalid), self.assertRaises(ParseError):
                parse_tool_call(invalid)

    def test_validates_envelope_and_rejects_duplicate_keys(self) -> None:
        for payload in (
            '{"name":"demo","arguments":[]}',
            '{"name":"demo","arguments":{"x":1,"x":2}}',
            '{"name":"demo","arguments":{},"extra":true}',
        ):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                parse_tool_call(f"<tool>{payload}</tool>")
