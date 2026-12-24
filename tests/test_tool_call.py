import unittest

from gllm import ParseError
from gllm.tool_call import ToolCall, ToolReply, parse_tool_call, parse_tool_reply
import pytest

pytestmark = pytest.mark.smoke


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
            '{"name":"demo","arguments":{"x":1,"x":2}}',
            '{"name":"demo","arguments":{},"extra":true}',
        ):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                parse_tool_call(f"<tool>{payload}</tool>")
        with self.assertRaises(TypeError):
            parse_tool_call('<tool>{"name":"demo","arguments":[]}</tool>')


class ToolReplyTests(unittest.TestCase):
    def test_decodes_sections_and_keeps_markup_in_payloads(self) -> None:
        envelope = (
            "<reply><stdout>a</stdout><stderr>b</c> &amp; d</stderr><code>-2</code></reply>"
        )
        self.assertEqual(
            parse_tool_reply(envelope),
            ToolReply("a", "b</c> &amp; d", -2),
        )

    def test_allows_empty_streams_and_multiline_output(self) -> None:
        self.assertEqual(
            parse_tool_reply("<reply><stdout>one\ntwo</stdout><stderr></stderr><code>0</code></reply>"),
            ToolReply("one\ntwo", "", 0),
        )
        self.assertEqual(
            parse_tool_reply("<reply><stdout></stdout><stderr></stderr><code>0</code></reply>"),
            ToolReply("", "", 0),
        )

    def test_envelope_round_trips(self) -> None:
        for reply in (ToolReply("", "", 0), ToolReply("out", "err", 1), ToolReply("a<b>", "", -13)):
            with self.subTest(reply=reply):
                self.assertEqual(parse_tool_reply(reply.envelope()), reply)

    def test_requires_one_complete_envelope(self) -> None:
        envelope = "<reply><stdout>ok</stdout><stderr></stderr><code>0</code></reply>"
        for invalid in (
            envelope + envelope,
            envelope.removesuffix("</reply>"),
            "<reply><stdout>ok</stdout><code>0</code></reply>",
            "<reply><stdout>ok</stdout><stderr></stderr><code>x</code></reply>",
            "<reply><stdout>ok</stdout><stderr></stderr><code>0</code></reply> trailing",
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ParseError):
                parse_tool_reply(invalid)
