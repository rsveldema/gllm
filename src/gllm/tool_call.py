"""Parse tagged tool requests and tool replies into structured results."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .completion_syntax import parse_tree, tool_payload
from .parser import ParseError


TOOL_REPLY_PREFIX = "<reply>"
TOOL_REPLY_SUFFIX = "</reply>"

@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, object]


def _unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate tool call key: {key}")
        result[key] = value
    return result


def parse_tool_call(text: str) -> ToolCall:
    source = tool_payload(text)
    parse_tree(source, "json")
    try:
        payload = json.loads(source, object_pairs_hook=_unique_keys)
    except json.JSONDecodeError as exc:
        raise ParseError(str(exc)) from exc
    if not isinstance(payload, dict) or payload.keys() != {"name", "arguments"}:
        raise ValueError("tool calls require exactly name and arguments")
    if not isinstance(payload["name"], str) or not payload["name"]:
        raise ValueError("tool name must be a nonempty string")
    if not isinstance(payload["arguments"], dict):
        raise ValueError("tool arguments must be a JSON object")
    return ToolCall(payload["name"], payload["arguments"])


@dataclass(frozen=True)
class ToolReply:
    """Result of a tool run, written back to the model as a reply envelope."""

    stdout: str
    stderr: str
    return_code: int

    def envelope(self) -> str:
        return (
            f"{TOOL_REPLY_PREFIX}<stdout>{self.stdout}</stdout>"
            f"<stderr>{self.stderr}</stderr><code>{self.return_code}</code>{TOOL_REPLY_SUFFIX}"
        )


_REPLY_ENVELOPE = re.compile(
    r"<reply><stdout>(?P<stdout>(?:(?!</stdout>).)*)</stdout>"
    r"<stderr>(?P<stderr>(?:(?!</stderr>).)*)</stderr><code>(?P<code>-?[0-9]+)</code></reply>",
    re.DOTALL,
)


def parse_tool_reply(text: str) -> ToolReply:
    source = text.strip()
    match = _REPLY_ENVELOPE.fullmatch(source)
    if match is None:
        raise ParseError(
            "expected one complete <reply> envelope with stdout, stderr, and code sections"
        )
    return ToolReply(match["stdout"], match["stderr"], int(match["code"]))
