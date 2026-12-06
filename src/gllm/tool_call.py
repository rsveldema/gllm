"""Parse tagged tool requests into a name and a JSON argument object."""

from __future__ import annotations

import json
from dataclasses import dataclass

from .parser import GrammarParser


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


def parse_tool_call(text: str, parser: GrammarParser) -> ToolCall:
    text = text.strip()
    parser.parse(text)
    payload = json.loads(
        text.removeprefix("<tool>").removesuffix("</tool>"),
        object_pairs_hook=_unique_keys,
    )
    if payload.keys() != {"name", "arguments"}:
        raise ValueError("tool calls require exactly name and arguments")
    if not isinstance(payload["name"], str) or not payload["name"]:
        raise ValueError("tool name must be a nonempty string")
    if not isinstance(payload["arguments"], dict):
        raise ValueError("tool arguments must be a JSON object")
    return ToolCall(payload["name"], payload["arguments"])
