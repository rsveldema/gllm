"""Collect parser warnings so training diagnostics and visualizations report them."""

from __future__ import annotations

import json
import os
import re
import warnings
from datetime import datetime, timezone
from pathlib import Path

_WARNINGS: list[dict[str, str]] = []
_SOURCE_LITERAL = re.compile(r": source=(?P<source>.*)$")


def take_parser_warnings() -> list[dict[str, str]]:
    """Return and clear parser warnings recorded in this process."""
    recorded = list(_WARNINGS)
    _WARNINGS.clear()
    return recorded


def _warning_log_path() -> Path:
    override = os.environ.get("GLLM_PARSER_WARNING_LOG")
    if override:
        return Path(override)
    return Path(__file__).resolve().parents[2] / "parser_warnings.log"


def _record_warning(
    kind: str, message: str, *, language: str | None = None,
    text: str | None = None, error: str | None = None,
) -> dict[str, str]:
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "kind": kind,
        "language": language or "",
        "message": message,
        "text": text or "",
        "error": error or "",
    }
    _WARNINGS.append(record)
    try:
        path = _warning_log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    except OSError:
        pass
    return record


def record_tree_sitter_fallback(text: str, exc: Exception) -> str:
    message = (
        "C++ code grammar rejected the input; reverting to Tree-sitter "
        f"for {text.strip()[:80]!r}: {exc}"
    )
    warnings.warn(message, UserWarning, stacklevel=3)
    _record_warning(
        "tree_sitter_fallback", message, language="cpp", text=text, error=str(exc),
    )
    return message


def record_context_parse_fallback(field: str, text: str, exc: Exception) -> None:
    """Record that input text failed to parse and was kept without syntax."""
    _record_warning(
        "context_parse_fallback",
        f"input text [{field}] failed to parse; keeping tokens without syntax: {exc}",
        text=text,
        error=str(exc),
    )


_OVERFLOW_LOGGED_SOURCES: set[str] = set()


def _overflow_log_path() -> Path:
    override = os.environ.get("GLLM_COPY_OVERFLOW_LOG")
    if override:
        return Path(override)
    return Path(__file__).resolve().parents[2] / "copy_identifier_overflow.log"


def record_copy_candidate_overflow(
    source: str, limit: int,
    identifiers: list[tuple[str, int, bytes, bool]] | None = None,
) -> None:
    """Record that the context identifier list hit its copy-candidate slot limit.

    When the full scanned identifier list is given, append it once per source
    to the overflow log (JSON lines) for post-mortem analysis: each entry
    carries its stream label, byte offset, text, and slot (null when dropped).
    """
    _record_warning(
        "copy_candidate_overflow",
        f"{source}: context identifier list is full ({limit} copy candidate slots); "
        "remaining identifiers are dropped from copy candidates",
    )
    if not identifiers or source in _OVERFLOW_LOGGED_SOURCES:
        return
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "kind": "copy_candidate_overflow",
        "source": source,
        "limit": limit,
        "total": len(identifiers),
        "kept": sum(1 for _stream, _offset, _text, kept in identifiers if kept),
        "dropped": sum(1 for _stream, _offset, _text, kept in identifiers if not kept),
        "identifiers": [
            {
                "slot": index if kept else None,
                "stream": stream,
                "offset": offset,
                "text": text.decode("utf-8", errors="replace"),
            }
            for index, (stream, offset, text, kept) in enumerate(identifiers)
        ],
    }
    try:
        path = _overflow_log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    except OSError:
        return
    _OVERFLOW_LOGGED_SOURCES.add(source)


def _timeout_source(line: str) -> str:
    match = _SOURCE_LITERAL.search(line)
    if match is None:
        return ""
    literal = match["source"].strip()
    try:
        source = json.loads(literal)
    except ValueError:
        return literal
    return source if isinstance(source, str) else literal


def record_rearley_stderr(line: str) -> dict[str, str] | None:
    """Record an Earley parser stderr warning, including parse timeouts."""
    stripped = line.strip()
    if not stripped:
        return None
    if stripped.startswith("rearley warning:"):
        kind = "parse_timeout" if " parse exceeded " in stripped else "rearley_warning"
        return _record_warning(
            kind, stripped, language="rearley", text=_timeout_source(stripped), error=stripped,
        )
    return None
