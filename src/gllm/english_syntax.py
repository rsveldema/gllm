"""Parse English prose spans using the project's production rules."""

import csv
import re
from functools import lru_cache
from pathlib import Path

from lark import Token, Tree

from .parser import GrammarParser, ParseError


_TYPO_CSV = Path(__file__).resolve().parents[2] / "grammars" / "typo_fixes.csv"
_CLOCK_ABBREVIATION = re.compile(r"(?i)\b([ap])\.m\.")


@lru_cache(maxsize=1)
def _english_parser() -> GrammarParser:
    grammar = Path(__file__).resolve().parents[2] / "grammars" / "simple_english.bnf"
    return GrammarParser.from_file(grammar)


@lru_cache(maxsize=1)
def _typo_fixes() -> tuple[re.Pattern[str], dict[str, str]] | None:
    """Load the from-to typo table, compiled into one word-boundary pattern."""
    if not _TYPO_CSV.exists():
        return None
    fixes: dict[str, str] = {}
    with _TYPO_CSV.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            source = (row.get("from") or "").strip()
            target = (row.get("to") or "").strip()
            if source and target and source.lower() != target.lower():
                fixes[source.lower()] = target
    if not fixes:
        return None
    pattern = re.compile(
        r"\b(?:" + "|".join(re.escape(source) for source in sorted(fixes, key=len, reverse=True)) + r")\b",
        re.IGNORECASE,
    )
    return pattern, fixes


def _match_case(match: re.Match[str], replacement: str) -> str:
    word = match.group()
    if word.isupper():
        return replacement.upper()
    if word[0].isupper():
        return replacement.capitalize()
    return replacement


def _patch_text(text: str) -> str:
    # Typo fixes come from grammars/typo_fixes.csv so common misspellings parse
    # without adding their word forms to the grammar.
    fixes = _typo_fixes()
    if fixes is not None:
        pattern, table = fixes
        text = pattern.sub(
            lambda match: _match_case(match, table[match.group().lower()]), text,
        )
    # Clock abbreviations end in periods, which the span splitter and the
    # sentence grammar would otherwise treat as sentence boundaries, so patch
    # them to plain words before parsing.
    return _CLOCK_ABBREVIATION.sub(
        lambda match: match.group(1).upper() + "M", text,
    )


def english_spans(text: str) -> tuple[str, ...]:
    return tuple(filter(None, re.split(
        r"(?<!\b[A-Z]\.[A-Z]\.)(?<=[.!?])[ \t]+|\n+", _patch_text(text).strip(),
    )))


@lru_cache(maxsize=16384)
def english_syntax(text: str) -> tuple[Tree, ...]:
    trees = []
    for span in english_spans(text):
        try:
            forest = _english_parser().parse(span)
        except ParseError:
            # Degrade to the largest parseable comma-separated fragments so a
            # single exotic clause does not discard the span's relations. The
            # enclosing Tree-sitter prose tree still represents this span.
            degraded = _degraded_span(span)
            if degraded is not None:
                trees.append(degraded)
            continue
        trees.append(forest.to_annotated_tree(resolve_ambiguity=True))
    return tuple(trees)


_FRAGMENT_SPLIT = re.compile(r"[,;]|\band\b|\bbut\b|\bor\b")


@lru_cache(maxsize=2048)
def _degraded_span(span: str) -> Tree | None:
    pieces = [piece for piece in _FRAGMENT_SPLIT.split(span) if piece.strip()]
    children: list[Tree | Token] = []
    for piece in pieces:
        text = piece.strip(" ,;.")
        if not text:
            continue
        try:
            children.append(_english_parser().parse(text).to_annotated_tree(resolve_ambiguity=True))
        except ParseError:
            children.append(Token("DEGRADED_TEXT", piece.strip() or piece))
    if not any(isinstance(child, Tree) for child in children):
        return None
    return Tree("degraded_sentence", children)
