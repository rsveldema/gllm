"""Parse English prose spans using the project's production rules."""

import re
from functools import lru_cache
from pathlib import Path

from lark import Tree

from .parser import GrammarParser, ParseError


@lru_cache(maxsize=1)
def _english_parser() -> GrammarParser:
    grammar = Path(__file__).resolve().parents[2] / "grammars" / "simple_english.bnf"
    return GrammarParser.from_file(grammar)


def english_spans(text: str) -> tuple[str, ...]:
    return tuple(filter(None, re.split(
        r"(?<!\b[A-Z]\.[A-Z]\.)(?<=[.!?])[ \t]+|\n+", text.strip(),
    )))


@lru_cache(maxsize=2048)
def english_syntax(text: str) -> tuple[Tree, ...]:
    trees = []
    for span in english_spans(text):
        try:
            forest = _english_parser().parse(span)
        except ParseError:
            # The enclosing Tree-sitter prose tree still represents this span.
            continue
        trees.append(forest.to_annotated_tree(resolve_ambiguity=True))
    return tuple(trees)
