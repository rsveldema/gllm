"""Parse English prose spans using the project's production rules."""

import csv
import re
from functools import lru_cache
from pathlib import Path

from lark import Tree

from .parser import GrammarParser, ParseError


_TYPO_CSV = Path(__file__).resolve().parents[2] / "grammars" / "typo_fixes.csv"
_WORD_FORMS_CSV = Path(__file__).resolve().parents[2] / "grammars" / "word_forms.csv"
_NORMALIZATIONS_CSV = Path(__file__).resolve().parents[2] / "grammars" / "prose_normalizations.csv"
_CLOCK_ABBREVIATION = re.compile(r"(?i)\b([ap])\.m\.")
# Dotted identifiers without spaces ("cli.log", "pyproject.toml") are file
# name mentions. The sentence grammar cannot parse a bare mid-sentence dot,
# so the patcher quotes them and the quoted-mention noun rule accepts them.
_FILE_NAME_MENTION = re.compile(
    r"(?<![\w.'-\\/])(?:[\w.-]+/)*[A-Za-z_][\w-]*(?:\.[A-Za-z_][\w-]*)+"
    r"(?:/[\w.-]+)*(?![\w'-])"
)
# A URL ("http://host.name.com/foo/bar") is a single mention; the sentence
# grammar cannot parse its dots, slashes, and colons, so the patcher quotes
# it like a file name. Trailing punctuation stays outside the quotes.
_URL_MENTION = re.compile(r"(?<![\w.-])[A-Za-z][A-Za-z0-9+.-]*://\S+")
# Regions inside a prose span that are not prose and must keep their case:
# quoted strings, file paths, and glob patterns.
_NON_PROSE_REGION = re.compile(
    r'"[^"\n]+"'
    r"|“[^”\n]+”"
    r"|(?:[A-Za-z]:)?[\\/]?(?:[\w.-]+[\\/])+\w[\w.-]*"
    r"|\*\.[A-Za-z][\w]*\??"
)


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


@lru_cache(maxsize=1)
def _word_forms() -> tuple[tuple[re.Pattern[str], str], ...] | None:
    """Load canonical word forms (case folds and synonym folds) for the patcher.

    Each row maps one exact surface form to its canonical form, so case
    variants and listed synonyms normalize before parsing and the grammar
    keeps a single terminal per concept.
    """
    if not _WORD_FORMS_CSV.exists():
        return None
    forms: list[tuple[re.Pattern[str], str]] = []
    with _WORD_FORMS_CSV.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            source = (row.get("from") or "").strip()
            target = (row.get("to") or "").strip()
            if source and target and source != target:
                pattern = re.compile(r"(?<!\w)" + re.escape(source) + r"(?!\w)")
                forms.append((pattern, target))
    return tuple(forms) or None


@lru_cache(maxsize=1)
def _prose_normalizations() -> tuple[tuple[re.Pattern[str], str], ...] | None:
    """Load contractions, informal phrases, and synonyms for pre-parse rewriting."""
    if not _NORMALIZATIONS_CSV.exists():
        return None
    forms: list[tuple[re.Pattern[str], str]] = []
    with _NORMALIZATIONS_CSV.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            source = (row.get("source") or "").strip().lower()
            target = (row.get("replacement") or "").strip().lower()
            if source and target and source != target:
                forms.append((
                    re.compile(r"(?<![a-z0-9])" + re.escape(source) + r"(?![a-z0-9])"),
                    target,
                ))
    forms.sort(key=lambda item: len(item[0].pattern), reverse=True)
    return tuple(forms) or None


def _match_case(match: re.Match[str], replacement: str) -> str:
    word = match.group()
    if word.isupper():
        return replacement.upper()
    if word[0].isupper():
        return replacement.capitalize()
    return replacement


def _lower_prose(text: str) -> str:
    """Lowercase a span while leaving non-prose regions (quotes, paths,
    globs) verbatim, so their case survives into the parse."""
    parts: list[str] = []
    position = 0
    for match in _NON_PROSE_REGION.finditer(text):
        parts.append(text[position:match.start()].lower())
        parts.append(match.group())
        position = match.end()
    parts.append(text[position:].lower())
    return "".join(parts)


def _patch_text(text: str) -> str:
    # Case carries no meaning for the prose grammar, so lower everything
    # except quoted strings, file paths, and globs: the grammar keeps only
    # lowercase terminals and prose case can never cause a parse failure.
    text = _lower_prose(
        text.replace("’", "'").replace("“", "").replace("”", "").replace('"', "")
    )
    normalizations = _prose_normalizations()
    if normalizations is not None:
        for pattern, target in normalizations:
            text = pattern.sub(target, text)
    # Canonical word forms (synonym folds from word_forms.csv) come next so
    # the grammar needs one terminal per concept.
    forms = _word_forms()
    if forms is not None:
        for pattern, target in forms:
            text = pattern.sub(target, text)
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
    text = _CLOCK_ABBREVIATION.sub(
        lambda match: match.group(1) + "m", text,
    )
    # Quote dotted file names last, so abbreviations ("p.m.") are already
    # folded away and cannot be mistaken for file name mentions.
    # URLs are quoted first, so the file-name pass never quotes the dotted
    # host of an already-quoted URL.
    text = _URL_MENTION.sub(_quote_mention, text)
    return _FILE_NAME_MENTION.sub(r"'\g<0>'", text)


def _quote_mention(match: re.Match[str]) -> str:
    # Leave sentence punctuation and closing brackets outside the quotes.
    mention = match.group().rstrip(".,;:!?'\"…)]}")
    return f"'{mention}'" + match.group()[len(mention):]


def english_spans(text: str) -> tuple[str, ...]:
    return tuple(filter(None, re.split(
        r"(?<!\b[A-Za-z]\.[A-Za-z]\.)(?<=[.!?])[ \t]+|\n+", _patch_text(text).strip(),
    )))


@lru_cache(maxsize=16384)
def english_syntax(text: str) -> tuple[Tree, ...]:
    trees = []
    for span in english_spans(text):
        try:
            forest = _english_parser().parse(span)
        except ParseError as exc:
            raise ParseError(f"English prose does not match the grammar: {span!r}") from exc
        trees.append(forest.to_annotated_tree(resolve_ambiguity=True))
    return tuple(trees)
