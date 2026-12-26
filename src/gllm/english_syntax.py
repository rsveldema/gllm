"""Parse English prose spans using the project's production rules."""

import csv
import re
from functools import lru_cache
from pathlib import Path

from lark import Token, Tree

from .parser import GrammarParser, ParseError

_TYPO_CSV = Path(__file__).resolve().parents[2] / "grammars" / "typo_fixes.csv"
_WORD_FORMS_CSV = Path(__file__).resolve().parents[2] / "grammars" / "word_forms.csv"
_NORMALIZATIONS_CSV = Path(__file__).resolve().parents[2] / "grammars" / "prose_normalizations.csv"
_CLOCK_ABBREVIATION = re.compile(r"(?i)\b([ap])\.m\.")
_TITLE_ABBREVIATION = re.compile(r"(?i)\b(mr|mrs|ms)\.(?=\s|$)")
_LEADING_INDENTATION = re.compile(r"(?m)^[ \t]+")


def normalize_indentation(text: str) -> str:
    """Fold each run of four leading spaces into one tab."""
    return _LEADING_INDENTATION.sub(
        lambda match: match.group().replace("    ", "\t"), text,
    )
# Dotted identifiers without spaces ("cli.log", "pyproject.toml") are file
# name mentions. The sentence grammar cannot parse a bare mid-sentence dot,
# so the patcher quotes them and the quoted-mention noun rule accepts them.
# The base name may start with a digit (03-dialogue) but extensions must
# start with a letter, so decimals such as 3.14 stay unquoted prose.
_FILE_NAME_MENTION = re.compile(
    r"(?<![\w.'-\\/])(?:/?[\w.-]+/)*[A-Za-z0-9_][\w-]*(?:\.[A-Za-z_][\w-]*)+"
    r"(?:/[\w.-]+)*(?![\w'/\\-])"
)
# Paths need not have a dotted extension: generated workspace questions use
# extensionless names such as Makefile and directory names such as
# rearley/examples/prose_reading_1/questions. Match the complete token so a
# dotfile at the end is quoted together with its parent directories.
# A slash token that starts with a digit ("2/3") is a fraction, not a path;
# _quote_path_mention leaves it unquoted so the grammar parses it as
# arithmetic. Paths start with a file name, "/", or "./".
_PATH_MENTION = re.compile(
    r"(?<![\w.'-\\/])(?:[A-Za-z]:)?[\\/]?"
    r"(?:[A-Za-z0-9_.-]+[\\/])+[A-Za-z0-9_.-]+"
    r"(?![\w'/\\-])"
)
# A Windows path ("d:\\snapshots\\engine\\notes.css") uses backslash
# separators, which no grammar terminal accepts; normalize the separators to
# forward slashes so the file-name rule quotes the whole path.
_WINDOWS_PATH = re.compile(r"(?<![\w.-])[A-Za-z]:(?:\\[\w.-]+)+")
# A dotted selector or dotfile (".harbor.color", ".build.lock", ".env") is
# a single mention. Do not start in the middle of a path or a quoted span.
_DOT_SELECTOR = re.compile(
    r"(?<![\w.'-\\/])\.[A-Za-z0-9_][\w-]*"
    r"(?:\.[A-Za-z0-9_][\w-]*)*(?![\w'/\\-])"
)
# A glob or regex fragment ("tmp*_test*", "^dependencies\s*=", "todo|fixme")
# carries metacharacters no prose terminal accepts. Word-adjacent stars and
# internal question marks keep spaced arithmetic and sentence punctuation
# untouched.
_PATTERN_TOKEN = re.compile(r"\S+")
_PATTERN_META = re.compile(r"[\\^$|\[\]]|(?<=\S)\*|\*(?=\S)|\?(?=[\w?])")
_INLINE_CALL = re.compile(r"\b[a-z_][a-z0-9_]*\([^()\n]*\)")
_INLINE_INTEGER = r"-?(?:0[xX][0-9a-fA-F]+|0[oO][0-7]+|0[bB][01]+|[0-9]+)"
_INLINE_LIST = re.compile(
    r"\[\s*(?:" + _INLINE_INTEGER + r"\s*(?:,\s*" + _INLINE_INTEGER + r"\s*)*)?\]"
    r"(?:\[" + _INLINE_INTEGER + r"\])?"
)
# A URL ("http://host.name.com/foo/bar") is a single mention; the sentence
# grammar cannot parse its dots, slashes, and colons, so the patcher quotes
# it like a file name. Trailing punctuation stays outside the quotes.
_URL_MENTION = re.compile(r"(?<![\w.-])[A-Za-z][A-Za-z0-9+.-]*://\S+")
# Currency amounts are single mentions; the prose grammar has no dollar or
# euro terminals, and the regex-fragment quoter would swallow the rest of a
# sentence after a leading "$".
_CURRENCY_AMOUNT = re.compile(
    r"[$€£¥](?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:/[A-Za-z]+)?"
)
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
def _prose_normalizations() -> (
    tuple[re.Pattern[str], dict[str, str], frozenset[str], tuple[str, ...]] | None
):
    """Load contractions, informal phrases, and synonyms for pre-parse rewriting."""
    if not _NORMALIZATIONS_CSV.exists():
        return None
    replacements: dict[str, str] = {}
    with _NORMALIZATIONS_CSV.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            source = (row.get("source") or "").strip().lower()
            target = (row.get("replacement") or "").lower()
            if source and target.strip() and source != target.strip():
                replacements[source] = target
    if not replacements:
        return None
    sources = sorted(replacements, key=len, reverse=True)
    alternatives = []
    for source in sources:
        prefix = r"(?<![a-z0-9])" if source[0].isalnum() else ""
        suffix = r"(?![a-z0-9])" if source[-1].isalnum() else ""
        alternatives.append(prefix + re.escape(source) + suffix)
    pattern = re.compile("|".join(f"(?:{alternative})" for alternative in alternatives))
    # Prefilters for _patch_text: a substitution can only fire when a source
    # appears in the text as a substring, and only when its first word does,
    # so both checks are necessary conditions that skip the expensive
    # 1800-alternative pattern for texts no source can match.
    triggers = frozenset(source.split()[0] for source in replacements)
    return pattern, replacements, triggers, tuple(replacements)


@lru_cache(maxsize=1)
def prose_patch_sources() -> frozenset[str]:
    """Return surface words rewritten by the prose patcher tables.

    Generated identifiers must avoid these words so the prose patcher cannot
    replace them before the grammar sees the prompt.
    """
    words: set[str] = set()
    if _NORMALIZATIONS_CSV.exists():
        with _NORMALIZATIONS_CSV.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                source = (row.get("source") or "").strip().lower()
                target = (row.get("replacement") or "").strip().lower()
                if source and target and source != target:
                    words.add(source)
    if _WORD_FORMS_CSV.exists():
        with _WORD_FORMS_CSV.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                source = (row.get("from") or "").strip().lower()
                target = (row.get("to") or "").strip().lower()
                if source and target and source != target:
                    words.add(source)
    if _TYPO_CSV.exists():
        with _TYPO_CSV.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                source = (row.get("from") or "").strip().lower()
                target = (row.get("to") or "").strip().lower()
                if source and target and source != target:
                    words.add(source)
    return frozenset(words)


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
    text = normalize_indentation(text)
    # Case carries no meaning for the prose grammar, so lower everything
    # except quoted strings, file paths, and globs: the grammar keeps only
    # lowercase terminals and prose case can never cause a parse failure.
    text = _lower_prose(
        text.replace("’", "'").replace("“", "").replace("”", "").replace('"', "")
        .replace("—", ", ")
        .replace("`", "'")
    )
    normalizations = _prose_normalizations()
    if normalizations is not None:
        pattern, replacements, triggers, sources = normalizations
        if any(trigger in text for trigger in triggers) and any(
            source in text for source in sources
        ):
            text = pattern.sub(lambda match: replacements[match.group()], text)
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
    text = _TITLE_ABBREVIATION.sub(lambda match: match.group(1), text)
    # Quote dotted file names last, so abbreviations ("p.m.") are already
    # folded away and cannot be mistaken for file name mentions.
    # URLs are quoted first, so the file-name pass never quotes the dotted
    # host of an already-quoted URL.
    text = _sub_unquoted(_URL_MENTION, _quote_mention, text)
    text = _sub_unquoted(_CURRENCY_AMOUNT, _quote_mention, text)
    text = _sub_unquoted(_WINDOWS_PATH, _quote_mention, text)
    text = _quote_code_blocks(text)
    text = _quote_pattern_tokens(text)
    # Quote complete paths before looking for dotted names or dot selectors.
    # Otherwise only the final component is quoted, leaving the parent path
    # outside the mention and producing malformed text such as
    # "build/hash/'.build.lock'".
    text = _sub_unquoted(_PATH_MENTION, _quote_path_mention, text)
    text = _FILE_NAME_MENTION.sub(_quote_file_mention, text)
    return _sub_unquoted(_DOT_SELECTOR, _quote_mention, text)


_INITIALISM = re.compile(r"(?:[a-z]\.)+[a-z]")


def _quote_path_mention(match: re.Match[str]) -> str:
    # A slash token that starts with a digit ("2/3", "12/18") is a fraction,
    # not a path: paths start with a file name, "/", or "./". Leave fractions
    # unquoted so the grammar parses them as arithmetic expressions.
    if match.group()[0].isdigit():
        return match.group()
    return _quote_mention(match)


def _quote_file_mention(match: re.Match[str]) -> str:
    mention = match.group()
    if _inside_single_quotes(match.string, match.start()):
        return mention
    if (
        _INITIALISM.fullmatch(mention)
        and match.end() < len(match.string)
        and match.string[match.end()] == "."
    ):
        return mention
    return _quote_mention(match)


def _inside_single_quotes(text: str, position: int) -> bool:
    """Return whether *position* is inside a single-quoted mention.

    Apostrophes in contractions and possessives are not mention delimiters.
    The other quote characters have already been normalized to single quotes
    by `_patch_text`.
    """
    quoted = False
    for index, char in enumerate(text[:position]):
        if char != "'":
            continue
        previous = text[index - 1] if index else ""
        following = text[index + 1] if index + 1 < len(text) else ""
        if previous.isalnum() and following.isalnum():
            continue
        quoted = not quoted
    return quoted


def _sub_unquoted(
    pattern: re.Pattern[str], replacement, text: str,
) -> str:
    """Apply a mention substitution without rewriting quoted spans."""
    def replace(match: re.Match[str]) -> str:
        if _inside_single_quotes(match.string, match.start()):
            return match.group()
        return replacement(match)

    return pattern.sub(replace, text)


def _quote_code_blocks(text: str) -> str:
    parts: list[str] = []
    position = 0
    index = 0
    while True:
        brace = text.find("{", index)
        if brace < 0:
            break
        depth = 0
        quote = ""
        escaped = False
        end = brace
        while end < len(text):
            char = text[end]
            if quote:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == quote:
                    quote = ""
            elif char in "'\"":
                quote = char
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    break
            end += 1
        if depth != 0:
            break
        inner = text[brace + 1:end]
        boundary = max(text.rfind(mark, 0, brace) for mark in (".", "!", "?", "\n"))
        start = boundary + 1
        while start < brace and text[start].isspace():
            start += 1
        header = text[start:brace].strip()
        code_like = (
            ";" in inner
            or "(" in inner
            or "return" in inner
            or ";" in header
            or bool(re.search(r"\b(?:class|struct|def|fn|function)\b", header))
        )
        if code_like and not _inside_single_quotes(text, start):
            code_end = end + 1
            if code_end < len(text) and text[code_end] == ";":
                code_end += 1
            parts.append(text[position:start])
            parts.append("'" + text[start:code_end] + "'")
            position = code_end
            index = code_end
            continue
        index = end + 1
    parts.append(text[position:])
    return "".join(parts)


def _quote_pattern_tokens(text: str) -> str:
    """Quote glob/regex fragments ("tmp*_test*", "^to subtract") as mentions.

    A regex fragment (^..., escapes, alternation) may span words, so its quote
    runs to the end of the span; a trailing prepositional file mention
    ("in 'src/models.py'.") stays outside because the templates place the
    pattern last. A bare glob token is quoted on its own.
    """
    suffix = re.search(r"\s+(?:in|under|inside|within|on|of|for) '[^']+'\W*$", text)
    if suffix:
        head, tail = text[:suffix.start()], text[suffix.start():]
    else:
        head, tail = text, ""
    protected = [
        match.span()
        for pattern in (_INLINE_CALL, _INLINE_LIST)
        for match in pattern.finditer(head)
    ]
    for match in _PATTERN_TOKEN.finditer(head):
        if _inside_single_quotes(head, match.start()):
            continue
        if any(start <= match.start() < end for start, end in protected):
            continue
        token = match.group()
        if "'" in token or not _PATTERN_META.search(token):
            continue
        if token.startswith("^") or re.search(r"[\\$|\[\]]", token):
            quoted = head[match.start():].rstrip()
            return (
                head[:match.start()] + _quote_pattern_mention(re.match(r"\S.*", quoted))
                + (" " if head[match.start() + len(quoted):] else "")
                + tail
            )
        return (
            head[:match.start()] + _quote_pattern_mention(match)
            + head[match.end():] + tail
        )
    return text


def _quote_pattern_mention(match: re.Match[str]) -> str:
    # Regex brackets and braces belong to the pattern; only sentence
    # punctuation stays outside the mention quotes.
    mention = match.group().rstrip(".,;:!?")
    return f"'{mention}'" + match.group()[len(mention):]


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
            if forest.errors:
                raise ParseError("prose required token deletion")
        except ParseError as exc:
            raise ParseError(f"English prose does not match the grammar: {span!r}") from exc
        trees.append(forest.to_annotated_tree(resolve_ambiguity=True))
    return tuple(trees)


@lru_cache(maxsize=16384)
def unfinished_english_syntax(text: str) -> tuple[Tree, ...]:
    """Parse prose being generated, retaining syntax before an unfinished tail.

    Completed spans remain strict.  For the last span, generation may have
    stopped anywhere inside a sentence, so retain the longest prefix accepted
    by the prose grammar and represent only the unparsed suffix as a recovery
    token.  This exposes relations from the accepted prefix without inventing
    words that the model has not generated.
    """
    spans = english_spans(text)
    trees: list[Tree] = []
    for span_index, span in enumerate(spans):
        try:
            trees.append(
                _english_parser().parse(span).to_annotated_tree(resolve_ambiguity=True)
            )
            continue
        except ParseError:
            if span_index != len(spans) - 1:
                raise ParseError(f"English prose does not match the grammar: {span!r}")

        boundaries = [match.start() for match in re.finditer(r"\s+|[,;:]", span)]
        for boundary in reversed(boundaries):
            prefix = span[:boundary].rstrip()
            if not prefix:
                continue
            try:
                tree = _english_parser().parse(prefix).to_annotated_tree(
                    resolve_ambiguity=True,
                )
            except ParseError:
                continue
            suffix_start = len(prefix)
            suffix = span[suffix_start:]
            recovery = Token(
                "PROSE_UNFINISHED", suffix,
                start_pos=suffix_start, end_pos=len(span),
            )
            trees.append(Tree("prose_unfinished", [tree, recovery]))
            break
        else:
            trees.append(Tree("prose_unfinished", [Token(
                "PROSE_UNFINISHED", span, start_pos=0, end_pos=len(span),
            )]))
    return tuple(trees)
