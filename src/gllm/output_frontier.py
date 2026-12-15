"""Incremental frontier tracking over emitted answer text.

Tree-sitter fragments only parse completed units, so mid-answer state — an
unclosed JSON object, a string still being written, the block a Python body
belongs to — is invisible to the ``answer_syntax`` relation exactly when the
next token depends on it.  This scanner is total on any prefix: it tracks open
delimiters, string and comment state, tool-call envelopes, and (for Python)
indentation.  ``train.py`` turns the open entries into ``frontier_*`` edges
from the token that opened each entry to every later prediction slot, with the
nesting depth as the edge payload.
"""

from __future__ import annotations

import codecs

# Columns per tab character when measuring indentation.
TAB_COLUMNS = 8

# Open entries beyond this depth are ignored, keeping payloads and state
# bounded on pathological input.
MAX_DEPTH = 32

_BRACKET_KINDS = {"{": "object", "[": "array", "(": "paren"}
# A closer pops the most recent matching entry; entries opened inside it are
# treated as implicitly closed (recovery on mismatched input).
_CLOSERS = {"}": "object", "]": "array", ")": "paren"}
_SCOPE_KEYWORDS = frozenset({"class", "struct", "namespace", "impl", "interface", "enum", "mod"})
_HASH_COMMENTS = frozenset({"python", "bash"})
_SLASH_COMMENTS = frozenset({"cpp", "c", "java", "rust"})
_TOOL_START = "<tool>"
_TOOL_END = "</tool>"


class OutputFrontier:
    """Tracks which constructs are still open in emitted answer text.

    ``stack`` holds one kind per open entry in nesting order, outermost first:
    ``"object"``, ``"array"``, ``"paren"``, ``"string"``, or ``"scope"`` (a
    brace opened by a scope keyword such as ``class`` or ``namespace``).
    Feeding text is incremental and never fails: unmatched closers are
    ignored, over-deep nesting is capped, and invalid UTF-8 decodes with
    replacements.  In prose (``language=None``) quotes are inert so
    apostrophes cannot open phantom strings; the ``<tool>`` envelope always
    activates JSON string tracking.  Indentation is measured on every line
    but only reported through ``indent_level`` while ``tracks_indent``.
    """

    def __init__(self, language: str | None = None) -> None:
        self.stack: list[str] = []
        self.indent_level = 0
        self._language = language
        self._strings_active = language is not None
        self._json = False
        self._quote: str | None = None
        self._escape = False
        self._comment: str | None = None
        self._block_comment_star = False
        self._slash = False
        self._words: list[str] = []
        self._word: list[str] = []
        self._indent_stack: list[int] = []
        self._line_columns = 0
        self._line_has_content = False
        self._tail = ""
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")

    @property
    def tracks_indent(self) -> bool:
        return self._language == "python"

    def set_language(self, language: str | None) -> None:
        """Refine the language as fragment detection resolves it."""
        self._language = language
        if not self._json:
            self._strings_active = language is not None

    def feed_bytes(self, piece: bytes) -> None:
        self.feed(self._decoder.decode(piece))

    def feed(self, text: str) -> None:
        combined = self._tail + text
        self._tail = combined[-len(_TOOL_END):]
        self._track_tool_envelope(combined)
        for char in text:
            self._feed_char(char)

    def _track_tool_envelope(self, text: str) -> None:
        index = 0
        while True:
            start = text.find(_TOOL_START, index)
            if start < 0:
                return
            self._json = True
            self._strings_active = True
            index = start + len(_TOOL_START)
            end = text.find(_TOOL_END, index)
            if end < 0:
                return
            self._json = False
            self._strings_active = self._language is not None
            index = end + len(_TOOL_END)

    def _feed_char(self, char: str) -> None:
        if self._comment == "line":
            if char == "\n":
                self._comment = None
                self._start_line()
            return
        if self._comment == "block":
            if char == "/" and self._block_comment_star:
                self._comment = None
            self._block_comment_star = char == "*"
            return
        if self._quote is not None:
            if self._escape:
                self._escape = False
            elif char == "\\":
                self._escape = True
            elif char == self._quote:
                self._quote = None
                self.stack.pop()
            return
        if char == "\n":
            self._start_line()
            return
        if char in " \t":
            if not self._line_has_content:
                self._line_columns = (
                    self._line_columns - self._line_columns % TAB_COLUMNS + TAB_COLUMNS
                    if char == "\t" else self._line_columns + 1
                )
            self._flush_word()
            return
        if char == "#" and (not self._line_has_content or self._language in _HASH_COMMENTS):
            self._flush_word()
            self._comment = "line"
            return
        if not self._line_has_content:
            self._line_has_content = True
            self._commit_indent()
        if char == "/" and self._language in _SLASH_COMMENTS:
            if self._slash:
                self._slash = False
                self._comment = "line"
            else:
                self._slash = True
            return
        if char == "*" and self._slash and self._language in _SLASH_COMMENTS:
            self._slash = False
            self._comment = "block"
            return
        self._slash = False
        if char.isalnum() or char == "_":
            self._word.append(char)
            return
        self._flush_word()
        if char == "{":
            self._push("scope" if self._scope_opener() else "object")
        elif char in _BRACKET_KINDS:
            self._push(_BRACKET_KINDS[char])
        elif char in _CLOSERS:
            self._pop(_CLOSERS[char], brace=char == "}")
        elif self._strings_active and (
            char == '"' or (char == "'" and not self._json)
        ):
            self._push("string")
            self._quote = char

    def _push(self, kind: str) -> None:
        if len(self.stack) < MAX_DEPTH:
            self.stack.append(kind)

    def _pop(self, kind: str, *, brace: bool = False) -> None:
        # A scope entry is still a brace: "}" closes both kinds.
        kinds = {"object", "scope"} if brace else {kind}
        for index in range(len(self.stack) - 1, -1, -1):
            if self.stack[index] in kinds:
                if "string" in self.stack[index:]:
                    self._quote = None
                    self._escape = False
                del self.stack[index:]
                return

    def _scope_opener(self) -> bool:
        self._flush_word()
        return any(word in _SCOPE_KEYWORDS for word in self._words)

    def _flush_word(self) -> None:
        if self._word:
            self._words.append("".join(self._word))
            del self._words[:-2]
            self._word.clear()

    def _start_line(self) -> None:
        self._flush_word()
        self._slash = False
        self._line_columns = 0
        self._line_has_content = False

    def _commit_indent(self) -> None:
        columns = self._line_columns
        while self._indent_stack and columns < self._indent_stack[-1]:
            self._indent_stack.pop()
        # Top level (columns 0, or equal to the previous level) opens nothing.
        top = self._indent_stack[-1] if self._indent_stack else 0
        if columns > top:
            self._indent_stack.append(columns)
        self.indent_level = len(self._indent_stack)
