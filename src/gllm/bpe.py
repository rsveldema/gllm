"""Reversible byte-level BPE for answer target and copy vocabulary."""

import itertools
import re
from collections import Counter
from collections.abc import Iterable
from functools import lru_cache

_CHUNKS = re.compile(r"\s+|\w+|[^\w\s]")
# Chunks that contain a digit (a number, or an identifier such as "x2") must stay
# digit-by-digit: merged number tokens let the model answer an unseen question by
# recalling a familiar whole-number token instead of copying the input digits.
# UTF-8 continuation bytes are all >= 0x80, so this byte test cannot split a
# multi-byte character.
_DIGIT_BYTES = frozenset(range(ord("0"), ord("9") + 1))
TOOL_TEMPLATE_TOKENS = (
    ("gllm_tool_open", b"<tool>"), ("gllm_tool_close", b"</tool>"),
    ("gllm_json_object_open", b"{"), ("gllm_json_object_close", b"}"),
    ("gllm_json_array_open", b"["), ("gllm_json_array_close", b"]"),
    ("gllm_json_colon", b":"), ("gllm_json_comma", b","), ("gllm_json_quote", b'"'),
    ("gllm_json_key_name", b'"name"'),
    ("gllm_json_key_arguments", b'"arguments"'),
    ("gllm_json_key_args", b'"args"'),
    ("gllm_json_key_expression", b'"expression"'),
    ("gllm_json_key_field", b'"field"'),
    ("gllm_json_key_new", b'"new"'), ("gllm_json_key_old", b'"old"'),
    ("gllm_json_key_path", b'"path"'), ("gllm_json_key_pattern", b'"pattern"'),
    ("gllm_json_key_context", b'"context"'),
)
_TOOL_STRING = re.compile(r'"(?:\\.|[^"\\])*"')
FORK_TOKENS = (
    ("gllm_fork_open", b"<fork>"),
    ("gllm_fork_close", b"</fork>"),
    ("gllm_join", b"<join>"),
)
PAUSE_TOKEN_LABEL = "gllm_pause"
PAUSE_TOKENS = ((PAUSE_TOKEN_LABEL, b"<PAUSE>"),)
_FORK_MARKER = re.compile(r"</?fork>|<join>|<PAUSE>")


def _has_digit(word: tuple[int, ...]) -> bool:
    return _DIGIT_BYTES.intersection(word)


def _merge(sequence: tuple[int, ...], pair: tuple[int, int], token: int) -> tuple[int, ...]:
    result = []
    index = 0
    while index < len(sequence):
        if sequence[index:index + 2] == pair:
            result.append(token)
            index += 2
        else:
            result.append(sequence[index])
            index += 1
    return tuple(result)


class ByteBPE:
    def __init__(self, merges: Iterable[Iterable[int]] = ()) -> None:
        self.merges = tuple(tuple(pair) for pair in merges)
        pieces = [bytes([byte]) for byte in range(256)]
        self._ranks: dict[tuple[int, int], int] = {}
        for token, pair in enumerate(self.merges, 256):
            left, right = pair
            if not (0 <= left < token and 0 <= right < token) or pair in self._ranks:
                raise ValueError("invalid BPE merge table")
            self._ranks[pair] = token
            pieces.append(pieces[left] + pieces[right])
        self.tool_template_token_start = len(pieces)
        pieces.extend(piece for _, piece in TOOL_TEMPLATE_TOKENS)
        self.tool_template_token_ids = frozenset(
            range(self.tool_template_token_start, len(pieces))
        )
        self._tool_piece_ids = {
            piece.decode("ascii"): token
            for token, piece in enumerate(pieces[self.tool_template_token_start:], self.tool_template_token_start)
        }
        self._fork_piece_ids = {
            piece.decode("ascii"): token
            for token, (_, piece) in enumerate(FORK_TOKENS, len(pieces))
        }
        pieces.extend(piece for _, piece in FORK_TOKENS)
        self._pause_piece_ids = {
            piece.decode("ascii"): token
            for token, (_, piece) in enumerate(PAUSE_TOKENS, len(pieces))
        }
        pieces.extend(piece for _, piece in PAUSE_TOKENS)
        self._special_labels = {
            token: name
            for token, (name, _) in enumerate(
                TOOL_TEMPLATE_TOKENS + FORK_TOKENS + PAUSE_TOKENS,
                self.tool_template_token_start,
            )
        }
        self._special_token_ids = {name: token for token, name in self._special_labels.items()}
        self.pieces = tuple(pieces)
        self._encode_chunk = lru_cache(maxsize=16384)(self._encode_chunk)

    @classmethod
    def fit(cls, texts: Iterable[str], max_merges: int = 512) -> "ByteBPE":
        counts: Counter[tuple[int, ...]] = Counter()
        for text in texts:
            counts.update(tuple(match[0].encode("utf-8")) for match in _CHUNKS.finditer(text))
        # Singleton chunks and digit-containing chunks never participate in a merge.
        words = {
            word: count
            for word, count in counts.items()
            if len(word) > 1 and not _has_digit(word)
        }
        merges = []
        for token in range(256, 256 + max_merges):
            pairs: Counter[tuple[int, int]] = Counter()
            for word, count in words.items():
                for pair in itertools.pairwise(word):
                    pairs[pair] += count
            if not pairs:
                break
            pair = max(pairs, key=lambda pair: (pairs[pair], pair))
            if pairs[pair] < 2:
                break
            merges.append(pair)
            updated: Counter[tuple[int, ...]] = Counter()
            for word, count in words.items():
                merged = _merge(word, pair, token) if pair[0] in word else word
                if len(merged) > 1:
                    updated[merged] += count
            words = updated
        return cls(merges)

    def _encode_chunk(self, chunk: str) -> tuple[int, ...]:
        sequence = tuple(chunk.encode("utf-8"))
        while len(sequence) > 1:
            token = min(
                (self._ranks.get(pair, len(self.pieces)) for pair in itertools.pairwise(sequence)),
            )
            if token == len(self.pieces):
                break
            sequence = _merge(sequence, self.merges[token - 256], token)
        return sequence

    def _encode_plain(self, text: str) -> list[int]:
        return [token for chunk in _CHUNKS.finditer(text) for token in self._encode_chunk(chunk[0])]

    def _encode_tool(self, text: str) -> list[int]:
        result = [self._tool_piece_ids["<tool>"]]
        index = len("<tool>")
        end = len(text) - len("</tool>") if text.endswith("</tool>") else len(text)
        structural = set('{}[]:,"')
        while index < end:
            if text[index] == '"':
                match = _TOOL_STRING.match(text, index)
                if match is None:
                    result.append(self._tool_piece_ids['"'])
                    index += 1
                    continue
                lexeme = match[0]
                following = text[match.end():end].lstrip()
                if following.startswith(":") and lexeme in self._tool_piece_ids:
                    result.append(self._tool_piece_ids[lexeme])
                else:
                    result.append(self._tool_piece_ids['"'])
                    result.extend(self._encode_plain(lexeme[1:-1]))
                    result.append(self._tool_piece_ids['"'])
                index = match.end()
            elif text[index] in structural:
                result.append(self._tool_piece_ids[text[index]])
                index += 1
            else:
                next_special = min(
                    (position for character in structural
                     if (position := text.find(character, index, end)) >= 0),
                    default=end,
                )
                result.extend(self._encode_plain(text[index:next_special]))
                index = next_special
        if text.endswith("</tool>"):
            result.append(self._tool_piece_ids["</tool>"])
        return result

    def encode(self, text: str) -> list[int]:
        if text.startswith("<tool>"):
            return self._encode_tool(text)
        if text.startswith("<fork>"):
            before, close, after = text.rpartition("</fork>")
            if close and after.lstrip().startswith("<tool>"):
                whitespace = after[:len(after) - len(after.lstrip())]
                return self.encode(before + close + whitespace) + self._encode_tool(after.lstrip())
        result = []
        start = 0
        for marker in _FORK_MARKER.finditer(text):
            result.extend(self._encode_plain(text[start:marker.start()]))
            if marker[0] == "<PAUSE>":
                result.append(self._pause_piece_ids[marker[0]])
            else:
                result.append(self._fork_piece_ids[marker[0]])
            start = marker.end()
        result.extend(self._encode_plain(text[start:]))
        return result

    def token_label(self, token: int) -> str:
        return self._special_labels.get(token, str(token))

    def token_id(self, label: str) -> int:
        if label in self._special_token_ids:
            return self._special_token_ids[label]
        if label.isdecimal() and int(label) < self.tool_template_token_start:
            return int(label)
        raise ValueError(f"unknown token label: {label}")

    def decode(self, tokens: Iterable[int], *, errors: str = "strict") -> str:
        return b"".join(self.pieces[token] for token in tokens).decode("utf-8", errors=errors)

    def utf8_tail(self, tail: bytes, token: int) -> bytes | None:
        """Return pending UTF-8 bytes, or None if the piece makes them invalid."""
        try:
            (tail + self.pieces[token]).decode("utf-8")
        except UnicodeDecodeError as exc:
            if exc.reason == "unexpected end of data":
                return exc.object[exc.start:]
            return None
        return b""
