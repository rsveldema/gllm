"""Reversible byte-level BPE for answer text."""

import re
from collections import Counter
from collections.abc import Iterable
from functools import lru_cache


_CHUNKS = re.compile(r"\s+|\w+|[^\w\s]")
PLACE_DIGIT_BASE = 0xE000
PLACE_DIGIT_PLACES = 10
PLACE_DIGIT_END = PLACE_DIGIT_BASE + 10 * PLACE_DIGIT_PLACES
_PLACE_DIGIT = re.compile(f"[{chr(PLACE_DIGIT_BASE)}-{chr(PLACE_DIGIT_END - 1)}]")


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
        self.pieces = tuple(pieces)
        self._encode_chunk = lru_cache(maxsize=16384)(self._encode_chunk)

    @classmethod
    def fit(cls, texts: Iterable[str], max_merges: int = 512) -> "ByteBPE":
        counts: Counter[tuple[int, ...]] = Counter()
        for text in texts:
            counts.update(tuple(match[0].encode("utf-8")) for match in _CHUNKS.finditer(text))
        # Singleton chunks never participate in a merge.
        words = {word: count for word, count in counts.items() if len(word) > 1}
        merges = []
        for token in range(256, 256 + max_merges):
            pairs: Counter[tuple[int, int]] = Counter()
            for word, count in words.items():
                for pair in zip(word, word[1:]):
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
                (self._ranks.get(pair, len(self.pieces)) for pair in zip(sequence, sequence[1:])),
            )
            if token == len(self.pieces):
                break
            sequence = _merge(sequence, self.merges[token - 256], token)
        return sequence

    def encode(self, text: str) -> list[int]:
        return [token for chunk in _CHUNKS.finditer(text) for token in self._encode_chunk(chunk[0])]

    def encode_place_input(self, text: str) -> list[int]:
        """Tokenize rewritten input, keeping every reserved digit symbol atomic."""
        tokens = []
        cursor = 0
        for match in _PLACE_DIGIT.finditer(text):
            tokens.extend(self.encode(text[cursor:match.start()]))
            tokens.append(ord(match[0]))
            cursor = match.end()
        tokens.extend(self.encode(text[cursor:]))
        return tokens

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
