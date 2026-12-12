"""Reversible byte-level BPE for answer text."""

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
