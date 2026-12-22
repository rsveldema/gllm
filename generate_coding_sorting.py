"""Generate Python and C++ concrete-list sorting examples from Jinja templates.

Each epoch renders fresh local variable names, list lengths, and int/float/string
constants. The model routes the list to the ``calculate`` arithmetic tool with a
``sorted([...])`` expression and reports the tool reply.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from generator_names import random_identifier

ROOT = Path(__file__).resolve().parent
_ENV = Environment(
    loader=FileSystemLoader(ROOT / "templates" / "coding_sorting"),
    undefined=StrictUndefined,
    keep_trailing_newline=True,
    autoescape=False,
)
LANGUAGES = ("python", "cpp")
DATA_TYPES = ("int", "float", "string")
LENGTHS = tuple(range(2, 13))
_CPP_TYPES = {"int": "int", "float": "float", "string": "std::string"}
_LETTERS = "abcdefghijklmnopqrstuvwxyz"
_RESERVED = frozenset({
    "and", "as", "assert", "async", "await", "auto", "bool", "break", "case",
    "catch", "char", "class", "calculate", "const", "continue", "default",
    "def", "delete", "do", "double", "else", "enum", "except", "extends",
    "false", "final", "finally", "float", "for", "from", "global", "goto",
    "if", "import", "in", "inline", "int", "is", "lambda", "let", "list",
    "long", "mod", "mut", "namespace", "new", "none", "nonlocal", "not",
    "null", "nullptr", "operator", "or", "pass", "private", "protected",
    "pub", "public", "raise", "range", "return", "self", "short", "signed",
    "sizeof", "sort", "sorted", "static", "std", "str", "string", "struct",
    "super", "switch", "template", "this", "throw", "true", "try", "typedef",
    "typename", "unsigned", "use", "using", "vec", "vector", "virtual", "void",
    "volatile", "while", "with", "yield",
})


def _int_values(rng: random.Random, length: int) -> list[int]:
    while True:
        values = rng.sample(range(-50, 51), length)
        if values != sorted(values):
            return values


def _float_values(rng: random.Random, length: int) -> list[float]:
    decimal_places = rng.choice((1, 2))
    while True:
        values: list[float] = []
        seen: set[float] = set()
        while len(values) < length:
            value = round(rng.uniform(-50.0, 50.0), decimal_places)
            if value == 0 or value in seen:
                continue
            seen.add(value)
            values.append(value)
        if values != sorted(values):
            return values


def _string_values(
    rng: random.Random, length: int, used_strings: set[str],
) -> list[str]:
    while True:
        values: list[str] = []
        while len(values) < length:
            word = "".join(
                rng.choice(_LETTERS) for _ in range(rng.randint(3, 6))
            )
            if word in used_strings or word in values:
                continue
            values.append(word)
        if values != sorted(values):
            used_strings.update(values)
            return values


def _values(
    rng: random.Random, datatype: str, length: int, used_strings: set[str],
) -> list[int] | list[float] | list[str]:
    if datatype == "int":
        return _int_values(rng, length)
    if datatype == "float":
        return _float_values(rng, length)
    if datatype == "string":
        return _string_values(rng, length, used_strings)
    raise ValueError(f"unknown sorting datatype: {datatype}")


def random_variants(
    seed: int, variants_per_family: int = 3,
) -> list[dict[str, object]]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used_names: set[str] = set(_RESERVED)
    used_strings: set[str] = set()
    variants: list[dict[str, object]] = []
    for index in range(variants_per_family):
        language = LANGUAGES[index % len(LANGUAGES)]
        datatype = DATA_TYPES[(index // len(LANGUAGES)) % len(DATA_TYPES)]
        length = LENGTHS[index % len(LENGTHS)]
        local = random_identifier(rng, used_names, reserved=_RESERVED)
        values = _values(rng, datatype, length, used_strings)
        values_literal = json.dumps(values, ensure_ascii=False)
        initializer = "{" + ", ".join(
            json.dumps(value, ensure_ascii=False) for value in values
        ) + "}"
        expression = f"sorted({values_literal})"
        variant: dict[str, object] = {
            "language": language,
            "datatype": datatype,
            "length": length,
            "local": local,
            "values": values,
            "values_literal": values_literal,
            "initializer": initializer,
            "expression": expression,
            "answer": json.dumps(sorted(values), ensure_ascii=False),
        }
        if language == "cpp":
            variant["cpp_type"] = _CPP_TYPES[datatype]
        template = _ENV.get_template(f"{language}.question.j2")
        variant["question"] = template.render(**variant).strip()
        variants.append(variant)
    return variants


def _tool_call(expression: str) -> str:
    payload = json.dumps(
        {"name": "calculate", "arguments": {"expression": expression}},
        separators=(",", ":"),
    )
    return f"<tool>{payload}</tool>"


def _records_for_variant(variant: dict[str, object]) -> list[dict[str, object]]:
    answer = str(variant["answer"])
    reply = f"<reply><stdout>{answer}</stdout><stderr></stderr><code>0</code></reply>"
    question = str(variant["question"])
    return [
        {
            "context": [],
            "question": question,
            "answer": _tool_call(str(variant["expression"])),
            "epoch": -1,
            "output_type": "code",
        },
        {
            "context": [{"type": "tool_reply", "text": reply}],
            "question": question,
            "answer": answer,
            "epoch": -1,
            "output_type": "prose",
        },
    ]


def random_records(
    seed: int, variants_per_family: int = 3,
) -> list[dict[str, object]]:
    return [
        record
        for variant in random_variants(seed, variants_per_family)
        for record in _records_for_variant(variant)
    ]
