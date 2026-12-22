"""Generate Python/C++ basic-value QA records from Jinja2 templates."""

from __future__ import annotations

import json
import random
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from generator_names import random_identifier

ROOT = Path(__file__).resolve().parent
_ENV = Environment(
    loader=FileSystemLoader(ROOT / "templates" / "coding_basics"),
    undefined=StrictUndefined,
    keep_trailing_newline=True,
    autoescape=False,
)
FAMILIES = (
    "len", "len_local", "tuple_len", "tuple_len_local",
    "index", "index_inline", "index_local", "tuple_index", "tuple_index_local",
    "cpp_vector_index", "cpp_vector_size",
    "range_count", "range_count_local", "range_count_step",
    "cpp_loop", "cpp_loop_local", "cpp_return",
    "keyword", "string_index", "string_index_local",
)

_PYTHON_ENCODINGS = ("decimal", "hex", "octal", "binary")
_CPP_ENCODINGS = ("decimal", "hex", "binary")
_STRING_ALPHABET = "abcdefghijklmnopqrstuvwxyz"


def _encoding(variant_index: int, *, cpp: bool = False) -> str:
    encodings = _CPP_ENCODINGS if cpp else _PYTHON_ENCODINGS
    return encodings[variant_index % len(encodings)]


def _number_literal(value: int, encoding: str) -> str:
    sign = "-" if value < 0 else ""
    magnitude = abs(value)
    if encoding == "decimal":
        return str(value)
    if encoding == "hex":
        return f"{sign}0x{magnitude:x}"
    if encoding == "octal":
        return f"{sign}0o{magnitude:o}"
    if encoding == "binary":
        return f"{sign}0b{magnitude:b}"
    raise ValueError(f"unknown number encoding: {encoding}")


def _sequence_literal(
    values: list[int] | tuple[int, ...], encoding: str, *, tuple_literal: bool = False,
) -> str:
    items = ", ".join(_number_literal(value, encoding) for value in values)
    if not tuple_literal:
        return f"[{items}]"
    if len(values) == 1:
        return f"({items},)"
    return f"({items})"

_KEYWORDS = (
    ("def", "begins a function definition"),
    ("return", "sends a value back from a function"),
    ("if", "starts a conditional branch"),
    ("else", "introduces the fallback branch of a conditional"),
    ("for", "iterates over the items of a sequence"),
    ("while", "repeats a block while a condition holds"),
    ("class", "creates a class definition"),
    ("import", "imports a module"),
    ("from", "imports specific names from a module"),
    ("try", "starts a block that handles exceptions"),
    ("except", "handles a caught exception"),
    ("raise", "raises an exception"),
    ("lambda", "defines an anonymous function"),
    ("break", "immediately exits the innermost loop"),
    ("continue", "skips directly to the next loop iteration"),
    ("pass", "does nothing as a placeholder"),
    ("with", "manages a context resource"),
    ("yield", "produces a value from a generator"),
    ("global", "declares a global variable"),
    ("assert", "checks a condition and raises on failure"),
)
_RESERVED = frozenset({
    "and", "as", "assert", "break", "class", "continue", "def", "del",
    "elif", "else", "except", "false", "finally", "for", "from", "global",
    "if", "import", "in", "int", "is", "lambda", "none", "nonlocal", "not",
    "or", "pass", "raise", "return", "self", "true", "try", "while", "with",
    "yield",
})


_LENGTH_CYCLE = tuple(range(13))


def _cycled_size(variant_index: int) -> int:
    return _LENGTH_CYCLE[variant_index % len(_LENGTH_CYCLE)]


def _values(
    rng: random.Random, *, minimum: int = 1, maximum: int = 10,
    pool_size: int = 100,
) -> list[int]:
    size = rng.randint(minimum, maximum)
    if size > pool_size:
        pool_size = 100
    return rng.sample(range(pool_size), size)


def _len_variant(
    rng: random.Random, size: int, encoding: str = "decimal",
    pool_size: int = 100,
) -> dict[str, object]:
    if size > pool_size:
        pool_size = 100
    values = rng.sample(range(pool_size), size)
    values_literal = _sequence_literal(values, encoding)
    return {
        "values": values,
        "values_literal": values_literal,
        "encoding": encoding,
        "expression": f"len({values_literal})",
        "answer": str(len(values)),
    }


def _len_local_variant(
    rng: random.Random, used: set[str], size: int, encoding: str = "decimal",
    pool_size: int = 100,
) -> dict[str, object]:
    variant = _len_variant(rng, size, encoding, pool_size)
    variant["local"] = random_identifier(rng, used, reserved=_RESERVED)
    return variant


def _tuple_len_variant(
    rng: random.Random, size: int, encoding: str = "decimal",
    pool_size: int = 100,
) -> dict[str, object]:
    if size > pool_size:
        pool_size = 100
    values = tuple(rng.sample(range(pool_size), size))
    values_literal = _sequence_literal(values, encoding, tuple_literal=True)
    return {
        "values": values,
        "values_literal": values_literal,
        "encoding": encoding,
        "expression": f"len({values_literal})",
        "answer": str(len(values)),
    }


def _tuple_len_local_variant(
    rng: random.Random, used: set[str], size: int, encoding: str = "decimal",
    pool_size: int = 100,
) -> dict[str, object]:
    variant = _tuple_len_variant(rng, size, encoding, pool_size)
    variant["local"] = random_identifier(rng, used, reserved=_RESERVED)
    return variant


def _index_variant(
    rng: random.Random, used: set[str], encoding: str = "decimal",
    pool_size: int = 100,
) -> dict[str, object]:
    values = _values(rng, minimum=2, maximum=10, pool_size=pool_size)
    index = rng.randrange(len(values))
    values_literal = _sequence_literal(values, encoding)
    index_literal = _number_literal(index, encoding)
    return {
        "fn": random_identifier(rng, used, reserved=_RESERVED),
        "values": values,
        "values_literal": values_literal,
        "index": index,
        "index_literal": index_literal,
        "encoding": encoding,
        "expression": f"{values_literal}[{index_literal}]",
        "answer": str(values[index]),
    }


def _index_local_variant(
    rng: random.Random, used: set[str], encoding: str = "decimal",
    pool_size: int = 100,
) -> dict[str, object]:
    variant = _index_variant(rng, used, encoding, pool_size)
    variant["local"] = random_identifier(rng, used, reserved=_RESERVED)
    return variant


def _tuple_index_variant(
    rng: random.Random, used: set[str], encoding: str = "decimal",
    pool_size: int = 100,
) -> dict[str, object]:
    values = tuple(_values(rng, minimum=2, maximum=10, pool_size=pool_size))
    index = rng.randrange(len(values))
    values_literal = _sequence_literal(values, encoding, tuple_literal=True)
    index_literal = _number_literal(index, encoding)
    return {
        "fn": random_identifier(rng, used, reserved=_RESERVED),
        "values": values,
        "values_literal": values_literal,
        "index": index,
        "index_literal": index_literal,
        "encoding": encoding,
        "expression": f"{values_literal}[{index_literal}]",
        "answer": str(values[index]),
    }


def _tuple_index_local_variant(
    rng: random.Random, used: set[str], encoding: str = "decimal",
    pool_size: int = 100,
) -> dict[str, object]:
    variant = _tuple_index_variant(rng, used, encoding, pool_size)
    variant["local"] = random_identifier(rng, used, reserved=_RESERVED)
    return variant


def _string_index_variant(
    rng: random.Random, used: set[str], used_strings: set[str],
    variant_index: int, encoding: str = "decimal", *, local: bool,
) -> dict[str, object]:
    length = 4 + variant_index % 5
    while True:
        text = "".join(rng.choice(_STRING_ALPHABET) for _ in range(length))
        if text not in used_strings:
            used_strings.add(text)
            break
    index = rng.randrange(length)
    index_literal = _number_literal(index, encoding)
    variant: dict[str, object] = {
        "text": text,
        "text_literal": repr(text),
        "index": index,
        "index_literal": index_literal,
        "encoding": encoding,
        "expression": f"{text!r}[{index_literal}]",
        "answer": text[index],
    }
    if local:
        variant["local"] = random_identifier(rng, used, reserved=_RESERVED)
    return variant


def _cpp_vector_index_variant(
    rng: random.Random, used: set[str], encoding: str = "decimal",
    pool_size: int = 100,
) -> dict[str, object]:
    values = _values(rng, minimum=2, maximum=10, pool_size=pool_size)
    index = rng.randrange(len(values))
    initializer = "{" + ", ".join(_number_literal(value, encoding) for value in values) + "}"
    values_literal = _sequence_literal(values, encoding)
    index_literal = _number_literal(index, encoding)
    return {
        "fn": random_identifier(rng, used, reserved=_RESERVED),
        "local": random_identifier(rng, used, reserved=_RESERVED),
        "values": values,
        "initializer": initializer,
        "values_literal": values_literal,
        "index": index,
        "index_literal": index_literal,
        "encoding": encoding,
        "expression": f"{values_literal}[{index_literal}]",
        "answer": str(values[index]),
    }


def _cpp_vector_size_variant(
    rng: random.Random, used: set[str], size: int, encoding: str = "decimal",
    pool_size: int = 100,
) -> dict[str, object]:
    if size > pool_size:
        pool_size = 100
    values = rng.sample(range(pool_size), size)
    initializer = "{" + ", ".join(_number_literal(value, encoding) for value in values) + "}"
    values_literal = _sequence_literal(values, encoding)
    return {
        "fn": random_identifier(rng, used, reserved=_RESERVED),
        "local": random_identifier(rng, used, reserved=_RESERVED),
        "values": values,
        "initializer": initializer,
        "values_literal": values_literal,
        "encoding": encoding,
        "expression": f"len({values_literal})",
        "answer": str(size),
    }


def _range_pair(
    rng: random.Random, used: set[tuple[int, ...]],
) -> tuple[int, int]:
    while True:
        start = rng.randint(0, 20)
        if rng.random() < 0.15:
            stop = rng.randint(0, start)
        else:
            stop = rng.randint(start + 1, 40)
        if (start, stop) not in used:
            used.add((start, stop))
            return start, stop


def _range_count_variant(
    rng: random.Random, used: set[tuple[int, ...]], encoding: str = "decimal",
) -> dict[str, object]:
    start, stop = _range_pair(rng, used)
    arguments = f"{start}, {stop}"
    start_literal = _number_literal(start, encoding)
    stop_literal = _number_literal(stop, encoding)
    literal_arguments = f"{start_literal}, {stop_literal}"
    return {
        "start": start,
        "stop": stop,
        "start_literal": start_literal,
        "stop_literal": stop_literal,
        "range_arguments": arguments,
        "range_arguments_literal": literal_arguments,
        "encoding": encoding,
        "expression": f"len(range({literal_arguments}))",
        "answer": str(max(0, stop - start)),
    }


def _range_count_local_variant(
    rng: random.Random, used_names: set[str], used_pairs: set[tuple[int, ...]],
    encoding: str = "decimal",
) -> dict[str, object]:
    variant = _range_count_variant(rng, used_pairs, encoding)
    variant["fn"] = random_identifier(rng, used_names, reserved=_RESERVED)
    variant["start_local"] = random_identifier(rng, used_names, reserved=_RESERVED)
    variant["stop_local"] = random_identifier(rng, used_names, reserved=_RESERVED)
    return variant


def _range_count_step_variant(
    rng: random.Random, used: set[tuple[int, ...]], encoding: str = "decimal",
) -> dict[str, object]:
    while True:
        start = rng.randint(0, 10)
        stop = rng.randint(start + 1, 30)
        step = rng.randint(1, 5)
        if (start, stop, step) not in used:
            used.add((start, stop, step))
            break
    count = max(0, (stop - start + step - 1) // step)
    arguments = f"{start}, {stop}, {step}"
    literals = ", ".join(
        _number_literal(value, encoding) for value in (start, stop, step)
    )
    return {
        "start": start,
        "stop": stop,
        "step": step,
        "range_arguments": arguments,
        "range_arguments_literal": literals,
        "encoding": encoding,
        "expression": f"len(range({literals}))",
        "answer": str(count),
    }


_CPP_LOOP_STARTS = (-1, 0, 1, 2, 3)


def _cpp_loop_variant(
    rng: random.Random, used: set[str], variant_index: int, *, local_limit: bool,
    encoding: str = "decimal",
) -> dict[str, object]:
    start = _CPP_LOOP_STARTS[variant_index % len(_CPP_LOOP_STARTS)]
    call_count = variant_index % 4
    limit = rng.randint(start + 1, 45)
    start_literal = _number_literal(start, encoding)
    limit_literal = _number_literal(limit, encoding)
    index_var = random_identifier(rng, used, reserved=_RESERVED)
    function_names = [
        random_identifier(rng, used, reserved=_RESERVED)
        for _ in range(call_count)
    ]
    calls = " ".join(f"{name}({index_var});" for name in function_names)
    body = f"{{ {calls} }}" if calls else "{ }"
    if local_limit:
        limit_local = random_identifier(rng, used, reserved=_RESERVED)
        setup = f"int {limit_local} = {limit_literal}; "
        limit_expression = limit_local
    else:
        limit_local = None
        setup = ""
        limit_expression = limit_literal
    code = (
        f"{setup}for (int {index_var} = {start_literal}; "
        f"{index_var} < {limit_expression}; {index_var}++) {body}"
    )
    return {
        "start": start,
        "limit": limit,
        "start_literal": start_literal,
        "limit_literal": limit_literal,
        "limit_local": limit_local,
        "index_var": index_var,
        "function_names": function_names,
        "call_count": call_count,
        "body": body,
        "code": code,
        "encoding": encoding,
        "expression": f"len(range({start_literal}, {limit_literal}))",
        "answer": str(max(0, limit - start)),
    }


def _cpp_return_variant(
    rng: random.Random, used: set[str], encoding: str = "decimal",
) -> dict[str, object]:
    left = rng.randint(1, 40)
    right = rng.randint(1, 40)
    left_literal = _number_literal(left, encoding)
    right_literal = _number_literal(right, encoding)
    return {
        "fn": random_identifier(rng, used, reserved=_RESERVED),
        "local": random_identifier(rng, used, reserved=_RESERVED),
        "left": left,
        "right": right,
        "left_literal": left_literal,
        "right_literal": right_literal,
        "encoding": encoding,
        "expression": f"{left_literal} + {right_literal}",
        "answer": str(left + right),
    }


def _keyword_variant(rng: random.Random) -> dict[str, object]:
    keyword, description = rng.choice(_KEYWORDS)
    return {
        "keyword": keyword,
        "description": description,
        "answer": json.dumps(keyword),
    }


def random_variants(
    seed: int, variants_per_family: int = 3,
) -> dict[str, list[dict[str, object]]]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set(_RESERVED)
    used_range_pairs: set[tuple[int, ...]] = set()
    used_strings: set[str] = set()
    output: dict[str, list[dict[str, object]]] = {
        family: [] for family in FAMILIES
    }
    for family in FAMILIES:
        for variant_index in range(variants_per_family):
            python_encoding = _encoding(variant_index)
            cpp_encoding = _encoding(variant_index, cpp=True)
            value_pool = (10, 30, 100)[variant_index % 3]
            if family == "len":
                variant = _len_variant(
                    rng, _cycled_size(variant_index), python_encoding, value_pool,
                )
                variant["question"] = _ENV.get_template("len.question.j2").render(**variant).strip()
            elif family == "len_local":
                variant = _len_local_variant(
                    rng, used, _cycled_size(variant_index), python_encoding, value_pool,
                )
                variant["question"] = _ENV.get_template("len_local.question.j2").render(
                    **variant
                ).strip()
            elif family == "tuple_len":
                variant = _tuple_len_variant(
                    rng, _cycled_size(variant_index), python_encoding, value_pool,
                )
                variant["question"] = _ENV.get_template("tuple_len.question.j2").render(
                    **variant
                ).strip()
            elif family == "tuple_len_local":
                variant = _tuple_len_local_variant(
                    rng, used, _cycled_size(variant_index), python_encoding, value_pool,
                )
                variant["question"] = _ENV.get_template("len_local.question.j2").render(
                    **variant
                ).strip()
            elif family == "index":
                variant = _index_variant(rng, used, python_encoding, value_pool)
                variant["question"] = _ENV.get_template("index.question.j2").render(**variant).strip()
            elif family == "index_inline":
                variant = _index_variant(rng, used, python_encoding, value_pool)
                variant["question"] = _ENV.get_template(
                    "index_inline.question.j2"
                ).render(**variant).strip()
            elif family == "index_local":
                variant = _index_local_variant(rng, used, python_encoding, value_pool)
                variant["question"] = _ENV.get_template("index_local.question.j2").render(
                    **variant
                ).strip()
            elif family == "tuple_index":
                variant = _tuple_index_variant(rng, used, python_encoding, value_pool)
                variant["question"] = _ENV.get_template("index.question.j2").render(
                    **variant
                ).strip()
            elif family == "tuple_index_local":
                variant = _tuple_index_local_variant(rng, used, python_encoding, value_pool)
                variant["question"] = _ENV.get_template("index_local.question.j2").render(
                    **variant
                ).strip()
            elif family == "string_index":
                variant = _string_index_variant(
                    rng, used, used_strings, variant_index, python_encoding, local=False,
                )
                variant["question"] = _ENV.get_template("string_index.question.j2").render(
                    **variant
                ).strip()
            elif family == "string_index_local":
                variant = _string_index_variant(
                    rng, used, used_strings, variant_index, python_encoding, local=True,
                )
                variant["question"] = _ENV.get_template(
                    "string_index_local.question.j2"
                ).render(**variant).strip()
            elif family == "cpp_vector_index":
                variant = _cpp_vector_index_variant(rng, used, cpp_encoding, value_pool)
                variant["question"] = _ENV.get_template(
                    "cpp_vector_index.question.j2"
                ).render(**variant).strip()
            elif family == "cpp_vector_size":
                variant = _cpp_vector_size_variant(
                    rng, used, _cycled_size(variant_index), cpp_encoding, value_pool,
                )
                variant["question"] = _ENV.get_template(
                    "cpp_vector_size.question.j2"
                ).render(**variant).strip()
            elif family == "range_count":
                variant = _range_count_variant(rng, used_range_pairs, python_encoding)
                variant["question"] = _ENV.get_template("range_count.question.j2").render(**variant).strip()
            elif family == "range_count_local":
                variant = _range_count_local_variant(
                    rng, used, used_range_pairs, python_encoding,
                )
                variant["question"] = _ENV.get_template(
                    "range_count_local.question.j2"
                ).render(**variant).strip()
            elif family == "range_count_step":
                variant = _range_count_step_variant(
                    rng, used_range_pairs, python_encoding,
                )
                variant["question"] = _ENV.get_template("range_count.question.j2").render(**variant).strip()
            elif family == "cpp_loop":
                variant = _cpp_loop_variant(
                    rng, used, variant_index, local_limit=False, encoding=cpp_encoding,
                )
                variant["question"] = _ENV.get_template("cpp_loop.question.j2").render(**variant).strip()
            elif family == "cpp_loop_local":
                variant = _cpp_loop_variant(
                    rng, used, variant_index, local_limit=True, encoding=cpp_encoding,
                )
                variant["question"] = _ENV.get_template("cpp_loop.question.j2").render(**variant).strip()
            elif family == "cpp_return":
                variant = _cpp_return_variant(rng, used, cpp_encoding)
                variant["question"] = _ENV.get_template("cpp_return.question.j2").render(**variant).strip()
            elif family == "keyword":
                variant = _keyword_variant(rng)
                variant["question"] = _ENV.get_template("keyword.question.j2").render(**variant).strip()
            else:
                raise ValueError(f"unknown coding basics family: {family}")
            output[family].append(variant)
    return output


def _tool_call(expression: str) -> str:
    payload = json.dumps(
        {"name": "calculate", "arguments": {"expression": expression}},
        separators=(",", ":"),
    )
    return f"<tool>{payload}</tool>"


def _records_for_variant(variant: dict[str, object]) -> list[dict[str, object]]:
    if "keyword" in variant:
        return [
            {
                "context": [],
                "question": variant["question"],
                "answer": str(variant["answer"]),
                "epoch": -1,
                "output_type": "code",
            },
        ]
    reply = (
        f"<reply><stdout>{variant['answer']}</stdout>"
        "<stderr></stderr><code>0</code></reply>"
    )
    return [
        {
            "context": [],
            "question": variant["question"],
            "answer": _tool_call(str(variant["expression"])),
            "epoch": -1,
            "output_type": "code",
        },
        {
            "context": [{"type": "tool_reply", "text": reply}],
            "question": variant["question"],
            "answer": str(variant["answer"]),
            "epoch": -1,
            "output_type": "prose",
        },
    ]


def random_records(
    seed: int, variants_per_family: int = 3,
) -> list[dict[str, object]]:
    variants = random_variants(seed, variants_per_family)
    return [
        record
        for family_variants in variants.values()
        for variant in family_variants
        for record in _records_for_variant(variant)
    ]
