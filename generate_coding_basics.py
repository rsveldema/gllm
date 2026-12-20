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
    "index", "index_local", "tuple_index", "tuple_index_local",
    "cpp_vector_index", "cpp_vector_size",
    "range_count", "range_count_local", "range_count_step",
    "cpp_loop", "cpp_loop_local", "cpp_return",
    "keyword",
)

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


def _values(rng: random.Random, *, minimum: int = 1, maximum: int = 10) -> list[int]:
    size = rng.randint(minimum, maximum)
    return rng.sample(range(100), size)


def _len_variant(rng: random.Random, size: int) -> dict[str, object]:
    values = rng.sample(range(100), size)
    return {
        "values": values,
        "expression": f"len({values})",
        "answer": str(len(values)),
    }


def _len_local_variant(
    rng: random.Random, used: set[str], size: int,
) -> dict[str, object]:
    variant = _len_variant(rng, size)
    variant["local"] = random_identifier(rng, used, reserved=_RESERVED)
    return variant


def _tuple_len_variant(rng: random.Random, size: int) -> dict[str, object]:
    values = tuple(rng.sample(range(100), size))
    return {
        "values": values,
        "expression": f"len({values!r})",
        "answer": str(len(values)),
    }


def _tuple_len_local_variant(
    rng: random.Random, used: set[str], size: int,
) -> dict[str, object]:
    variant = _tuple_len_variant(rng, size)
    variant["local"] = random_identifier(rng, used, reserved=_RESERVED)
    return variant


def _index_variant(
    rng: random.Random, used: set[str],
) -> dict[str, object]:
    values = _values(rng, minimum=2, maximum=10)
    index = rng.randrange(len(values))
    return {
        "fn": random_identifier(rng, used, reserved=_RESERVED),
        "values": values,
        "index": index,
        "expression": f"{values}[{index}]",
        "answer": str(values[index]),
    }


def _index_local_variant(
    rng: random.Random, used: set[str],
) -> dict[str, object]:
    variant = _index_variant(rng, used)
    variant["local"] = random_identifier(rng, used, reserved=_RESERVED)
    return variant


def _tuple_index_variant(
    rng: random.Random, used: set[str],
) -> dict[str, object]:
    values = tuple(_values(rng, minimum=2, maximum=10))
    index = rng.randrange(len(values))
    return {
        "fn": random_identifier(rng, used, reserved=_RESERVED),
        "values": values,
        "index": index,
        "expression": f"{values!r}[{index}]",
        "answer": str(values[index]),
    }


def _tuple_index_local_variant(
    rng: random.Random, used: set[str],
) -> dict[str, object]:
    variant = _tuple_index_variant(rng, used)
    variant["local"] = random_identifier(rng, used, reserved=_RESERVED)
    return variant


def _cpp_vector_index_variant(
    rng: random.Random, used: set[str],
) -> dict[str, object]:
    values = _values(rng, minimum=2, maximum=10)
    index = rng.randrange(len(values))
    return {
        "fn": random_identifier(rng, used, reserved=_RESERVED),
        "local": random_identifier(rng, used, reserved=_RESERVED),
        "values": values,
        "initializer": "{" + ", ".join(map(str, values)) + "}",
        "index": index,
        "expression": f"{values}[{index}]",
        "answer": str(values[index]),
    }


def _cpp_vector_size_variant(
    rng: random.Random, used: set[str], size: int,
) -> dict[str, object]:
    values = rng.sample(range(100), size)
    return {
        "fn": random_identifier(rng, used, reserved=_RESERVED),
        "local": random_identifier(rng, used, reserved=_RESERVED),
        "values": values,
        "initializer": "{" + ", ".join(map(str, values)) + "}",
        "expression": f"len({values})",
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
    rng: random.Random, used: set[tuple[int, ...]],
) -> dict[str, object]:
    start, stop = _range_pair(rng, used)
    arguments = f"{start}, {stop}"
    return {
        "start": start,
        "stop": stop,
        "range_arguments": arguments,
        "expression": f"len(range({arguments}))",
        "answer": str(max(0, stop - start)),
    }


def _range_count_local_variant(
    rng: random.Random, used_names: set[str], used_pairs: set[tuple[int, ...]],
) -> dict[str, object]:
    variant = _range_count_variant(rng, used_pairs)
    variant["fn"] = random_identifier(rng, used_names, reserved=_RESERVED)
    variant["start_local"] = random_identifier(rng, used_names, reserved=_RESERVED)
    variant["stop_local"] = random_identifier(rng, used_names, reserved=_RESERVED)
    return variant


def _range_count_step_variant(
    rng: random.Random, used: set[tuple[int, ...]],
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
    return {
        "start": start,
        "stop": stop,
        "step": step,
        "range_arguments": arguments,
        "expression": f"len(range({arguments}))",
        "answer": str(count),
    }


_CPP_LOOP_STARTS = (-1, 0, 1, 2, 3)


def _cpp_loop_variant(
    rng: random.Random, used: set[str], variant_index: int, *, local_limit: bool,
) -> dict[str, object]:
    start = _CPP_LOOP_STARTS[variant_index % len(_CPP_LOOP_STARTS)]
    call_count = variant_index % 4
    limit = rng.randint(start + 1, 45)
    index_var = random_identifier(rng, used, reserved=_RESERVED)
    function_names = [
        random_identifier(rng, used, reserved=_RESERVED)
        for _ in range(call_count)
    ]
    calls = " ".join(f"{name}({index_var});" for name in function_names)
    body = f"{{ {calls} }}" if calls else "{ }"
    if local_limit:
        limit_local = random_identifier(rng, used, reserved=_RESERVED)
        setup = f"int {limit_local} = {limit}; "
        limit_expression = limit_local
    else:
        limit_local = None
        setup = ""
        limit_expression = str(limit)
    code = (
        f"{setup}for (int {index_var} = {start}; "
        f"{index_var} < {limit_expression}; {index_var}++) {body}"
    )
    return {
        "start": start,
        "limit": limit,
        "limit_local": limit_local,
        "index_var": index_var,
        "function_names": function_names,
        "call_count": call_count,
        "body": body,
        "code": code,
        "expression": f"len(range({start}, {limit}))",
        "answer": str(max(0, limit - start)),
    }


def _cpp_return_variant(rng: random.Random, used: set[str]) -> dict[str, object]:
    left = rng.randint(1, 40)
    right = rng.randint(1, 40)
    return {
        "fn": random_identifier(rng, used, reserved=_RESERVED),
        "local": random_identifier(rng, used, reserved=_RESERVED),
        "left": left,
        "right": right,
        "expression": f"{left} + {right}",
        "answer": str(left + right),
    }


def _keyword_variant(rng: random.Random) -> dict[str, object]:
    keyword, description = rng.choice(_KEYWORDS)
    return {
        "keyword": keyword,
        "description": description,
        "answer": keyword,
    }


def random_variants(
    seed: int, variants_per_family: int = 3,
) -> dict[str, list[dict[str, object]]]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set(_RESERVED)
    used_range_pairs: set[tuple[int, ...]] = set()
    output: dict[str, list[dict[str, object]]] = {
        family: [] for family in FAMILIES
    }
    for family in FAMILIES:
        for variant_index in range(variants_per_family):
            if family == "len":
                variant = _len_variant(rng, _cycled_size(variant_index))
                variant["question"] = _ENV.get_template("len.question.j2").render(**variant).strip()
            elif family == "len_local":
                variant = _len_local_variant(rng, used, _cycled_size(variant_index))
                variant["question"] = _ENV.get_template("len_local.question.j2").render(
                    **variant
                ).strip()
            elif family == "tuple_len":
                variant = _tuple_len_variant(rng, _cycled_size(variant_index))
                variant["question"] = _ENV.get_template("tuple_len.question.j2").render(
                    **variant
                ).strip()
            elif family == "tuple_len_local":
                variant = _tuple_len_local_variant(rng, used, _cycled_size(variant_index))
                variant["question"] = _ENV.get_template("len_local.question.j2").render(
                    **variant
                ).strip()
            elif family == "index":
                variant = _index_variant(rng, used)
                variant["question"] = _ENV.get_template("index.question.j2").render(**variant).strip()
            elif family == "index_local":
                variant = _index_local_variant(rng, used)
                variant["question"] = _ENV.get_template("index_local.question.j2").render(
                    **variant
                ).strip()
            elif family == "tuple_index":
                variant = _tuple_index_variant(rng, used)
                variant["question"] = _ENV.get_template("index.question.j2").render(
                    **variant
                ).strip()
            elif family == "tuple_index_local":
                variant = _tuple_index_local_variant(rng, used)
                variant["question"] = _ENV.get_template("index_local.question.j2").render(
                    **variant
                ).strip()
            elif family == "cpp_vector_index":
                variant = _cpp_vector_index_variant(rng, used)
                variant["question"] = _ENV.get_template(
                    "cpp_vector_index.question.j2"
                ).render(**variant).strip()
            elif family == "cpp_vector_size":
                variant = _cpp_vector_size_variant(rng, used, _cycled_size(variant_index))
                variant["question"] = _ENV.get_template(
                    "cpp_vector_size.question.j2"
                ).render(**variant).strip()
            elif family == "range_count":
                variant = _range_count_variant(rng, used_range_pairs)
                variant["question"] = _ENV.get_template("range_count.question.j2").render(**variant).strip()
            elif family == "range_count_local":
                variant = _range_count_local_variant(rng, used, used_range_pairs)
                variant["question"] = _ENV.get_template(
                    "range_count_local.question.j2"
                ).render(**variant).strip()
            elif family == "range_count_step":
                variant = _range_count_step_variant(rng, used_range_pairs)
                variant["question"] = _ENV.get_template("range_count.question.j2").render(**variant).strip()
            elif family == "cpp_loop":
                variant = _cpp_loop_variant(rng, used, variant_index, local_limit=False)
                variant["question"] = _ENV.get_template("cpp_loop.question.j2").render(**variant).strip()
            elif family == "cpp_loop_local":
                variant = _cpp_loop_variant(rng, used, variant_index, local_limit=True)
                variant["question"] = _ENV.get_template("cpp_loop.question.j2").render(**variant).strip()
            elif family == "cpp_return":
                variant = _cpp_return_variant(rng, used)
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
