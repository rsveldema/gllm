"""Generate C++ to Python and Python to C++ translation QA records."""

from __future__ import annotations

import random
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from generator_names import random_identifier

ROOT = Path(__file__).resolve().parent
_ENV = Environment(
    loader=FileSystemLoader(ROOT / "templates" / "code_translations"),
    undefined=StrictUndefined,
    keep_trailing_newline=True,
    autoescape=False,
)
PROGRAM_KINDS = {
    "function_int": "function",
    "function_string_list": "function",
    "class_properties": "class",
    "globals": "program",
}
DIRECTIONS = {
    "cpp_to_python": ("C++", "Python", "cpp", "py"),
    "python_to_cpp": ("Python", "C++", "py", "cpp"),
}
FAMILY_LANGUAGES = {
    f"{program}_{direction}": (DIRECTIONS[direction][0], DIRECTIONS[direction][1])
    for program in PROGRAM_KINDS
    for direction in DIRECTIONS
}
_FAMILIES = {
    f"{program}_{direction}": (program, direction)
    for program in PROGRAM_KINDS
    for direction in DIRECTIONS
}
_RESERVED = frozenset({
    "and", "as", "assert", "async", "await", "break", "class", "continue",
    "def", "del", "elif", "else", "except", "finally", "for", "from",
    "global", "if", "import", "in", "is", "lambda", "None", "nonlocal",
    "not", "or", "pass", "raise", "return", "self", "try", "while", "with",
    "yield", "bool", "char", "double", "float", "int", "list", "long",
    "short", "string", "str", "std", "vector", "void", "true", "false",
})


def _name(rng: random.Random, used: set[str], *, pascal: bool = False) -> str:
    return random_identifier(rng, used, pascal=pascal, reserved=_RESERVED)


def _function_int_variant(rng: random.Random, used: set[str]) -> dict[str, object]:
    return {
        "fn": _name(rng, used),
        "left": _name(rng, used),
        "right": _name(rng, used),
        "total": _name(rng, used),
    }


def _function_string_list_variant(
    rng: random.Random, used: set[str],
) -> dict[str, object]:
    return {
        "fn": _name(rng, used),
        "items": _name(rng, used),
        "index": _name(rng, used),
    }


def _class_properties_variant(
    rng: random.Random, used: set[str],
) -> dict[str, object]:
    return {
        "cls": _name(rng, used, pascal=True),
        "count": _name(rng, used),
        "names": _name(rng, used),
        "count_field": _name(rng, used),
        "names_field": _name(rng, used),
        "getter": _name(rng, used),
        "pick": _name(rng, used),
        "index": _name(rng, used),
    }


def _globals_variant(rng: random.Random, used: set[str]) -> dict[str, object]:
    return {
        "counter": _name(rng, used),
        "names": _name(rng, used),
        "fn": _name(rng, used),
        "amount": _name(rng, used),
        "add_name": _name(rng, used),
        "value": _name(rng, used),
    }


def _random_variant(
    rng: random.Random, program: str, used: set[str],
) -> dict[str, object]:
    if program == "function_int":
        return _function_int_variant(rng, used)
    if program == "function_string_list":
        return _function_string_list_variant(rng, used)
    if program == "class_properties":
        return _class_properties_variant(rng, used)
    if program == "globals":
        return _globals_variant(rng, used)
    raise ValueError(f"unknown translation program: {program}")


def random_variants(
    seed: int, variants_per_family: int = 3,
) -> dict[str, list[dict[str, object]]]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set(_RESERVED)
    return {
        family: [
            _random_variant(rng, program, used)
            for _ in range(variants_per_family)
        ]
        for family, (program, _direction) in _FAMILIES.items()
    }


def random_records(
    seed: int, variants_per_family: int = 3,
) -> list[dict[str, object]]:
    variants = random_variants(seed, variants_per_family)
    question_template = _ENV.get_template("translate.question.j2")
    output: list[dict[str, object]] = []
    for family, family_variants in variants.items():
        program, direction = _FAMILIES[family]
        source_language, target_language, source_suffix, target_suffix = DIRECTIONS[direction]
        source_template = _ENV.get_template(f"{program}.{source_suffix}.j2")
        answer_template = _ENV.get_template(f"{program}.{target_suffix}.j2")
        for variant in family_variants:
            output.append({
                "context": [{
                    "type": "code",
                    "text": source_template.render(language=source_language, **variant),
                }],
                "question": question_template.render(
                    source_language=source_language,
                    target_language=target_language,
                    kind=PROGRAM_KINDS[program],
                ),
                "answer": answer_template.render(language=target_language, **variant),
                "epoch": -1,
                "output_type": "code",
            })
    return output
