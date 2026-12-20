"""Generate Python and C++ multi-class declaration and instantiation examples.

The generated answers declare several classes before instantiating each class
multiple times. Class, field, method, label, instance, and result names are
fresh each epoch so later instantiations must reuse the earlier declarations
through the bounded answer-memory cache.
"""

from __future__ import annotations

import random
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from generator_names import random_identifier

ROOT = Path(__file__).resolve().parent
_ENV = Environment(
    loader=FileSystemLoader(ROOT / "templates" / "code_classes"),
    undefined=StrictUndefined,
    keep_trailing_newline=True,
    autoescape=False,
)
FAMILIES = ("classes",)
_CLASS_COUNT = 3
_INSTANCE_COUNT = 6
_RESERVED = frozenset({
    "alignas", "alignof", "and", "and_eq", "asm", "auto", "bitand", "bitor",
    "bool", "break", "case", "catch", "char", "class", "compl", "concept",
    "const", "constexpr", "const_cast", "continue", "decltype", "default",
    "delete", "do", "double", "dynamic_cast", "else", "enum", "explicit",
    "export", "extern", "false", "float", "for", "friend", "goto", "if",
    "inline", "int", "long", "mutable", "namespace", "new", "noexcept",
    "not", "nullptr", "operator", "or", "private", "protected", "public",
    "register", "reinterpret_cast", "requires", "return", "short", "signed",
    "sizeof", "static", "static_assert", "static_cast", "struct", "switch",
    "template", "this", "throw", "true", "try", "typedef", "typeid",
    "typename", "union", "unsigned", "using", "virtual", "void", "volatile",
    "while", "xor", "as", "assert", "async", "await", "def", "del", "elif",
    "except", "finally", "from", "global", "import", "in", "is", "lambda",
    "none", "nonlocal", "pass", "raise", "self", "with", "yield",
})


def _name(rng: random.Random, used: set[str], *, pascal: bool = False) -> str:
    return random_identifier(rng, used, pascal=pascal, reserved=_RESERVED)


def _phrase(items: list[str]) -> str:
    return f"{', '.join(items[:-1])} and {items[-1]}" if len(items) > 1 else items[0]


def _class_variant(rng: random.Random, used: set[str]) -> dict[str, object]:
    classes = [
        {
            "cls": _name(rng, used, pascal=True),
            "field": _name(rng, used),
            "method": _name(rng, used),
            "label": _name(rng, used),
            "scale": rng.randint(2, 9),
        }
        for _ in range(_CLASS_COUNT)
    ]
    offset = _name(rng, used)
    instances = []
    for index in (0, 1, 2, 1, 2, 0):
        item = classes[index]
        instances.append({
            "var": _name(rng, used),
            "value": rng.randint(1, 99),
            "cls": item["cls"],
            "method": item["method"],
            "label": item["label"],
        })
    return {
        "classes": classes,
        "instances": instances,
        "offset": offset,
        "result": _name(rng, used),
        "class_phrase": _phrase([item["cls"] for item in classes]),
        "field_phrase": _phrase([item["field"] for item in classes]),
        "method_phrase": _phrase([item["method"] for item in classes]),
        "label_phrase": _phrase([item["label"] for item in classes]),
        "instance_phrase": _phrase([item["var"] for item in instances]),
    }


def random_variants(
    seed: int, variants_per_family: int = 3,
) -> dict[str, list[dict[str, object]]]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set(_RESERVED)
    return {
        family: [_class_variant(rng, used) for _ in range(variants_per_family)]
        for family in FAMILIES
    }


def _render_records(
    variants: dict[str, list[dict[str, object]]],
) -> list[dict[str, object]]:
    question_template = _ENV.get_template("classes.question.j2")
    code_templates = {
        "Python": _ENV.get_template("classes.py.j2"),
        "C++": _ENV.get_template("classes.cpp.j2"),
    }
    output: list[dict[str, object]] = []
    for family_variants in variants.values():
        for variant in family_variants:
            for language, code_template in code_templates.items():
                output.append({
                    "context": [],
                    "question": question_template.render(
                        language=language, **variant,
                    ),
                    "answer": code_template.render(**variant),
                    "epoch": -1,
                    "output_type": "code",
                })
    return output


def random_records(
    seed: int, variants_per_family: int = 3,
) -> list[dict[str, object]]:
    return _render_records(random_variants(seed, variants_per_family))
