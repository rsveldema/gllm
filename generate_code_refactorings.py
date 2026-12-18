"""Generate Python and C++ code-refactoring QA records for each epoch.

Families cover moving C++ constructors and 1-3 tiny method definitions out of
the class body, renaming a class property/method/class/local variable/
parameter/loop variable, and changing the type of a C++ parameter/field/local
from int to double or char to class Character.  Every epoch renders fresh
identifiers from external Jinja2 templates.
"""

from __future__ import annotations

import random
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from generator_names import random_identifier

ROOT = Path(__file__).resolve().parent
_ENV = Environment(
    loader=FileSystemLoader(ROOT / "templates" / "code_refactorings"),
    undefined=StrictUndefined,
    keep_trailing_newline=True,
    autoescape=False,
)
_LANGUAGE_SUFFIXES = {"Python": "py", "C++": "cpp"}

FAMILY_LANGUAGES = {
    "move_out_1": ("C++",),
    "move_out_2": ("C++",),
    "move_out_3": ("C++",),
    "rename_property": ("Python", "C++"),
    "rename_method": ("Python", "C++"),
    "rename_class": ("Python", "C++"),
    "rename_local": ("Python", "C++"),
    "rename_parameter": ("Python", "C++"),
    "rename_loop_variable": ("Python", "C++"),
    "change_parameter_int_to_double": ("C++",),
    "change_parameter_char_to_character": ("C++",),
    "change_field_int_to_double": ("C++",),
    "change_field_char_to_character": ("C++",),
    "change_local_int_to_double": ("C++",),
    "change_local_char_to_character": ("C++",),
}
_TEMPLATE_FAMILY = {
    **{family: family for family in FAMILY_LANGUAGES},
    "change_parameter_int_to_double": "change_parameter",
    "change_parameter_char_to_character": "change_parameter",
    "change_field_int_to_double": "change_field",
    "change_field_char_to_character": "change_field",
    "change_local_int_to_double": "change_local",
    "change_local_char_to_character": "change_local",
}
_TYPE_PAIRS = {
    "int_to_double": ("int", "double", "double"),
    "char_to_character": ("char", "Character", "class Character"),
}
_RESERVED = frozenset({
    "alignas", "alignof", "and", "and_eq", "asm", "auto", "bitand", "bitor",
    "bool", "break", "case", "catch", "char", "char16_t", "char32_t",
    "character", "class", "compl", "concept", "const", "consteval",
    "constexpr", "constinit", "const_cast", "continue", "co_await",
    "co_return", "co_yield", "decltype", "default", "delete", "do", "double",
    "dynamic_cast", "else", "enum", "explicit", "export", "extern", "false",
    "float", "for", "friend", "goto", "if", "inline", "int", "long",
    "mutable", "namespace", "new", "noexcept", "not", "not_eq", "nullptr",
    "operator", "or", "or_eq", "private", "protected", "public", "register",
    "reinterpret_cast", "requires", "return", "self", "short", "signed",
    "sizeof", "static", "static_assert", "static_cast", "struct", "switch",
    "template", "this", "thread_local", "throw", "true", "try", "typedef",
    "typeid", "typename", "union", "unsigned", "using", "virtual", "void",
    "volatile", "wchar_t", "while", "xor", "xor_eq", "as", "assert", "async",
    "await", "def", "del", "elif", "except", "finally", "from", "global",
    "import", "in", "is", "lambda", "none", "nonlocal", "pass", "raise",
    "with", "yield",
})


def _name(rng: random.Random, used: set[str], *, pascal: bool = False) -> str:
    return random_identifier(rng, used, pascal=pascal, reserved=_RESERVED)


def _move_out_variant(rng: random.Random, family: str, used: set[str]) -> dict[str, object]:
    count = int(family.rsplit("_", 1)[1])
    cls = _name(rng, used, pascal=True)
    field = _name(rng, used)
    param = _name(rng, used)
    bodies = (
        f"return {field};",
        f"return {field} + 1;",
        f"return {field} * 2;",
    )
    methods = []
    for index in range(count):
        methods.append({
            "name": _name(rng, used),
            "return_type": "int",
            "body": bodies[index],
        })
    return {"cls": cls, "field": field, "param": param, "methods": methods}


def _rename_property_variant(rng: random.Random, used: set[str]) -> dict[str, object]:
    return {
        "cls": _name(rng, used, pascal=True),
        "param": _name(rng, used),
        "old_prop": _name(rng, used),
        "new_prop": _name(rng, used),
        "getter": _name(rng, used),
    }


def _rename_method_variant(rng: random.Random, used: set[str]) -> dict[str, object]:
    return {
        "cls": _name(rng, used, pascal=True),
        "param": _name(rng, used),
        "field": _name(rng, used),
        "old_method": _name(rng, used),
        "new_method": _name(rng, used),
        "caller": _name(rng, used),
    }


def _rename_class_variant(rng: random.Random, used: set[str]) -> dict[str, object]:
    return {
        "cls": _name(rng, used, pascal=True),
        "new_cls": _name(rng, used, pascal=True),
        "other_cls": _name(rng, used, pascal=True),
        "param1": _name(rng, used),
        "param2": _name(rng, used),
        "field1": _name(rng, used),
        "field2": _name(rng, used),
        "method1": _name(rng, used),
        "method2": _name(rng, used),
        "builder": _name(rng, used),
    }


def _rename_local_variant(rng: random.Random, used: set[str]) -> dict[str, object]:
    return {
        "fn": _name(rng, used),
        "param": _name(rng, used),
        "old_local": _name(rng, used),
        "new_local": _name(rng, used),
    }


def _rename_parameter_variant(rng: random.Random, used: set[str]) -> dict[str, object]:
    return {
        "fn": _name(rng, used),
        "old_param": _name(rng, used),
        "new_param": _name(rng, used),
        "other_param": _name(rng, used),
    }


def _rename_loop_variable_variant(rng: random.Random, used: set[str]) -> dict[str, object]:
    return {
        "fn": _name(rng, used),
        "count": _name(rng, used),
        "total": _name(rng, used),
        "old_var": _name(rng, used),
        "new_var": _name(rng, used),
    }


def _change_type_variant(
    rng: random.Random, family: str, used: set[str],
) -> dict[str, object]:
    _, target, pair_name = family.split("_", 2)
    old_type, new_type, new_type_question = _TYPE_PAIRS[pair_name]
    variant: dict[str, object] = {
        "old_type": old_type,
        "new_type": new_type,
        "new_type_question": new_type_question,
        "character_field": _name(rng, used),
    }
    if target == "parameter":
        variant["fn"] = _name(rng, used)
        variant["param"] = _name(rng, used)
    elif target == "field":
        variant["cls"] = _name(rng, used, pascal=True)
        variant["field"] = _name(rng, used)
    elif target == "local":
        variant["fn"] = _name(rng, used)
        variant["local"] = _name(rng, used)
    else:
        raise ValueError(f"unknown type-change target: {family}")
    return variant


def _random_variant(
    rng: random.Random, family: str, used: set[str],
) -> dict[str, object]:
    if family.startswith("move_out_"):
        return _move_out_variant(rng, family, used)
    if family == "rename_property":
        return _rename_property_variant(rng, used)
    if family == "rename_method":
        return _rename_method_variant(rng, used)
    if family == "rename_class":
        return _rename_class_variant(rng, used)
    if family == "rename_local":
        return _rename_local_variant(rng, used)
    if family == "rename_parameter":
        return _rename_parameter_variant(rng, used)
    if family == "rename_loop_variable":
        return _rename_loop_variable_variant(rng, used)
    if family.startswith("change_"):
        return _change_type_variant(rng, family, used)
    raise ValueError(f"unknown refactoring family: {family}")


def random_variants(
    seed: int, variants_per_family: int = 3,
) -> dict[str, list[dict[str, object]]]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set(_RESERVED)
    return {
        family: [
            _random_variant(rng, family, used)
            for _ in range(variants_per_family)
        ]
        for family in FAMILY_LANGUAGES
    }


def _render_records(
    variants: dict[str, list[dict[str, object]]],
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for family, family_variants in variants.items():
        template_family = _TEMPLATE_FAMILY[family]
        for language in FAMILY_LANGUAGES[family]:
            suffix = _LANGUAGE_SUFFIXES[language]
            source_template = _ENV.get_template(
                f"{template_family}.source.{suffix}.j2"
            )
            answer_template = _ENV.get_template(
                f"{template_family}.{suffix}.j2"
            )
            question_template = _ENV.get_template(
                f"{template_family}.question.j2"
            )
            for variant in family_variants:
                output.append({
                    "context": [{
                        "type": "code",
                        "text": source_template.render(language=language, **variant),
                    }],
                    "question": question_template.render(language=language, **variant),
                    "answer": answer_template.render(language=language, **variant),
                    "epoch": -1,
                    "output_type": "code",
                })
    return output


def random_records(
    seed: int, variants_per_family: int = 3,
) -> list[dict[str, object]]:
    return _render_records(random_variants(seed, variants_per_family))
