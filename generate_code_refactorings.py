"""Generate Python and C++ code-refactoring QA records for each epoch.

Families cover moving C++ constructors and 1-3 tiny method definitions out of
the class body, renaming a class property/method/class/local variable/
parameter/loop variable, changing the type of a C++ parameter/field/local
from int to double or char to class Character, flattening a nested C++ loop,
unrolling a C++ loop, inlining a C++ function, converting a Python or C++ for
loop into a for-each call whose lambda holds the loop body, converting a Python
for loop over a list into a list comprehension, splitting multiple Python
statements on one line onto separate lines, changing an array of C++ structs
into separate field arrays with updated usage, moving a global variable and its
function into a class with private state and public methods, replacing a global
variable shared by two threads with an atomic integer, changing a global raw
pointer to std::shared_ptr, and changing a local new'd raw pointer passed to
another function to std::unique_ptr. Every epoch renders fresh identifiers from
external Jinja2 templates.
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
    "flatten_nested_loop": ("C++",),
    "unroll_loop": ("C++",),
    "inline_function": ("C++",),
    "array_of_objects_to_arrays": ("C++",),
    "global_variables_to_object": ("C++",),
    "global_variable_to_atomic": ("C++",),
    "for_loop_to_for_each": ("Python", "C++"),
    "raw_pointer_global_to_shared_ptr": ("C++",),
    "raw_pointer_local_to_unique_ptr": ("C++",),
    "for_loop_to_list_comprehension": ("Python",),
    "split_single_line_statements": ("Python",),
    "use_frozen_dict": ("Python",),
    "if_elif_to_match": ("Python",),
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


def _flatten_nested_loop_variant(rng: random.Random, used: set[str]) -> dict[str, object]:
    return {
        "fn": _name(rng, used),
        "bound": _name(rng, used),
        "outer": _name(rng, used),
        "inner": _name(rng, used),
        "index": _name(rng, used),
        "total": _name(rng, used),
    }


def _unroll_loop_variant(rng: random.Random, used: set[str]) -> dict[str, object]:
    return {
        "fn": _name(rng, used),
        "bound": _name(rng, used),
        "index": _name(rng, used),
        "total": _name(rng, used),
    }


def _split_single_line_statements_variant(
    rng: random.Random, used: set[str],
) -> dict[str, object]:
    return {
        "fn": _name(rng, used),
        "numbers": _name(rng, used),
        "bind": _name(rng, used),
    }


def _use_frozen_dict_variant(
    rng: random.Random, used: set[str],
) -> dict[str, object]:
    return {
        "fn": _name(rng, used),
        "mapping": _name(rng, used),
        "key": _name(rng, used),
        "value": _name(rng, used),
    }


def _if_elif_to_match_variant(
    rng: random.Random, used: set[str], variant_index: int,
) -> dict[str, object]:
    elif_count = 2 + variant_index % 5
    values = rng.sample(range(1, 30), elif_count + 1)
    return {
        "fn": _name(rng, used),
        "param": _name(rng, used),
        "result": _name(rng, used),
        "values": values,
        "outcomes": [f"matched_{value}" for value in values],
        "default": "no_match",
    }


def _for_loop_to_list_comprehension_variant(
    rng: random.Random, used: set[str],
) -> dict[str, object]:
    return {
        "fn": _name(rng, used),
        "items": _name(rng, used),
        "item": _name(rng, used),
        "results": _name(rng, used),
    }


def _raw_pointer_global_to_shared_ptr_variant(
    rng: random.Random, used: set[str],
) -> dict[str, object]:
    return {
        "pointer": _name(rng, used),
        "fn": _name(rng, used),
        "value": _name(rng, used),
    }


def _raw_pointer_local_to_unique_ptr_variant(
    rng: random.Random, used: set[str],
) -> dict[str, object]:
    return {
        "local": _name(rng, used),
        "fn": _name(rng, used),
        "callee": _name(rng, used),
        "param": _name(rng, used),
        "value": _name(rng, used),
    }


def _for_loop_to_for_each_variant(
    rng: random.Random, used: set[str],
) -> dict[str, object]:
    return {
        "fn": _name(rng, used),
        "items": _name(rng, used),
        "item": _name(rng, used),
        "total": _name(rng, used),
        "results": _name(rng, used),
    }


def _array_of_objects_to_arrays_variant(
    rng: random.Random, used: set[str],
) -> dict[str, object]:
    return {
        "cls": _name(rng, used, pascal=True),
        "type1": _name(rng, used, pascal=True),
        "type2": _name(rng, used, pascal=True),
        "field1": _name(rng, used),
        "field2": _name(rng, used),
        "fn": _name(rng, used),
        "values": _name(rng, used),
        "index": _name(rng, used),
        "new1": _name(rng, used),
        "new2": _name(rng, used),
        "size": 1024,
    }


def _inline_function_variant(rng: random.Random, used: set[str]) -> dict[str, object]:
    return {
        "helper": _name(rng, used),
        "caller": _name(rng, used),
        "param": _name(rng, used),
        "value": _name(rng, used),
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


def _global_variable_to_atomic_variant(
    rng: random.Random, used: set[str], variant_index: int,
) -> dict[str, object]:
    placement = variant_index % 4
    return {
        "variable": _name(rng, used),
        "thread1": _name(rng, used),
        "thread2": _name(rng, used),
        "local1": _name(rng, used),
        "local2": _name(rng, used),
        "local3": _name(rng, used),
        "local4": _name(rng, used),
        "local_before": placement in (0, 1),
        "local_after": placement in (0, 2),
    }


def _global_variables_to_object_variant(
    rng: random.Random, used: set[str],
) -> dict[str, object]:
    return {
        "variable": _name(rng, used),
        "fn": _name(rng, used),
        "cls": _name(rng, used, pascal=True),
    }


def _random_variant(
    rng: random.Random, family: str, used: set[str], variant_index: int = 0,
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
    if family == "flatten_nested_loop":
        return _flatten_nested_loop_variant(rng, used)
    if family == "unroll_loop":
        return _unroll_loop_variant(rng, used)
    if family == "inline_function":
        return _inline_function_variant(rng, used)
    if family == "for_loop_to_for_each":
        return _for_loop_to_for_each_variant(rng, used)
    if family == "for_loop_to_list_comprehension":
        return _for_loop_to_list_comprehension_variant(rng, used)
    if family == "split_single_line_statements":
        return _split_single_line_statements_variant(rng, used)
    if family == "use_frozen_dict":
        return _use_frozen_dict_variant(rng, used)
    if family == "if_elif_to_match":
        return _if_elif_to_match_variant(rng, used, variant_index)
    if family == "raw_pointer_global_to_shared_ptr":
        return _raw_pointer_global_to_shared_ptr_variant(rng, used)
    if family == "raw_pointer_local_to_unique_ptr":
        return _raw_pointer_local_to_unique_ptr_variant(rng, used)
    if family == "array_of_objects_to_arrays":
        return _array_of_objects_to_arrays_variant(rng, used)
    if family == "global_variables_to_object":
        return _global_variables_to_object_variant(rng, used)
    if family == "global_variable_to_atomic":
        return _global_variable_to_atomic_variant(rng, used, variant_index)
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
            _random_variant(rng, family, used, variant_index)
            for variant_index in range(variants_per_family)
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
