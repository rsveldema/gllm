"""Generate Python and C++ design-pattern QA records for each epoch.

Each generated example uses fresh class, property, method, local, and contained
type names. The examples are training-only epoch-generator data so they do not
change the static validation vocabulary or tokenizer merges.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from generator_names import random_identifier

ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / "curriculum_qa" / "coding_design_patterns_train.jsonl"
VALIDATION_PATH = ROOT / "curriculum_qa" / "coding_design_patterns_validation.jsonl"
_ENV = Environment(
    loader=FileSystemLoader(ROOT / "templates" / "design_patterns"),
    undefined=StrictUndefined,
    keep_trailing_newline=True,
    autoescape=False,
)
_LANGUAGE_SUFFIXES = {"Python": "py", "C++": "cpp"}
_PATTERN_FAMILIES = (
    "visitor", "decorator", "factory", "singleton", "builder", "prototype",
    "map_reduce", "adapter", "memento", "state", "strategy", "proxy",
    "facade", "template_method", "interface",
)


def _code_template(language: str, family: str):
    return _ENV.get_template(f"{family}.{_LANGUAGE_SUFFIXES[language]}.j2")


_PATTERNS = {
    family: _ENV.get_template(f"{family}.question.j2")
    for family in _PATTERN_FAMILIES
}

_FAMILY_PLACEHOLDERS = {
    "visitor": ("element", "visitor", "value", "handler", "accept", "visit"),
    "decorator": ("component", "decorator", "inner", "value", "operation"),
    "factory": ("product", "factory", "value", "describe", "create"),
    "singleton": (
        "cls", "instance", "field", "value", "get_instance", "set_value", "get_value",
    ),
    "builder": (
        "product", "builder", "value", "field", "describe", "with_value", "build",
    ),
    "prototype": ("cls", "value", "clone", "describe"),
    "map_reduce": ("cls", "items", "item", "result", "total", "map", "reduce"),
    "adapter": ("adaptee", "adapter", "wrapped", "value", "specific_request", "request"),
    "memento": (
        "memento", "originator", "value", "snapshot", "get_value", "save", "restore",
    ),
    "state": (
        "state", "context", "current", "initial", "next_state", "value",
        "handle", "transition", "execute",
    ),
    "strategy": (
        "strategy", "context", "selected", "initial", "value", "execute", "run",
    ),
    "proxy": ("subject", "proxy", "target", "wrapped", "value", "request"),
    "facade": (
        "first", "second", "facade", "one_service", "two_service", "one", "two",
        "value", "step_one", "step_two", "run",
    ),
    "template_method": ("base", "derived", "value", "step", "run"),
    "interface": (
        "interface", "field", "method", "label", "run", "items", "item",
        "results", "value",
    ),
}
_PASCAL_PLACEHOLDERS = frozenset({
    "element", "visitor", "component", "decorator", "product", "factory", "cls",
    "builder", "adaptee", "adapter", "memento", "originator", "state", "context",
    "strategy", "subject", "proxy", "first", "second", "facade", "base", "derived",
    "interface",
})
_NUMERIC_ONLY_FAMILIES = frozenset({
    "visitor", "decorator", "map_reduce", "template_method", "interface",
})
_TYPES = (
    ("int", "int", "integer"),
    ("float", "double", "number"),
    ("str", "std::string", "text"),
    ("bool", "bool", "boolean"),
)
_NUMERIC_TYPES = _TYPES[:2]
_SYLLABLES = (
    "ba", "be", "bi", "bo", "ca", "ce", "co", "da", "de", "di", "do", "fa",
    "fe", "fi", "fo", "ga", "ge", "gi", "go", "ha", "he", "hi", "ho", "ka",
    "ke", "ki", "ko", "la", "le", "li", "lo", "ma", "me", "mi", "mo", "na",
    "ne", "ni", "no", "pa", "pe", "pi", "po", "ra", "re", "ri", "ro", "sa",
    "se", "si", "so", "ta", "te", "ti", "to", "va", "ve", "vi", "vo", "wa",
    "we", "wi", "wo", "za", "ze", "zi", "zo",
)


TRAIN_VARIANTS = {
    "interface": [
        {
            "interface": "ShapeInterface",
            "concrete1": "CircleShape",
            "concrete2": "SquareShape",
            "field": "size_value",
            "method": "measure_shape",
            "label": "describe_shape",
            "run": "run_shapes",
            "items": "shape_items",
            "item": "shape_item",
            "results": "shape_results",
            "value": "input_value",
            "py_type": "int",
            "cpp_type": "int",
            "type_label": "integer",
        },
    ],
    "state": [
        {
            "state": "StateHandler",
            "context": "StateContext",
            "current": "current_value",
            "initial": "initial_state",
            "next_state": "next_state",
            "value": "state_value",
            "handle": "handle_state",
            "transition": "transition_state",
            "execute": "execute_state",
            "py_type": "int",
            "cpp_type": "int",
            "type_label": "integer",
        },
    ],
}

VALIDATION_VARIANTS = {
    "state": [
        {
            "state": "ModeHandler",
            "context": "ModeContext",
            "current": "active_mode",
            "initial": "start_mode",
            "next_state": "next_mode",
            "value": "mode_value",
            "handle": "perform_mode",
            "transition": "switch_mode",
            "execute": "apply_mode",
            "py_type": "int",
            "cpp_type": "int",
            "type_label": "integer",
        },
    ],
}


def _random_name(rng: random.Random, used: set[str], *, pascal: bool) -> str:
    return random_identifier(rng, used, pascal=pascal)


def _random_variant(
    rng: random.Random, family: str, used: set[str],
) -> dict[str, str]:
    types = _NUMERIC_TYPES if family in _NUMERIC_ONLY_FAMILIES else _TYPES
    py_type, cpp_type, type_label = rng.choice(types)
    variant = {
        placeholder: _random_name(
            rng, used, pascal=placeholder in _PASCAL_PLACEHOLDERS,
        )
        for placeholder in _FAMILY_PLACEHOLDERS[family]
    }
    if family == "interface":
        count = rng.choice((2, 3))
        for index in range(1, count + 1):
            variant[f"concrete{index}"] = _random_name(rng, used, pascal=True)
    variant.update(
        py_type=py_type, cpp_type=cpp_type, type_label=type_label,
    )
    return variant


def random_variants(
    seed: int, variants_per_family: int = 3,
) -> dict[str, list[dict[str, str]]]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set()
    return {
        family: [
            _random_variant(rng, family, used)
            for _ in range(variants_per_family)
        ]
        for family in _PATTERNS
    }


def _interface_concretes(variant: dict[str, str]) -> list[str]:
    return [
        variant[f"concrete{index}"]
        for index in range(1, len(variant) + 1)
        if f"concrete{index}" in variant
    ]


def _render_records(variants: dict[str, list[dict[str, str]]]) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for family, family_variants in variants.items():
        for language in ("Python", "C++"):
            question_template = _PATTERNS[family]
            code_template = _code_template(language, family)
            for variant in family_variants:
                values = dict(variant)
                if family == "interface":
                    concretes = _interface_concretes(variant)
                    values["concretes"] = concretes
                    values["concrete_phrase"] = (
                        f"{', '.join(concretes[:-1])} and {concretes[-1]}"
                        if len(concretes) > 1 else concretes[0]
                    )
                output.append({
                    "context": [],
                    "question": question_template.render(
                        language=language, **values,
                    ),
                    "answer": code_template.render(**values),
                    "epoch": -1,
                    "output_type": "code",
                })
    return output


def random_records(
    seed: int, variants_per_family: int = 3,
) -> list[dict[str, object]]:
    return _render_records(random_variants(seed, variants_per_family))


def records(split: str) -> list[dict[str, object]]:
    variants = TRAIN_VARIANTS if split == "train" else VALIDATION_VARIANTS
    return _render_records(variants)


def main() -> None:
    for path, split in ((TRAIN_PATH, "train"), (VALIDATION_PATH, "validation")):
        rows = records(split)
        path.write_text(
            "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows),
            encoding="utf-8",
        )
        print(f"wrote {len(rows)} records to {path}")


if __name__ == "__main__":
    main()
