"""Generate Python and C++ answer-style code examples from Jinja templates."""

from __future__ import annotations

from static_code_generator import CodeTemplateDataset

FAMILIES = {
    "python_square": {
        "suffix": "py",
        "context": True,
        "source_suffix": "py",
        "placeholders": ("ctx_fn", "fn", "param"),
        "static": {"ctx_fn": "cube", "fn": "square", "param": "x"},
    },
    "python_add": {
        "suffix": "py",
        "context": True,
        "source_suffix": "py",
        "placeholders": ("ctx_fn", "fn", "left", "right"),
        "static": {"ctx_fn": "subtract", "fn": "add", "left": "a", "right": "b"},
    },
    "cpp_square": {
        "suffix": "cpp",
        "context": True,
        "source_suffix": "cpp",
        "placeholders": ("ctx_fn", "fn", "param"),
        "static": {"ctx_fn": "cube", "fn": "square", "param": "x"},
    },
}
DATASET = CodeTemplateDataset("code_answers", FAMILIES)


def records(split: str = "train") -> list[dict[str, object]]:
    return DATASET.records(split)


def random_variants(seed: int, variants_per_family: int = 3):
    return DATASET.random_variants(seed, variants_per_family)


def random_records(seed: int, variants_per_family: int = 3) -> list[dict[str, object]]:
    return DATASET.random_records(seed, variants_per_family)

