"""Generate code-generation examples from Jinja templates."""

from __future__ import annotations

import json
from pathlib import Path

from static_code_generator import CodeTemplateDataset

ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / "curriculum_qa" / "code_generation.jsonl"

FAMILIES = {
    "cpp_string_list": {
        "suffix": "cpp",
        "placeholders": ("cls", "field"),
        "pascal": ("cls",),
        "static": {"cls": "StringList", "field": "values"},
    },
    "cpp_limit_test": {
        "suffix": "cpp", "context": True, "source_suffix": "cpp",
        "placeholders": ("flag", "fn", "param", "test_fn"),
        "static": {"flag": "below_limit", "fn": "foo", "param": "x", "test_fn": "test_foo_at_limit"},
    },
    "python_limit_test": {
        "suffix": "py", "context": True, "source_suffix": "py",
        "placeholders": ("fn", "param", "test_cls", "test_method"),
        "pascal": ("test_cls",),
        "static": {"fn": "foo", "param": "x", "test_cls": "TestFoo", "test_method": "test_limit"},
    },
    "rust_limit_test": {
        "suffix": "rs", "context": True, "source_suffix": "rs",
        "placeholders": ("fn", "param", "module", "test_fn"),
        "static": {"fn": "foo", "param": "x", "module": "tests", "test_fn": "foo_checks_the_limit"},
    },
    "cpp_predicate_test": {
        "suffix": "cpp", "context": True, "source_suffix": "cpp",
        "placeholders": ("fn", "cb", "lambda_param", "test_fn"),
        "static": {"fn": "foo", "cb": "bar", "lambda_param": "x", "test_fn": "test_foo_with_bar"},
    },
    "python_predicate_test": {
        "suffix": "py", "context": True, "source_suffix": "py",
        "placeholders": ("fn", "cb", "test_cls", "test_fn", "value"),
        "pascal": ("test_cls",),
        "static": {"fn": "foo", "cb": "bar", "test_cls": "TestFoo", "test_fn": "test_negates_bar", "value": "value"},
    },
    "rust_predicate_test": {
        "suffix": "rs", "context": True, "source_suffix": "rs",
        "placeholders": ("fn", "cb", "module", "test_fn", "value", "arg_param"),
        "static": {"fn": "foo", "cb": "bar", "module": "tests", "test_fn": "foo_negates_bar", "value": "value", "arg_param": "arg"},
    },
    "python_memoize_fib": {
        "suffix": "py", "context": True, "source_suffix": "py",
        "placeholders": ("fn", "param"),
        "static": {"fn": "fib", "param": "n"},
    },
    "cpp_memoize_paths": {
        "suffix": "cpp", "context": True, "source_suffix": "cpp",
        "placeholders": ("fn_impl", "fn", "x_param", "y_param", "memo", "result"),
        "static": {"fn_impl": "paths_impl", "fn": "paths", "x_param": "x", "y_param": "y", "memo": "memo", "result": "result"},
    },
    "rust_memoize_stairs": {
        "suffix": "rs", "context": True, "source_suffix": "rs",
        "placeholders": ("fn", "inner_fn", "n_param", "memo"),
        "static": {"fn": "stairs", "inner_fn": "count", "n_param": "n", "memo": "memo"},
    },
}
DATASET = CodeTemplateDataset("code_generation", FAMILIES)


def records(split: str = "train") -> list[dict[str, object]]:
    return DATASET.records(split)


def random_variants(seed: int, variants_per_family: int = 3):
    return DATASET.random_variants(seed, variants_per_family)


def random_records(seed: int, variants_per_family: int = 3) -> list[dict[str, object]]:
    return DATASET.random_records(seed, variants_per_family)


def main() -> None:
    rows = records()
    TRAIN_PATH.write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )
    print(f"wrote {len(rows)} records to {TRAIN_PATH}")


if __name__ == "__main__":
    main()
