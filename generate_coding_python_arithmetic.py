"""Generate Python arithmetic-helper code examples from Jinja templates."""

from __future__ import annotations

import json
from pathlib import Path

from static_code_generator import CodeTemplateDataset

ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / "curriculum_qa" / "coding_python_arithmetic.jsonl"

FAMILIES = {
    "sum_print": {"suffix": "py", "placeholders": ("fn", "a", "b", "result"), "static": {"fn": "sum_and_print", "a": "a", "b": "b", "result": "result"}},
    "sum_log": {"suffix": "py", "placeholders": ("fn", "a", "b", "c", "result"), "static": {"fn": "sum_and_log", "a": "a", "b": "b", "c": "c", "result": "result"}},
    "sum_append": {"suffix": "py", "placeholders": ("fn", "a", "b", "result"), "static": {"fn": "sum_and_append", "a": "a", "b": "b", "result": "result", "results": "results"}},
    "sum_remove": {"suffix": "py", "placeholders": ("fn", "a", "b", "c", "result"), "static": {"fn": "sum_and_remove", "a": "a", "b": "b", "c": "c", "result": "result", "results": "results"}},
    "difference_print": {"suffix": "py", "placeholders": ("fn", "a", "b", "c", "result"), "static": {"fn": "difference_and_print", "a": "a", "b": "b", "c": "c", "result": "result"}},
    "difference_log": {"suffix": "py", "placeholders": ("fn", "a", "b", "result"), "static": {"fn": "difference_and_log", "a": "a", "b": "b", "result": "result"}},
    "difference_append": {"suffix": "py", "placeholders": ("fn", "a", "b", "c", "result"), "static": {"fn": "difference_and_append", "a": "a", "b": "b", "c": "c", "result": "result", "results": "results"}},
    "difference_remove": {"suffix": "py", "placeholders": ("fn", "a", "b", "result"), "static": {"fn": "difference_and_remove", "a": "a", "b": "b", "result": "result", "results": "results"}},
    "product_print": {"suffix": "py", "placeholders": ("fn", "a", "b", "result"), "static": {"fn": "product_and_print", "a": "a", "b": "b", "result": "result"}},
    "product_log": {"suffix": "py", "placeholders": ("fn", "a", "b", "c", "result"), "static": {"fn": "product_and_log", "a": "a", "b": "b", "c": "c", "result": "result"}},
    "product_append": {"suffix": "py", "placeholders": ("fn", "a", "b", "result"), "static": {"fn": "product_and_append", "a": "a", "b": "b", "result": "result", "results": "results"}},
    "product_remove": {"suffix": "py", "placeholders": ("fn", "a", "b", "c", "result"), "static": {"fn": "product_and_remove", "a": "a", "b": "b", "c": "c", "result": "result", "results": "results"}},
}
DATASET = CodeTemplateDataset("coding_python_arithmetic", FAMILIES)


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
