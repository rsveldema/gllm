"""Generate small Python function-writing examples from Jinja templates."""

from __future__ import annotations

import json
from pathlib import Path

from static_code_generator import CodeTemplateDataset

ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / "curriculum_qa" / "coding_functions.jsonl"

FAMILIES = {
    "double": {
        "suffix": "py",
        "placeholders": ("fn", "param"),
        "static": {"fn": "double", "param": "x"},
    },
    "add": {
        "suffix": "py",
        "placeholders": ("fn", "left", "right"),
        "static": {"fn": "add", "left": "a", "right": "b"},
    },
    "larger": {
        "suffix": "py",
        "placeholders": ("fn", "left", "right"),
        "static": {"fn": "larger", "left": "a", "right": "b"},
    },
    "last_item": {
        "suffix": "py",
        "placeholders": ("fn", "items"),
        "static": {"fn": "last_item", "items": "items"},
    },
    "count_vowels": {
        "suffix": "py",
        "placeholders": ("fn", "text", "total", "ch"),
        "static": {"fn": "count_vowels", "text": "text", "total": "total", "ch": "ch"},
    },
}
DATASET = CodeTemplateDataset("coding_functions", FAMILIES)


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
