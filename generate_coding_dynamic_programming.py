"""Generate dynamic-programming code examples from Jinja templates."""

from __future__ import annotations

import json
from pathlib import Path

from static_code_generator import CodeTemplateDataset

ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / "curriculum_qa" / "coding_dynamic_programming.jsonl"

FAMILIES = {
    "fibonacci_recursive": {
        "suffix": "py",
        "placeholders": ("fn", "n"),
        "static": {"fn": "fibonacci_recursive", "n": "n"},
    },
    "fibonacci_iterative": {
        "suffix": "py",
        "placeholders": ("fn", "n", "previous", "current", "loop_var"),
        "static": {"fn": "fibonacci_iterative", "n": "n", "previous": "previous", "current": "current", "loop_var": "_"},
    },
    "climb_stairs": {
        "suffix": "py",
        "placeholders": ("fn", "n", "previous", "current", "loop_var"),
        "static": {"fn": "climb_stairs", "n": "n", "previous": "previous", "current": "current", "loop_var": "_"},
    },
    "min_cost_climbing_stairs": {
        "suffix": "py",
        "placeholders": ("fn", "cost", "previous", "current", "price"),
        "static": {"fn": "min_cost_climbing_stairs", "cost": "cost", "previous": "previous", "current": "current", "price": "price"},
    },
    "count_coin_combinations": {
        "suffix": "py",
        "placeholders": ("fn", "amount", "coins", "ways", "coin", "value"),
        "static": {"fn": "count_coin_combinations", "amount": "amount", "coins": "coins", "ways": "ways", "coin": "coin", "value": "value"},
    },
    "house_robber": {
        "suffix": "py",
        "placeholders": ("fn", "values", "previous", "current", "value"),
        "static": {"fn": "house_robber", "values": "values", "previous": "previous", "current": "current", "value": "value"},
    },
    "unique_grid_paths": {
        "suffix": "py",
        "placeholders": ("fn", "rows", "columns", "paths", "row_loop", "column"),
        "static": {"fn": "unique_grid_paths", "rows": "rows", "columns": "columns", "paths": "paths", "row_loop": "_", "column": "column"},
    },
    "maximum_subarray_sum": {
        "suffix": "py",
        "placeholders": ("fn", "values", "best_ending", "best", "value"),
        "static": {"fn": "maximum_subarray_sum", "values": "values", "best_ending": "best_ending", "best": "best", "value": "value"},
    },
    "knapsack": {
        "suffix": "py",
        "placeholders": ("fn", "capacity", "weights", "values", "best", "weight", "value", "limit"),
        "static": {"fn": "knapsack", "capacity": "capacity", "weights": "weights", "values": "values", "best": "best", "weight": "weight", "value": "value", "limit": "limit"},
    },
    "longest_common_subsequence": {
        "suffix": "py",
        "placeholders": ("fn", "left", "right", "lengths", "i", "left_item", "j", "right_item"),
        "static": {"fn": "longest_common_subsequence", "left": "left", "right": "right", "lengths": "lengths", "i": "i", "left_item": "left_item", "j": "j", "right_item": "right_item"},
    },
}
DATASET = CodeTemplateDataset("coding_dynamic_programming", FAMILIES)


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
