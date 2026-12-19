"""Generate static language-translation examples from Jinja templates."""

from __future__ import annotations

import json
from pathlib import Path

from static_code_generator import CodeTemplateDataset

ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / "curriculum_qa" / "code_translation.jsonl"

FAMILIES = {
    "square_cpp_to_python": {"suffix": "py", "source_suffix": "cpp", "context": True, "question_template": "cpp_to_python.question.j2", "placeholders": ("fn", "param"), "static": {"fn": "square", "param": "x"}},
    "cube_cpp_to_python": {"suffix": "py", "source_suffix": "cpp", "question_template": "cpp_to_python_fenced.question.j2", "placeholders": ("fn", "param"), "static": {"fn": "cube", "param": "x"}},
    "clamp_cpp_to_python": {"suffix": "py", "source_suffix": "cpp", "context": True, "question_template": "cpp_to_python.question.j2", "placeholders": ("fn", "x", "low", "high"), "static": {"fn": "clamp", "x": "x", "low": "low", "high": "high"}},
    "is_even_cpp_to_python": {"suffix": "py", "source_suffix": "cpp", "question_template": "cpp_to_python_fenced.question.j2", "placeholders": ("fn", "x"), "static": {"fn": "is_even", "x": "x"}},
    "sum_to_cpp_to_python": {"suffix": "py", "source_suffix": "cpp", "context": True, "question_template": "cpp_to_python.question.j2", "placeholders": ("fn", "n", "total", "i"), "static": {"fn": "sum_to", "n": "n", "total": "total", "i": "i"}},
    "count_positive_cpp_to_python": {"suffix": "py", "source_suffix": "cpp", "question_template": "cpp_to_python_fenced.question.j2", "placeholders": ("fn", "values", "count", "value"), "static": {"fn": "count_positive", "values": "values", "count": "count", "value": "value"}},
    "larger_cpp_to_python": {"suffix": "py", "source_suffix": "cpp", "context": True, "question_template": "cpp_to_python.question.j2", "placeholders": ("fn", "a", "b"), "static": {"fn": "larger", "a": "a", "b": "b"}},
    "contains_zero_cpp_to_python": {"suffix": "py", "source_suffix": "cpp", "question_template": "cpp_to_python_fenced.question.j2", "placeholders": ("fn", "values", "value"), "static": {"fn": "contains_zero", "values": "values", "value": "value"}},
    "count_down_cpp_to_python": {"suffix": "py", "source_suffix": "cpp", "context": True, "question_template": "cpp_to_python.question.j2", "placeholders": ("fn", "n", "count"), "static": {"fn": "count_down", "n": "n", "count": "count"}},
    "greet_cpp_to_python": {"suffix": "py", "source_suffix": "cpp", "question_template": "cpp_to_python_fenced.question.j2", "placeholders": ("fn", "name"), "static": {"fn": "greet", "name": "name"}},
    "doubled_cpp_to_python": {"suffix": "py", "source_suffix": "cpp", "context": True, "question_template": "cpp_to_python.question.j2", "placeholders": ("fn", "values", "result", "value"), "static": {"fn": "doubled", "values": "values", "result": "result", "value": "value"}},
    "in_range_cpp_to_python": {"suffix": "py", "source_suffix": "cpp", "question_template": "cpp_to_python_fenced.question.j2", "placeholders": ("fn", "x", "low", "high"), "static": {"fn": "in_range", "x": "x", "low": "low", "high": "high"}},
    "square_python_to_rust": {"suffix": "rs", "source_suffix": "py", "context": True, "question_template": "python_to_rust.question.j2", "placeholders": ("fn", "x"), "static": {"fn": "square", "x": "x"}},
    "is_even_python_to_rust": {"suffix": "rs", "source_suffix": "py", "question_template": "python_to_rust_fenced.question.j2", "placeholders": ("fn", "x"), "static": {"fn": "is_even", "x": "x"}},
    "larger_python_to_rust": {"suffix": "rs", "source_suffix": "py", "context": True, "question_template": "python_to_rust.question.j2", "placeholders": ("fn", "a", "b"), "static": {"fn": "larger", "a": "a", "b": "b"}},
    "total_python_to_rust": {"suffix": "rs", "source_suffix": "py", "question_template": "python_to_rust_fenced.question.j2", "placeholders": ("fn", "values", "result", "value"), "static": {"fn": "total", "values": "values", "result": "result", "value": "value"}},
    "contains_zero_python_to_rust": {"suffix": "rs", "source_suffix": "py", "context": True, "question_template": "python_to_rust.question.j2", "placeholders": ("fn", "values", "value"), "static": {"fn": "contains_zero", "values": "values", "value": "value"}},
    "greet_python_to_rust": {"suffix": "rs", "source_suffix": "py", "question_template": "python_to_rust_fenced.question.j2", "placeholders": ("fn", "name"), "static": {"fn": "greet", "name": "name"}},
    "doubled_python_to_rust": {"suffix": "rs", "source_suffix": "py", "context": True, "question_template": "python_to_rust.question.j2", "placeholders": ("fn", "values", "result", "value"), "static": {"fn": "doubled", "values": "values", "result": "result", "value": "value"}},
    "count_positive_python_to_rust": {"suffix": "rs", "source_suffix": "py", "question_template": "python_to_rust_fenced.question.j2", "placeholders": ("fn", "values", "count", "value"), "static": {"fn": "count_positive", "values": "values", "count": "count", "value": "value"}},
    "square_rust_to_python": {"suffix": "py", "source_suffix": "rs", "context": True, "question_template": "rust_to_python.question.j2", "placeholders": ("fn", "x"), "static": {"fn": "square", "x": "x"}},
    "is_even_rust_to_python": {"suffix": "py", "source_suffix": "rs", "question_template": "rust_to_python_fenced.question.j2", "placeholders": ("fn", "x"), "static": {"fn": "is_even", "x": "x"}},
    "larger_rust_to_python": {"suffix": "py", "source_suffix": "rs", "context": True, "question_template": "rust_to_python.question.j2", "placeholders": ("fn", "a", "b"), "static": {"fn": "larger", "a": "a", "b": "b"}},
    "total_rust_to_python": {"suffix": "py", "source_suffix": "rs", "question_template": "rust_to_python_fenced.question.j2", "placeholders": ("fn", "values", "result", "value"), "static": {"fn": "total", "values": "values", "result": "result", "value": "value"}},
    "contains_zero_rust_to_python": {"suffix": "py", "source_suffix": "rs", "context": True, "question_template": "rust_to_python.question.j2", "placeholders": ("fn", "values", "value"), "static": {"fn": "contains_zero", "values": "values", "value": "value"}},
    "greet_rust_to_python": {"suffix": "py", "source_suffix": "rs", "question_template": "rust_to_python_fenced.question.j2", "placeholders": ("fn", "name"), "static": {"fn": "greet", "name": "name"}},
    "doubled_rust_to_python": {"suffix": "py", "source_suffix": "rs", "context": True, "question_template": "rust_to_python.question.j2", "placeholders": ("fn", "values", "result", "value"), "static": {"fn": "doubled", "values": "values", "result": "result", "value": "value"}},
    "count_positive_rust_to_python": {"suffix": "py", "source_suffix": "rs", "question_template": "rust_to_python_fenced.question.j2", "placeholders": ("fn", "values", "count", "value"), "static": {"fn": "count_positive", "values": "values", "count": "count", "value": "value"}},
}
DATASET = CodeTemplateDataset("code_translation_examples", FAMILIES)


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
