"""Generate Python generator, pytest, and GoogleTest QA records with fresh names."""

from __future__ import annotations

import json
import random
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from generator_names import random_identifier

ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / "curriculum_qa" / "coding_unit_tests_train.jsonl"
VALIDATION_PATH = ROOT / "curriculum_qa" / "coding_unit_tests_validation.jsonl"
_ENV = Environment(
    loader=FileSystemLoader(ROOT / "templates" / "unit_tests"),
    undefined=StrictUndefined,
    keep_trailing_newline=True,
    autoescape=False,
)
_RESERVED = frozenset({
    "and", "as", "assert", "break", "class", "const", "continue", "def",
    "else", "false", "for", "from", "if", "import", "in", "int", "is",
    "none", "not", "or", "pass", "return", "self", "true", "while", "yield",
})


def _name(
    rng: random.Random, used: set[str], *, pascal: bool = False,
) -> str:
    return random_identifier(rng, used, pascal=pascal, reserved=_RESERVED)


def _variant(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {
        "node_class": _name(rng, used, pascal=True),
        "value_param": _name(rng, used),
        "next_param": _name(rng, used),
        "value_field": _name(rng, used),
        "next_field": _name(rng, used),
        "iterator_fn": _name(rng, used),
        "head_param": _name(rng, used),
        "current_local": _name(rng, used),
        "test_fn": _name(rng, used),
        "expected_param": _name(rng, used),
        "contract_fn": _name(rng, used),
        "balance_param": _name(rng, used),
        "debit_param": _name(rng, used),
        "result_local": _name(rng, used),
        "test_suite": _name(rng, used, pascal=True),
        "test_name": _name(rng, used, pascal=True),
    }


def random_variants(
    seed: int, variants_per_family: int = 3,
) -> list[dict[str, str]]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set(_RESERVED)
    return [_variant(rng, used) for _ in range(variants_per_family)]


TRAIN_VARIANTS = random_variants(7213, 2)
VALIDATION_VARIANTS = random_variants(9000, 1)
_FIXED_NAMES = frozenset(
    value.casefold()
    for variants in (TRAIN_VARIANTS, VALIDATION_VARIANTS)
    for variant in variants
    for value in variant.values()
)


def _render_records(variants: list[dict[str, str]]) -> list[dict[str, object]]:
    linked_list = _ENV.get_template("linked_list.py.j2")
    linked_question = _ENV.get_template("linked_list.question.j2")
    pytest_answer = _ENV.get_template("pytest.py.j2")
    contract = _ENV.get_template("contract.cpp.j2")
    googletest_answer = _ENV.get_template("googletest.cpp.j2")
    output: list[dict[str, object]] = []
    for variant in variants:
        linked_code = linked_list.render(**variant)
        contract_code = contract.render(**variant)
        output.extend((
            {
                "context": [],
                "question": linked_question.render(**variant).strip(),
                "answer": linked_code,
                "epoch": -1,
                "output_type": "code",
            },
            {
                "context": [{"type": "code", "text": linked_code}],
                "question": "create a unit test for it",
                "answer": pytest_answer.render(**variant),
                "epoch": -1,
                "output_type": "code",
            },
            {
                "context": [{"type": "code", "text": contract_code}],
                "question": "create a unit test for it",
                "answer": googletest_answer.render(**variant),
                "epoch": -1,
                "output_type": "code",
            },
        ))
    return output


def records(split: str) -> list[dict[str, object]]:
    if split not in {"train", "validation"}:
        raise ValueError("split must be train or validation")
    return _render_records(
        TRAIN_VARIANTS if split == "train" else VALIDATION_VARIANTS,
    )


def random_records(
    seed: int, variants_per_family: int = 3,
) -> list[dict[str, object]]:
    return _render_records(random_variants(seed, variants_per_family))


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
