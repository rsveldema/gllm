"""Generate Python run-request training examples.

Examples cover extracting every nested function from a Python file into its own
file and checking whether ``readme.md`` documents a named feature. The target
is a ``run`` tool request whose payload is Python source code that does the
work. Templates under ``templates/code_run_requests/`` render fresh file,
function, and feature names every epoch.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from generator_names import random_identifier

ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / "curriculum_qa" / "coding_run_requests.jsonl"
_ENV = Environment(
    loader=FileSystemLoader(ROOT / "templates" / "code_run_requests"),
    undefined=StrictUndefined,
    keep_trailing_newline=True,
    autoescape=False,
)
_RESERVED = frozenset({
    "and", "as", "assert", "async", "await", "break", "class", "continue",
    "def", "del", "elif", "else", "except", "false", "finally", "for", "from",
    "global", "if", "import", "in", "is", "lambda", "none", "nonlocal", "not",
    "or", "pass", "raise", "return", "self", "true", "try", "while", "with",
    "yield",
})
_STATIC_VARIANTS = (
    {
        "family": "nested_functions",
        "filename": "foo.py",
        "outers": [{
            "name": "outer",
            "param": "value",
            "nested_functions": [
                {"name": "first_step", "param": "item", "op": "+", "constant": 1},
                {"name": "second_step", "param": "item", "op": "*", "constant": 2},
            ],
        }],
    },
    {
        "family": "nested_functions",
        "filename": "app.py",
        "outers": [{
            "name": "build_report",
            "param": "entry",
            "nested_functions": [
                {"name": "collect", "param": "value", "op": "+", "constant": 3},
            ],
        }],
    },
    {
        "family": "nested_functions",
        "filename": "utils.py",
        "outers": [
            {
                "name": "prepare",
                "param": "item",
                "nested_functions": [
                    {"name": "normalize", "param": "value", "op": "*", "constant": 2},
                    {"name": "format", "param": "value", "op": "+", "constant": 1},
                ],
            },
            {
                "name": "finish",
                "param": "item",
                "nested_functions": [
                    {"name": "save", "param": "value", "op": "-", "constant": 1},
                ],
            },
        ],
    },
    {
        "family": "documentation_check",
        "feature": "dummy",
        "filename": "readme.md",
    },
    {
        "family": "documentation_check",
        "feature": "telemetry",
        "filename": "readme.md",
    },
)


def _name(rng: random.Random, used: set[str]) -> str:
    return random_identifier(rng, used, reserved=_RESERVED)


def _render_run_request(
    question: str, code: str, context: list[dict[str, str]],
) -> dict[str, object]:
    code = code.strip() + "\n"
    answer = _ENV.get_template("run_request.json.j2").render(
        code_json=json.dumps(code),
    ).strip()
    return {
        "context": context,
        "question": question,
        "answer": answer,
        "epoch": -1,
        "output_type": "code",
    }


def _render_variant(variant: dict[str, object]) -> dict[str, object]:
    family = str(variant["family"])
    if family == "nested_functions":
        source = _ENV.get_template("nested_functions.source.py.j2").render(**variant)
        source = source.strip() + "\n"
        question = _ENV.get_template("nested_functions.question.j2").render(
            **variant,
        ).strip()
        code = _ENV.get_template("nested_functions.run.py.j2").render(**variant)
        return _render_run_request(
            question, code, [{"type": "code", "text": source}],
        )
    if family == "documentation_check":
        question = _ENV.get_template("documentation_check.question.j2").render(
            **variant,
        ).strip()
        code = _ENV.get_template("documentation_check.run.py.j2").render(**variant)
        return _render_run_request(question, code, [])
    raise ValueError(f"unknown run-request family: {family}")


def records() -> list[dict[str, object]]:
    return [_render_variant(variant) for variant in _STATIC_VARIANTS]


def random_variants(
    seed: int, variants_per_family: int = 3,
) -> list[dict[str, object]]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set(_RESERVED)
    variants: list[dict[str, object]] = []
    for index in range(variants_per_family):
        filename = f"{_name(rng, used).lower()}.py"
        outers = []
        for outer_index in range(1 + index % 2):
            nested_functions = []
            for _ in range(1 + (index + outer_index) % 3):
                nested_functions.append({
                    "name": _name(rng, used),
                    "param": _name(rng, used),
                    "op": rng.choice(("+", "-", "*")),
                    "constant": rng.randint(1, 9),
                })
            outers.append({
                "name": _name(rng, used),
                "param": _name(rng, used),
                "nested_functions": nested_functions,
            })
        variants.append({
            "family": "nested_functions",
            "filename": filename,
            "outers": outers,
        })
    for _ in range(variants_per_family):
        variants.append({
            "family": "documentation_check",
            "feature": _name(rng, used).lower(),
            "filename": "readme.md",
        })
    return variants


def random_records(
    seed: int, variants_per_family: int = 3,
) -> list[dict[str, object]]:
    return [
        _render_variant(variant)
        for variant in random_variants(seed, variants_per_family)
    ]


def main() -> None:
    rows = records()
    TRAIN_PATH.write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )
    print(f"wrote {len(rows)} records to {TRAIN_PATH}")


if __name__ == "__main__":
    main()
