"""Generate multi-step refactoring composition training examples.

Each episode asks the model to apply between two and six ordered refactorings
to a Python file, starting with a file rename and continuing with class,
method, parameter, and local-variable renames. Records show one tool round per
refactoring step, with prior ``tool_reply`` results accumulating in the
context, followed by the final prose summary. Templates under
``templates/code_composition/`` render fresh names every epoch.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from generator_names import random_identifier

ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / "curriculum_qa" / "coding_composition.jsonl"
_ENV = Environment(
    loader=FileSystemLoader(ROOT / "templates" / "code_composition"),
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
_LENGTHS = (2, 3, 4, 5, 6)
_OPERATION_SPECS = (
    ("file", "old_file", "new_file", "Rename {old_file} to {new_file}",
     "Renamed {old_file} to {new_file}"),
    ("token", "old_class", "new_class",
     "rename its class {old_class} to {new_class}",
     "renamed class {old_class} to {new_class}"),
    ("token", "old_method", "new_method",
     "rename method {old_method} to {new_method}",
     "renamed method {old_method} to {new_method}"),
    ("token", "old_param", "new_param",
     "rename parameter {old_param} to {new_param}",
     "renamed parameter {old_param} to {new_param}"),
    ("token", "old_local", "new_local",
     "rename local variable {old_local} to {new_local}",
     "renamed local variable {old_local} to {new_local}"),
    ("token", "other_method", "other_method_new",
     "rename method {other_method} to {other_method_new}",
     "renamed method {other_method} to {other_method_new}"),
)
_STATIC_VARIANTS = (
    {
        "count": 2,
        "old_file": "foo.py",
        "new_file": "bar.py",
        "old_class": "OldClass",
        "new_class": "NewClass",
        "old_method": "old_method",
        "new_method": "new_method",
        "old_param": "old_param",
        "new_param": "new_param",
        "old_local": "old_local",
        "new_local": "new_local",
        "other_method": "other_method",
        "other_method_new": "other_new_method",
        "value": 1,
        "other_value": 2,
    },
    {
        "count": 3,
        "old_file": "models.py",
        "new_file": "entities.py",
        "old_class": "Widget",
        "new_class": "Card",
        "old_method": "score",
        "new_method": "rank",
        "old_param": "value",
        "new_param": "item",
        "old_local": "total",
        "new_local": "sum",
        "other_method": "validate",
        "other_method_new": "verify",
        "value": 2,
        "other_value": 3,
    },
    {
        "count": 4,
        "old_file": "parser.py",
        "new_file": "reader.py",
        "old_class": "Parser",
        "new_class": "Reader",
        "old_method": "parse_next",
        "new_method": "next_token",
        "old_param": "raw_text",
        "new_param": "text_data",
        "old_local": "current",
        "new_local": "latest",
        "other_method": "reset",
        "other_method_new": "clear",
        "value": 3,
        "other_value": 4,
    },
    {
        "count": 5,
        "old_file": "worker.py",
        "new_file": "runner.py",
        "old_class": "Worker",
        "new_class": "Runner",
        "old_method": "process",
        "new_method": "handle",
        "old_param": "job",
        "new_param": "task",
        "old_local": "status",
        "new_local": "state",
        "other_method": "start",
        "other_method_new": "begin",
        "value": 4,
        "other_value": 5,
    },
    {
        "count": 6,
        "old_file": "service.py",
        "new_file": "handler.py",
        "old_class": "Service",
        "new_class": "Handler",
        "old_method": "prepare",
        "new_method": "setup",
        "old_param": "payload",
        "new_param": "data",
        "old_local": "ready",
        "new_local": "done",
        "other_method": "finish",
        "other_method_new": "complete",
        "value": 5,
        "other_value": 6,
    },
)


def _name(rng: random.Random, used: set[str], *, pascal: bool = False) -> str:
    return random_identifier(
        rng, used, pascal=pascal, reserved=_RESERVED,
    )


def _distinct_name(
    rng: random.Random, used: set[str], existing: list[str], *, pascal: bool = False,
) -> str:
    while True:
        name = _name(rng, used, pascal=pascal)
        if not any(name in other or other in name for other in existing):
            return name


def _reply(stdout: str) -> dict[str, str]:
    return {
        "type": "tool_reply",
        "text": (
            f"<reply><stdout>{stdout}</stdout>"
            "<stderr></stderr><code>0</code></reply>"
        ),
    }


def _build_steps(variant: dict[str, object]) -> list[dict[str, object]]:
    count = int(variant["count"])
    if count not in _LENGTHS:
        raise ValueError(f"composition length must be one of {_LENGTHS}")
    current_file = str(variant["old_file"])
    steps: list[dict[str, object]] = []
    for index, (kind, old_key, new_key, question_text, done_text) in enumerate(
        _OPERATION_SPECS[:count],
    ):
        old_value = str(variant[old_key])
        new_value = str(variant[new_key])
        if kind == "file":
            stdout = f"renamed {old_value} to {new_value}"
            step = {
                "kind": kind,
                "old_file": current_file,
                "new_file": new_value,
                "old_file_json": json.dumps(current_file),
                "new_file_json": json.dumps(new_value),
                "stdout_json": json.dumps(stdout),
            }
            current_file = new_value
        else:
            stdout = f"renamed {old_value} to {new_value} in {current_file}"
            step = {
                "kind": kind,
                "current_file": current_file,
                "current_file_json": json.dumps(current_file),
                "old_token_json": json.dumps(old_value),
                "new_token_json": json.dumps(new_value),
                "stdout_json": json.dumps(stdout),
            }
        step["question"] = question_text.format(**variant)
        step["done"] = done_text.format(**variant)
        step["stdout"] = stdout
        if index == 0:
            step["question"] = str(step["question"])
            step["done"] = str(step["done"])
        steps.append(step)
    return steps


def _render_episode(variant: dict[str, object]) -> list[dict[str, object]]:
    steps = _build_steps(variant)
    source = _ENV.get_template("source.py.j2").render(**variant)
    source = source.strip() + "\n"
    question = _ENV.get_template("sequence.question.j2").render(
        steps=steps,
    ).strip()
    final_answer = _ENV.get_template("sequence.answer.j2").render(
        completed=[step["done"] for step in steps],
    ).strip()
    base_context = [{"type": "code", "text": source}]
    replies: list[dict[str, str]] = []
    records: list[dict[str, object]] = []
    for step in steps:
        template = (
            "step_file.py.j2" if step["kind"] == "file" else "step_replace.py.j2"
        )
        code = _ENV.get_template(template).render(**step).strip() + "\n"
        answer = _ENV.get_template("run_request.json.j2").render(
            code_json=json.dumps(code),
        ).strip()
        records.append({
            "context": [*base_context, *replies],
            "question": question,
            "answer": answer,
            "epoch": -1,
            "output_type": "code",
        })
        replies.append(_reply(str(step["stdout"])))
    records.append({
        "context": [*base_context, *replies],
        "question": question,
        "answer": final_answer,
        "epoch": -1,
        "output_type": "prose",
    })
    return records


def records() -> list[dict[str, object]]:
    return [
        record
        for variant in _STATIC_VARIANTS
        for record in _render_episode(variant)
    ]


def random_variants(
    seed: int, variants_per_family: int = 3,
) -> list[dict[str, object]]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set(_RESERVED)
    identifier_fields = (
        ("old_class", True), ("new_class", True),
        ("old_method", False), ("new_method", False),
        ("old_param", False), ("new_param", False),
        ("old_local", False), ("new_local", False),
        ("other_method", False), ("other_method_new", False),
    )
    variants: list[dict[str, object]] = []
    for index in range(variants_per_family):
        existing: list[str] = []
        variant: dict[str, object] = {
            "count": _LENGTHS[index % len(_LENGTHS)],
        }
        for field, pascal in identifier_fields:
            name = _distinct_name(rng, used, existing, pascal=pascal)
            existing.append(name)
            variant[field] = name
        variant["old_file"] = f"{_name(rng, used).lower()}.py"
        variant["new_file"] = f"{_name(rng, used).lower()}.py"
        variant["value"] = rng.randint(1, 9)
        variant["other_value"] = rng.randint(1, 9)
        variants.append(variant)
    return variants


def random_records(
    seed: int, variants_per_family: int = 3,
) -> list[dict[str, object]]:
    return [
        record
        for variant in random_variants(seed, variants_per_family)
        for record in _render_episode(variant)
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
