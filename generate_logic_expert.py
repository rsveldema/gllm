"""Generate supervised logic reasoning episodes for the logic expert.

The fixed train/validation corpus and the per-epoch variants are rendered from
external Jinja2 templates under ``templates/logic_reasoning/``.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from generator_names import random_identifier

ROOT = Path(__file__).resolve().parent
VALIDATION_OUTPUT = ROOT / "curriculum_qa" / "logic_reasoning_validation.jsonl"
_ENV = Environment(
    loader=FileSystemLoader(ROOT / "templates" / "logic_reasoning"),
    undefined=StrictUndefined,
    keep_trailing_newline=True,
    autoescape=False,
)
CHECK_FAMILIES = (
    "sensor_chain",
    "contrapositive",
    "affirming_consequent",
    "quantified_exclusion",
    "existential_chain",
    "cardinality_chain",
    "ordering_chain",
)
FAMILIES = (*CHECK_FAMILIES, "fork_episode")
_TAG_COLORS = ("amber", "green", "violet", "white")
_RESERVED = frozenset({
    "active", "after", "all", "and", "arrived", "before", "both", "does",
    "either", "every", "exactly", "false", "first", "holds", "if", "inactive",
    "is", "locked", "must", "neither", "no", "not", "one", "or", "second",
    "some", "then", "third", "true", "who", "which", "yes",
})


def _render_json(template_name: str, **values: object) -> dict[str, object]:
    return json.loads(_ENV.get_template(template_name).render(**values))


def _name(rng: random.Random, used: set[str]) -> str:
    return random_identifier(rng, used, reserved=_RESERVED)


def record(context, question, answer):
    return {
        "context": context, "question": question, "answer": answer,
        "epoch": -1, "output_type": "logic",
    }


def exchange(question, answer):
    return {"type": "exchange", "question": question, "answer": answer}


def fork(question):
    request = {"context": [], "question": question, "output_type": "logic"}
    return "<fork>" + json.dumps(request, separators=(",", ":")) + "</fork>"


def worked(steps, conclusion):
    return "\n".join([*(f"{i}. {step}" for i, step in enumerate(steps, 1)), f"Conclusion: {conclusion}"])


def logic_checks(index, names):
    a, b, c = names
    tag = _TAG_COLORS[index % len(_TAG_COLORS)]
    for family in CHECK_FAMILIES:
        yield _render_json(
            f"{family}.json.j2", a=a, b=b, c=c, tag=tag,
        )


def _fork_values(
    index: int,
    left: str,
    right: str,
    relay: str,
    first: str,
    second: str,
) -> dict[str, object]:
    first_on, second_on, right_on = (bool(index & bit) for bit in (1, 2, 4))
    require_both = bool(index & 8)
    left_on = first_on and second_on
    status = lambda on: "active" if on else "inactive"
    verdict = (left_on and right_on) if require_both else (left_on or right_on)
    return {
        "left": left,
        "right": right,
        "relay": relay,
        "first": first,
        "second": second,
        "first_status": status(first_on),
        "second_status": status(second_on),
        "right_status": status(right_on),
        "left_status": status(left_on),
        "require_both": require_both,
        "verdict": "Yes." if verdict else "No.",
    }


def _fork_records(values: dict[str, object]) -> list[dict[str, object]]:
    data = _render_json("fork_episode.json.j2", **values)
    context = [{"type": "text", "text": data["context"]}]
    q_left, q_right = data["q_left"], data["q_right"]
    q_first, q_second = data["q_first"], data["q_second"]
    a_first, a_second = data["a_first"], data["a_second"]
    a_right, a_left = data["a_right"], data["a_left"]
    question = data["question"]
    return [
        record(context, question, fork(q_left) + fork(q_right) + "<join>"),
        record(context, q_left, fork(q_first) + fork(q_second) + "<join>"),
        record(context, q_right, a_right),
        record(context, q_first, a_first),
        record(context, q_second, a_second),
        record([*context, exchange(q_first, a_first), exchange(q_second, a_second)], q_left, a_left),
        record([*context, exchange(q_left, a_left), exchange(q_right, a_right)], question, data["a_parent"]),
    ]


def fork_episode(index, names):
    left, right, relay = names
    first, second = f"{relay}-input-A", f"{relay}-input-B"
    return _fork_records(_fork_values(index, left, right, relay, first, second))


def _check_variant(rng: random.Random, used: set[str]) -> dict[str, object]:
    return {
        "a": _name(rng, used),
        "b": _name(rng, used),
        "c": _name(rng, used),
        "tag": rng.choice(_TAG_COLORS),
    }


def random_variants(
    seed: int, variants_per_family: int = 3,
) -> dict[str, list[dict[str, object]]]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set(_RESERVED)
    variants = {
        family: [
            _check_variant(rng, used)
            for _ in range(variants_per_family)
        ]
        for family in CHECK_FAMILIES
    }
    variants["fork_episode"] = [
        {
            "left": _name(rng, used),
            "right": _name(rng, used),
            "relay": _name(rng, used),
            "first": _name(rng, used),
            "second": _name(rng, used),
            "index": rng.randrange(16),
        }
        for _ in range(variants_per_family)
    ]
    return variants


def random_records(
    seed: int, variants_per_family: int = 3,
) -> list[dict[str, object]]:
    variants = random_variants(seed, variants_per_family)
    output: list[dict[str, object]] = []
    for family in CHECK_FAMILIES:
        for variant in variants[family]:
            output.append(_render_json(f"{family}.json.j2", **variant))
    for variant in variants["fork_episode"]:
        values = _fork_values(
            variant["index"],
            variant["left"],
            variant["right"],
            variant["relay"],
            variant["first"],
            variant["second"],
        )
        output.extend(_fork_records(values))
    return output


def generate():
    rng = random.Random(20261214)
    subjects = ["Aster", "Birch", "Cedar", "Dahlia", "Elm", "Fern", "Hazel", "Iris", "Juniper", "Linden", "Maple", "Oak", "Pine", "Rowan", "Willow", "Yew"]
    check_groups = []
    for index in range(90):
        names = [f"{name}-{index + 1}" for name in rng.sample(subjects, 3)]
        check_groups.append(list(logic_checks(index, names)))
    fork_groups = []
    for index in range(140):
        names = [f"{name}-{index + 101}" for name in rng.sample(subjects, 3)]
        fork_groups.append(fork_episode(index, names))
    return (
        [row for group in [*check_groups[:72], *fork_groups[:112]] for row in group],
        [row for group in [*check_groups[72:], *fork_groups[112:]] for row in group],
    )


if __name__ == "__main__":
    _, rows = generate()
    with VALIDATION_OUTPUT.open("w", encoding="utf-8") as stream:
        for row in rows:
            print(json.dumps(row, separators=(",", ":")), file=stream)
