"""Generate diverse Boolean multi-hop QA with structural validation holdouts."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
TRAIN_COUNT = 500
VALIDATION_COUNT = 100
PREDICATES = (
    "amber", "stable", "ready for inspection", "within tolerance", "easy to identify",
    "clear of debris", "safe to approach", "under pressure", "warm", "aligned",
    "available for service", "visible from outside", "properly sealed", "responsive",
    "approved for use", "free of damage", "connected", "dry", "calibrated", "secure",
)
ENTITY_FORMS = (
    "parcel-{n}", "the loading bay {n}", "unit-{n}", "the field sensor {n}",
    "vehicle-{n}", "the storage tank {n}", "sample-{n}", "the warning panel {n}",
)

# Validation shapes are intentionally absent from training. Expressions rely on
# the grammar's not > and > or precedence and therefore need no parentheses.
TRAIN_SHAPES = (
    ("A and not B or C", ("A", "not B")),
    ("A or B and not C", ("B", "not C")),
    ("not A and B or not C", ("not A", "B")),
    ("A and B or not C", ("A", "B")),
    ("not A or B and C", ("not A",)),
    ("A or not B and C", ("not B", "C")),
    ("not A and not B or C", ("not A", "not B")),
    ("A and not B or not C", ("A", "not B")),
)
VALIDATION_SHAPES = (
    ("not A or B and not C", ("B", "not C")),
    ("A and B or C and not D", ("C", "not D")),
    ("not A and B or C and D", ("not A", "B")),
)


def atom(entity: str, predicate: str, negated: bool = False) -> str:
    return f"{entity} is {'not ' if negated else ''}{predicate}"


def instantiate(
    shape: str, facts: tuple[str, ...], entity: str, predicates: list[str],
) -> tuple[str, list[str]]:
    values = {letter: atom(entity, predicates[index]) for index, letter in enumerate("ABCD")}
    values.update({
        f"not {letter}": atom(entity, predicates[index], True)
        for index, letter in enumerate("ABCD")
    })
    expression = shape
    for key in sorted(values, key=len, reverse=True):
        expression = expression.replace(key, values[key])
    return expression, [values[fact] for fact in facts]


def rule(condition: str, consequence: str, surface: int) -> str:
    if surface == 0:
        return f"If {condition}, then {consequence}."
    if surface == 1:
        return f"When {condition}, {consequence}."
    return f"{consequence.capitalize()} whenever {condition}."


def record(index: int, *, validation: bool) -> dict:
    number = index + (20_000 if validation else 0)
    entity = ENTITY_FORMS[number % len(ENTITY_FORMS)].format(n=number)
    predicates = [
        f"{PREDICATES[(number * 7 + offset * 3) % len(PREDICATES)]}-{number}-{offset}"
        for offset in range(5)
    ]
    shapes = VALIDATION_SHAPES if validation else TRAIN_SHAPES
    shape, satisfying = shapes[number % len(shapes)]
    first_condition, facts = instantiate(shape, satisfying, entity, predicates[:4])
    depth = 2 + number % 3
    states = [f"checkpoint-{number}-{step}" for step in range(1, depth + 1)]
    statements = [rule(first_condition, atom(entity, states[0]), number % 3)]
    for step in range(1, depth):
        previous = atom(entity, states[step - 1])
        extra = atom(entity, predicates[4], negated=step % 2 == 1)
        connector = "and" if step % 2 else "or"
        condition = f"{previous} {connector} {extra}"
        if connector == "and":
            facts.append(extra)
        statements.append(rule(condition, atom(entity, states[step]), (number + step) % 3))
    rotation = number % len(statements)
    statements = statements[rotation:] + statements[:rotation]

    entailed = number % 4 != 0
    target = states[-1] if entailed else f"unreached-{number}"
    question = "Given {facts}, is {entity} {target}?".format(
        facts=" and ".join(dict.fromkeys(facts)), entity=entity, target=target,
    )
    if entailed:
        answers = (
            f"Yes. {entity.capitalize()} is {target}.",
            f"Yes; the rules establish that {entity} is {target}.",
            f"The conclusion follows: {entity} is {target}.",
        )
    else:
        answers = (
            f"No. The rules do not establish that {entity} is {target}.",
            f"No; {entity} being {target} does not follow.",
            f"The conclusion is not established: {entity} is {target}.",
        )
    return {
        "context": [{"type": "text", "text": " ".join(statements)}],
        "question": question,
        "answer": answers[number % len(answers)],
        "output_type": "logic",
        "epoch": -1,
    }


def write(path: Path, count: int, *, validation: bool) -> None:
    with path.open("w", encoding="utf-8") as output:
        for index in range(count):
            print(json.dumps(record(index, validation=validation), separators=(",", ":")), file=output)


if __name__ == "__main__":
    write(ROOT / "curriculum_qa/logic_boolean_multihop_train.jsonl", TRAIN_COUNT, validation=False)
    write(
        ROOT / "curriculum_qa/logic_boolean_multihop_validation.jsonl",
        VALIDATION_COUNT,
        validation=True,
    )
