"""Generate deterministic, supervised logic episodes for the logic expert."""

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TRAIN_OUTPUT = ROOT / "curriculum_qa" / "logic_reasoning_train.jsonl"
VALIDATION_OUTPUT = ROOT / "curriculum_qa" / "logic_reasoning_validation.jsonl"


def record(context, question, answer):
    return {
        "context": context, "question": question, "answer": answer,
        "output_type": "logic", "epoch": -1,
    }


def exchange(question, answer):
    return {"type": "exchange", "question": question, "answer": answer}


def fork(question):
    return "<fork>" + json.dumps(record([], question, ""), separators=(",", ":")) + "</fork>"


def worked(steps, conclusion):
    return "\n".join([*(f"{i}. {step}" for i, step in enumerate(steps, 1)), f"Conclusion: {conclusion}"])


def logic_checks(index, names):
    a, b, c = names
    tag = ["amber", "green", "violet", "white"][index % 4]
    examples = [
        (
            f"If sensor {a} trips, relay {b} closes. If relay {b} closes, lamp {c} lights. Sensor {a} trips.",
            f"Does lamp {c} light?",
            [f"Sensor {a} trips, so relay {b} closes.", f"A closed relay {b} lights lamp {c}."],
            "Yes.",
        ),
        (
            f"If sensor {a} trips, relay {b} closes. If relay {b} closes, lamp {c} lights. Lamp {c} is dark.",
            f"Did sensor {a} trip?",
            [f"A closed relay {b} would light lamp {c}, so the relay is not closed.", f"A trip at sensor {a} would close relay {b}."],
            "No.",
        ),
        (
            f"If ticket {a} is valid, its mark is {tag}. Ticket {a} has a mark colored {tag}.",
            f"Must ticket {a} be valid?",
            ["Validity guarantees the mark.", "The rule allows an invalid ticket to carry the same mark."],
            "No, validity is undetermined.",
        ),
        (
            f"Every crate in depot {b} is sealed. No sealed crate can enter bay {c}. Crate {a} is in depot {b}.",
            f"Can crate {a} enter bay {c}?",
            [f"Crate {a} is sealed because it is in depot {b}.", f"Bay {c} excludes sealed crates."],
            "No.",
        ),
        (
            f"Some trays in lab {a} are {tag}. All {tag} trays are reusable.",
            f"Must lab {a} contain a reusable tray?",
            [f"At least one tray in the lab is {tag}.", f"That tray is reusable by the rule for {tag} trays."],
            "Yes.",
        ),
        (
            f"Exactly one of doors {a} and {b} is locked. Door {a} is unlocked. Every locked door has a tag.",
            f"Must door {b} have a tag?",
            [f"Exactly one door is locked and {a} is unlocked, so {b} is locked.", "A locked door has a tag."],
            "Yes.",
        ),
        (
            f"{a} arrived before {b}. {c} arrived after {b}.",
            f"Who arrived second among {a}, {b}, and {c}?",
            [f"{a} precedes {b}.", f"{b} precedes {c}, placing {b} between the other arrivals."],
            f"{b}.",
        ),
    ]
    for premise, question, steps, conclusion in examples:
        yield record(
            [{"type": "text", "text": premise}],
            f"{question} Explain step by step.",
            worked(steps, conclusion),
        )


def fork_episode(index, names):
    left, right, relay = names
    first, second = f"{relay}-input-A", f"{relay}-input-B"
    first_on, second_on, right_on = (bool(index & bit) for bit in (1, 2, 4))
    require_both = bool(index & 8)
    left_on = first_on and second_on
    status = lambda on: "active" if on else "inactive"
    context = [{"type": "text", "text": (
        f"Device {left} is active exactly when relay {relay} is active. "
        f"Relay {relay} is active exactly when both {first} and {second} are active. "
        f"{first} is {status(first_on)}. {second} is {status(second_on)}. "
        f"Device {right} is {status(right_on)}."
    )}]
    condition = "both devices are active" if require_both else "at least one device is active"
    question = f"Use fork and join to test whether {condition}. Check devices {left} and {right} separately."
    q_left = f"Is device {left} active? Fork separate checks of {first} and {second}."
    q_right = f"Is device {right} active?"
    q_first, q_second = f"Is {first} active?", f"Is {second} active?"
    a_first, a_second = f"{first} is {status(first_on)}.", f"{second} is {status(second_on)}."
    a_right = f"Device {right} is {status(right_on)}."
    a_left = worked([
        f"{first} is {status(first_on)} and {second} is {status(second_on)}.",
        f"The relay requires both inputs, so relay {relay} is {status(left_on)}.",
    ], f"Device {left} is {status(left_on)}.")
    verdict = (left_on and right_on) if require_both else (left_on or right_on)
    return [
        record(context, question, fork(q_left) + fork(q_right) + "<join>"),
        record(context, q_left, fork(q_first) + fork(q_second) + "<join>"),
        record(context, q_right, a_right),
        record(context, q_first, a_first),
        record(context, q_second, a_second),
        record([*context, exchange(q_first, a_first), exchange(q_second, a_second)], q_left, a_left),
        record([*context, exchange(q_left, a_left), exchange(q_right, a_right)], question, worked([
            f"Device {left} is {status(left_on)}.",
            a_right,
        ], "Yes." if verdict else "No.")),
    ]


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
    for output, rows in zip((TRAIN_OUTPUT, VALIDATION_OUTPUT), generate(), strict=True):
        with output.open("w", encoding="utf-8") as stream:
            for row in rows:
                print(json.dumps(row, separators=(",", ":")), file=stream)
