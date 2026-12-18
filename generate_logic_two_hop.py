"""Expand the fixed one-hop splits into order-balanced two-hop chains."""

import json
import re
import string
from pathlib import Path

ROOT = Path(__file__).resolve().parent
QUESTION = re.compile(r"Which follows from ([A-Z]), ([A-Z]) or ([A-Z])\?")
RULE = re.compile(r"If ([A-Z]) holds then ([A-Z]) holds\.")

NATURAL_CHAINS = {
    "train": (
        ("Mira", "striped", "ready for launch", "cleared"),
        ("the lantern", "warm", "safe to handle", "available"),
        ("unit seven", "calibrated", "within tolerance", "approved"),
        ("the cedar", "well watered", "in good health", "growing"),
    ),
    "validation": (
        ("Oren", "silver", "easy to identify", "selected"),
        ("the turbine", "spinning", "under load", "active"),
    ),
}

BOOLEAN_CHAINS = {
    "train": (
        (
            ("If Lio is polished and Lio is dry, then Lio is ready to pack. "
            "If Lio is ready to pack, then Lio is shippable."),
            "Given Lio is polished and Lio is dry, is Lio shippable?",
            "Yes. Lio is shippable.",
        ),
        (
            ("If Nia is copper or Nia is bronze, then Nia is conductive. "
            "If Nia is conductive, then Nia is usable."),
            "Given Nia is bronze, is Nia usable?",
            "Yes. Nia is usable.",
        ),
        (
            ("If Taro is not sealed, then Taro is accessible. "
            "If Taro is accessible, then Taro is inspectable."),
            "Given Taro is not sealed, is Taro inspectable?",
            "Yes. Taro is inspectable.",
        ),
    ),
    "validation": (
        (
            ("If Vela is stable and Vela is aligned, then Vela is safe to start. "
            "If Vela is safe to start, then Vela is enabled."),
            "Given Vela is stable and Vela is aligned, is Vela enabled?",
            "Yes. Vela is enabled.",
        ),
        (
            ("If Yori is not dormant or Yori is warm, then Yori is responsive. "
            "If Yori is responsive, then Yori is monitored."),
            "Given Yori is warm, is Yori monitored?",
            "Yes. Yori is monitored.",
        ),
    ),
}


def expand(source: Path, destination: Path) -> None:
    rows = list(map(json.loads, (ROOT / source).read_text(encoding="utf-8").splitlines()))
    with (ROOT / destination).open("w", encoding="utf-8") as output:
        for index, pair in enumerate(zip(rows[::2], rows[1::2], strict=True)):
            left, right = pair
            query = QUESTION.match(left["question"])
            if query is None or left["question"] != right["question"]:
                raise ValueError(f"{source}: invalid question pair {index + 1}")
            assumption, first, second = query.groups()
            if {row["answer"] for row in pair} != {first, second}:
                raise ValueError(f"{source}: pair {index + 1} must flip the answer")
            options = [letter for letter in string.ascii_uppercase if letter not in query.groups()]
            middle = options[index % len(options)]
            for row in pair:
                context = row["context"][0]["text"]
                rule = RULE.fullmatch(context)
                if rule is None or rule.groups() != (assumption, row["answer"]):
                    raise ValueError(f"{source}: inconsistent implication in pair {index + 1}")
                rules = (
                    f"If {assumption} holds then {middle} holds.",
                    f"If {middle} holds then {row['answer']} holds.",
                )
                for order in (rules, rules[::-1]):
                    premise = " ".join(order)
                    typed_context = [{"type": "text", "text": premise}]
                    record = {**row, "context": typed_context}
                    print(json.dumps(record, separators=(",", ":")), file=output)


def append_natural_chains(destination: Path, split: str) -> None:
    with (ROOT / destination).open("a", encoding="utf-8") as output:
        for subject, first, middle, conclusion in NATURAL_CHAINS[split]:
            context = (
                f"If {subject} is {first}, then {subject} is {middle}. "
                f"If {subject} is {middle}, then {subject} is {conclusion}."
            )
            question = f"Given {subject} is {first}, is {subject} {conclusion}?"
            answer = f"Yes. {subject.capitalize()} is {conclusion}."
            print(json.dumps({
                "context": [{"type": "text", "text": context}],
                "question": question,
                "answer": answer,
                "output_type": "logic",
                "epoch": -1,
            }, separators=(",", ":")), file=output)


def append_boolean_chains(destination: Path, split: str) -> None:
    with (ROOT / destination).open("a", encoding="utf-8") as output:
        for context, question, answer in BOOLEAN_CHAINS[split]:
            print(json.dumps({
                "context": [{"type": "text", "text": context}],
                "question": question,
                "answer": answer,
                "output_type": "logic",
                "epoch": -1,
            }, separators=(",", ":")), file=output)


if __name__ == "__main__":
    for split in ("train", "validation"):
        destination = Path(f"curriculum_qa/logic_two_hop_{split}.jsonl")
        expand(
            Path(f"curriculum_qa/logic_one_hop_{split}.jsonl"),
            destination,
        )
        append_natural_chains(destination, split)
        append_boolean_chains(destination, split)
    expand(Path("tests/score_logic_one_hop.jsonl"), Path("tests/score_logic_two_hop.jsonl"))
