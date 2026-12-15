"""Expand the fixed one-hop splits into order-balanced two-hop chains."""

import json
import re
import string
from pathlib import Path


ROOT = Path(__file__).resolve().parent
QUESTION = re.compile(r"Which follows from ([A-Z]), ([A-Z]) or ([A-Z])\?")
RULE = re.compile(r"If ([A-Z]) holds then ([A-Z]) holds\.")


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


if __name__ == "__main__":
    for split in ("train", "validation"):
        expand(
            Path(f"expert_qa/logic_one_hop_{split}.jsonl"),
            Path(f"expert_qa/logic_two_hop_{split}.jsonl"),
        )
    expand(Path("tests/score_logic_one_hop.jsonl"), Path("tests/score_logic_two_hop.jsonl"))
