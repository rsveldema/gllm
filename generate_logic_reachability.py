"""Generate paired chains whose reachable conclusion changes by one edge."""

import json
import random
import string
from pathlib import Path

from generate_logic_two_hop import QUESTION, ROOT


def expand(source: Path, destination: Path, seed: int) -> None:
    rng = random.Random(seed)
    rows = list(map(json.loads, (ROOT / source).read_text(encoding="utf-8").splitlines()))
    with (ROOT / destination).open("w", encoding="utf-8") as output:
        for left_row, right_row in zip(rows[::2], rows[1::2], strict=True):
            query = QUESTION.match(left_row["question"])
            if query is None or left_row["question"] != right_row["question"]:
                raise ValueError(f"{source}: invalid question pair")
            assumption, first, second = query.groups()
            if {left_row["answer"], right_row["answer"]} != {first, second}:
                raise ValueError(f"{source}: pair must cover both candidates")
            available = [letter for letter in string.ascii_uppercase if letter not in query.groups()]
            first_middle, second_middle = rng.sample(available, 2)
            middles = {first: first_middle, second: second_middle}
            branches = (
                f"If {first_middle} holds then {first} holds.",
                f"If {second_middle} holds then {second} holds.",
            )
            order = rng.sample(range(3), 3)
            for row in (left_row, right_row):
                entry = f"If {assumption} holds then {middles[row['answer']]} holds."
                rules = (*branches, entry)
                for indices in (order, order[::-1]):
                    text = " ".join(rules[index] for index in indices)
                    record = {**row, "context": [{"type": "text", "text": text}]}
                    print(json.dumps(record, separators=(",", ":")), file=output)


if __name__ == "__main__":
    for seed, split in enumerate(("train", "validation"), 20261215):
        expand(
            Path(f"curriculum_qa/logic_one_hop_{split}.jsonl"),
            Path(f"curriculum_qa/logic_reachability_{split}.jsonl"),
            seed,
        )
    expand(
        Path("tests/score_logic_one_hop.jsonl"),
        Path("tests/score_logic_reachability.jsonl"),
        20261217,
    )
