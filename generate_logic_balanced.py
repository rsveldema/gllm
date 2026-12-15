"""Balance the reachability pairs so both candidates have two-hop chains."""

import json
import string
from pathlib import Path

from generate_logic_two_hop import QUESTION, ROOT, RULE


def expand(source: Path, destination: Path) -> None:
    rows = list(map(json.loads, (ROOT / source).read_text(encoding="utf-8").splitlines()))
    if len(rows) % 4:
        raise ValueError(f"{source}: expected groups of four")
    with (ROOT / destination).open("w", encoding="utf-8") as output:
        for start in range(0, len(rows), 4):
            group = rows[start:start + 4]
            query = QUESTION.match(group[0]["question"])
            if query is None or any(row["question"] != group[0]["question"] for row in group):
                raise ValueError(f"{source}: invalid group {start // 4 + 1}")
            assumption, first, second = query.groups()
            for index, row in enumerate(group):
                clauses = row["context"][0]["text"].removesuffix(".").split(". ")
                rules = []
                for clause in clauses:
                    match = RULE.fullmatch(clause + ".")
                    if match is None:
                        raise ValueError(f"{source}: invalid implication {clause!r}")
                    rules.append(match.groups())
                used = {symbol for rule in rules for symbol in rule}
                available = [letter for letter in string.ascii_uppercase if letter not in used]
                alternate_source = available[(start // 4) % len(available)]
                other = second if row["answer"] == first else first
                other_middle, = [antecedent for antecedent, consequent in rules if consequent == other]
                entry_index, = [i for i, (antecedent, _) in enumerate(rules) if antecedent == assumption]
                # Insert on opposite sides in opposite orders, so each four-row
                # group remains two exact reversals of the rule list.
                rules.insert(entry_index + index % 2, (alternate_source, other_middle))
                text = " ".join(f"If {antecedent} holds then {consequent} holds."
                                for antecedent, consequent in rules)
                record = {**row, "context": [{"type": "text", "text": text}]}
                print(json.dumps(record, separators=(",", ":")), file=output)


if __name__ == "__main__":
    for split in ("train", "validation"):
        expand(
            Path(f"curriculum_qa/logic_reachability_{split}.jsonl"),
            Path(f"curriculum_qa/logic_balanced_{split}.jsonl"),
        )
    expand(
        Path("tests/score_logic_reachability.jsonl"),
        Path("tests/score_logic_balanced.jsonl"),
    )
