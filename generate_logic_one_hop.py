"""Generate paired one-hop implications for the isolated logic experiment."""

import json
import random
import string
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> None:
    rng = random.Random(20261215)
    triples = []
    for assumption in string.ascii_uppercase:
        candidates = [symbol for symbol in string.ascii_uppercase if symbol != assumption]
        rng.shuffle(candidates)
        # Use each directed implication at most once across all splits.
        triples.extend(
            (assumption, left, right)
            for left, right in zip(candidates[::2], candidates[1::2])
        )
    rng.shuffle(triples)
    splits = (
        ("curriculum_qa/logic_one_hop_train.jsonl", triples[:160], False),
        ("curriculum_qa/logic_one_hop_validation.jsonl", triples[160:184], False),
        ("tests/score_logic_one_hop.jsonl", triples[184:196], True),
    )
    for path, pairs, scoring in splits:
        rows = []
        for assumption, first, second in pairs:
            if rng.getrandbits(1):
                first, second = second, first
            question = f"Which follows from {assumption}, {first} or {second}? Reply with just the letter."
            answers = [first, second]
            rng.shuffle(answers)
            for answer in answers:
                context = f"If {assumption} holds then {answer} holds."
                row = {"context": [{"type": "text", "text": context}], "question": question, "answer": answer}
                if not scoring:
                    row["epoch"] = -1
                row["output_type"] = "logic"
                rows.append(row)
        with (ROOT / path).open("w", encoding="utf-8") as stream:
            for row in rows:
                print(json.dumps(row, separators=(",", ":")), file=stream)


if __name__ == "__main__":
    main()
