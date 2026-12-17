"""Generate compositional grounded-prose QA with disjoint validation lexemes."""

from __future__ import annotations

import json
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parent
TRAIN_PASSAGES = 500
VALIDATION_PASSAGES = 75

COLORS = ("amber", "blue", "bronze", "coral", "green", "indigo", "silver", "violet")
MATERIALS = ("bamboo", "cedar", "copper", "granite", "linen", "marble", "oak", "steel")
PLACES = ("archive", "courtyard", "gallery", "garden", "harbor", "library", "market", "workshop")
OBJECTS = ("atlas", "bell", "compass", "journal", "lantern", "mosaic", "telescope", "vase")
ACTIONS = (
    ("catalog", "catalogs"), ("display", "displays"), ("inspect", "inspects"),
    ("protect", "protects"), ("repair", "repairs"), ("store", "stores"),
    ("study", "studies"), ("transport", "transports"),
)


def lexemes(prefix: str, count: int) -> list[str]:
    return [f"{prefix}{index:04d}" for index in range(count)]


def records(split: str, passages: int, offset: int) -> list[dict]:
    rng = random.Random(7301 + offset)
    entities = lexemes("Nara" if split == "train" else "Vela", passages)
    # Validation keeps whole identifiers disjoint while reusing the trained
    # lexical prefix. A completely new prefix can become one BPE token whose
    # output row never receives a training target, which tests an impossible
    # vocabulary condition instead of graph-based copying.
    values = lexemes("item", (offset + passages) * 2)[offset * 2:]
    rows = []
    for index, entity in enumerate(entities):
        color = COLORS[(index + offset) % len(COLORS)]
        material = MATERIALS[(index * 3 + offset) % len(MATERIALS)]
        place = PLACES[(index * 5 + offset) % len(PLACES)]
        obj = OBJECTS[(index * 7 + offset) % len(OBJECTS)]
        action, action_third_person = ACTIONS[(index * 11 + offset) % len(ACTIONS)]
        first_value, second_value = values[index * 2:index * 2 + 2]
        facts = [
            f"{entity} is a {color} machine made from {material}.",
            f"{entity} {action_third_person} the {obj} in the {place}.",
            f"The primary label of {entity} is {first_value}.",
            f"The backup label for {entity} is {second_value}.",
        ]
        rng.shuffle(facts)
        context = [{"type": "text", "text": " ".join(facts)}]
        qa = (
            (f"What color is {entity}?", f"{color.capitalize()}."),
            (f"What material is {entity} made from?", f"{material.capitalize()}."),
            (f"What does {entity} {action}?", f"The {obj}."),
            (f"Where does {entity} {action} the {obj}?", f"In the {place}."),
            (f"What is the primary label of {entity}?", f"{first_value}."),
            (f"What is the backup label for {entity}?", f"{second_value}."),
        )
        rows.extend({
            "context": context,
            "question": question,
            "answer": answer,
            "output_type": "prose",
            "epoch": -1,
        } for question, answer in qa)
    return rows


def write(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )


if __name__ == "__main__":
    write(
        ROOT / "curriculum_qa" / "prose_grounding_train.jsonl",
        records("train", TRAIN_PASSAGES, 0),
    )
    write(
        ROOT / "curriculum_qa" / "prose_grounding_validation.jsonl",
        records("validation", VALIDATION_PASSAGES, TRAIN_PASSAGES),
    )
