"""Generate logic chain-of-thought arithmetic word-problem episodes from Jinja templates.

Each episode asks the model to reason through a concrete word problem. The
subtraction and addition are delegated to the ``calculate`` tool, with prior
tool replies accumulating in context, and the final record is a chain-of-thought
prose answer. Templates under ``templates/logic_chain_of_thought/`` render fresh
places, purposes, items, containers, prices, percentages, and numbers every epoch.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from gllm.tool_call import ToolReply

ROOT = Path(__file__).resolve().parent
_ENV = Environment(
    loader=FileSystemLoader(ROOT / "templates" / "logic_chain_of_thought"),
    undefined=StrictUndefined,
    keep_trailing_newline=True,
    autoescape=False,
)
PLACES = ("cafeteria", "kitchen", "bakery", "pantry", "store")
PURPOSES = ("lunch", "breakfast", "dinner", "snack")
ITEMS = ("apples", "oranges", "pears", "muffins", "cookies", "sandwiches")
FAMILIES = ("cafeteria", "tennis", "percentage")
PEOPLE = (
    ("roger", "he"),
    ("maria", "she"),
    ("peter", "he"),
    ("anna", "she"),
    ("alex", "he"),
    ("lily", "she"),
)
TENNIS_ITEMS = ("tennis balls", "golf balls", "marbles", "stickers", "pencils", "buttons")
CONTAINERS = (
    ("can", "cans"),
    ("bag", "bags"),
    ("bucket", "buckets"),
    ("sack", "sacks"),
    ("tote", "totes"),
    ("barrel", "barrels"),
    ("box", "boxes"),
    ("pack", "packs"),
    ("jar", "jars"),
    ("tray", "trays"),
)
PRICE_ITEMS = ("jacket", "coat", "sweater", "backpack", "lamp", "watch")
CURRENCIES = ("euros", "dollars", "pounds")
PERCENTAGES = tuple(range(5, 51, 5))


def _render(template_name: str, **values: object) -> str:
    return _ENV.get_template(template_name).render(**values).strip()


def _variant(values: dict[str, object]) -> dict[str, object]:
    initial = int(values["initial"])
    used = int(values["used"])
    bought = int(values["bought"])
    if used < 0 or used > initial:
        raise ValueError("used must be between zero and initial")
    remaining = initial - used
    total = remaining + bought
    variant = {
        "family": "cafeteria",
        "place": str(values["place"]),
        "purpose": str(values["purpose"]),
        "item": str(values["item"]),
        "initial": initial,
        "used": used,
        "bought": bought,
        "remaining": remaining,
        "total": total,
        "expressions": (f"{initial} - {used}", f"{remaining} + {bought}"),
        "results": (remaining, total),
    }
    variant["question"] = _render("question.j2", **variant)
    variant["answer"] = _render("answer.j2", **variant)
    return _finalize_variant(variant)


def _finalize_variant(variant: dict[str, object]) -> dict[str, object]:
    variant["tool_calls"] = tuple(
        _render(
            "tool_call.j2",
            expression_json=json.dumps(expression, ensure_ascii=False),
        )
        for expression in variant["expressions"]
    )
    return variant


def _tennis_variant(values: dict[str, object]) -> dict[str, object]:
    person = str(values["person"])
    initial = int(values["initial"])
    containers = int(values["containers"])
    per_container = int(values["per_container"])
    if containers <= 0 or per_container <= 0:
        raise ValueError("containers and per_container must be positive")
    added = containers * per_container
    total = initial + added
    variant = {
        "family": "tennis",
        "person": person,
        "person_title": person.title(),
        "pronoun": str(values["pronoun"]),
        "item": str(values["item"]),
        "container_singular": str(values["container_singular"]),
        "container_plural": str(values["container_plural"]),
        "initial": initial,
        "containers": containers,
        "per_container": per_container,
        "added": added,
        "total": total,
        "expressions": (
            f"{containers} * {per_container}",
            f"{initial} + {added}",
        ),
        "results": (added, total),
    }
    variant["question"] = _render("tennis.question.j2", **variant)
    variant["answer"] = _render("tennis.answer.j2", **variant)
    return _finalize_variant(variant)


def _number_text(value: int | float) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return json.dumps(value)


def _percentage_variant(values: dict[str, object]) -> dict[str, object]:
    price = int(values["price"])
    raise_percent = int(values["raise_percent"])
    discount_percent = int(values["discount_percent"])
    if price <= 0 or not 0 < raise_percent < 100 or not 0 < discount_percent < 100:
        raise ValueError("price and percentages must be positive and below 100")
    increase_amount = price * raise_percent / 100
    increased_price = price * (100 + raise_percent) / 100
    discount_amount = price * (100 + raise_percent) * discount_percent / 10000
    final_price = price * (100 + raise_percent) * (100 - discount_percent) / 10000
    variant = {
        "family": "percentage",
        "item": str(values["item"]),
        "currency": str(values["currency"]),
        "price": price,
        "raise_percent": raise_percent,
        "discount_percent": discount_percent,
        "increase_amount": _number_text(increase_amount),
        "increased_price": _number_text(increased_price),
        "discount_amount": _number_text(discount_amount),
        "final_price": _number_text(final_price),
        "expressions": (
            f"{price} * {raise_percent} / 100",
            f"{price} * {100 + raise_percent} / 100",
            f"{price} * {100 + raise_percent} * {discount_percent} / 10000",
            f"{price} * {100 + raise_percent} * {100 - discount_percent} / 10000",
        ),
        "results": (increase_amount, increased_price, discount_amount, final_price),
    }
    variant["question"] = _render("percentage.question.j2", **variant)
    variant["answer"] = _render("percentage.answer.j2", **variant)
    return _finalize_variant(variant)


def _records_for_variant(variant: dict[str, object]) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    replies: list[dict[str, str]] = []
    for expression, result, tool_call in zip(
        variant["expressions"], variant["results"], variant["tool_calls"], strict=True,
    ):
        records.append({
            "context": list(replies),
            "question": variant["question"],
            "answer": tool_call,
            "epoch": -1,
            "output_type": "code",
        })
        reply = ToolReply(_number_text(result), "", 0).envelope()
        replies.append({"type": "tool_reply", "text": reply})
    records.append({
        "context": list(replies),
        "question": variant["question"],
        "answer": variant["answer"],
        "epoch": -1,
        "output_type": "prose",
    })
    return records


def random_variants(
    seed: int, variants_per_family: int = 3,
) -> list[dict[str, object]]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    places = list(PLACES)
    purposes = list(PURPOSES)
    items = list(ITEMS)
    rng.shuffle(places)
    rng.shuffle(purposes)
    rng.shuffle(items)
    variants: list[dict[str, object]] = []
    seen: set[tuple[str, str, str, int, int, int]] = set()
    while len(variants) < variants_per_family:
        index = len(variants)
        place = places[index % len(places)]
        purpose = purposes[index % len(purposes)]
        item = items[index % len(items)]
        initial = rng.randint(15, 99)
        used = rng.randint(2, initial - 1)
        bought = rng.randint(1, 40)
        key = (place, purpose, item, initial, used, bought)
        if key in seen:
            continue
        seen.add(key)
        variants.append(_variant({
            "place": place,
            "purpose": purpose,
            "item": item,
            "initial": initial,
            "used": used,
            "bought": bought,
        }))
    return variants


def tennis_variants(
    seed: int, variants_per_family: int = 3,
) -> list[dict[str, object]]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    people = list(PEOPLE)
    items = list(TENNIS_ITEMS)
    containers = list(CONTAINERS)
    rng.shuffle(people)
    rng.shuffle(items)
    rng.shuffle(containers)
    variants: list[dict[str, object]] = []
    seen: set[tuple[str, str, str, int, int, int]] = set()
    while len(variants) < variants_per_family:
        index = len(variants)
        person, pronoun = people[index % len(people)]
        item = items[index % len(items)]
        container_singular, container_plural = containers[index % len(containers)]
        initial = rng.randint(2, 25)
        containers_count = rng.randint(1, 9)
        per_container = rng.randint(2, 9)
        key = (person, item, container_singular, initial, containers_count, per_container)
        if key in seen:
            continue
        seen.add(key)
        variants.append(_tennis_variant({
            "person": person,
            "pronoun": pronoun,
            "item": item,
            "container_singular": container_singular,
            "container_plural": container_plural,
            "initial": initial,
            "containers": containers_count,
            "per_container": per_container,
        }))
    return variants


def percentage_variants(
    seed: int, variants_per_family: int = 3,
) -> list[dict[str, object]]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    items = list(PRICE_ITEMS)
    currencies = list(CURRENCIES)
    percentages = list(PERCENTAGES)
    rng.shuffle(items)
    rng.shuffle(currencies)
    rng.shuffle(percentages)
    variants: list[dict[str, object]] = []
    seen: set[tuple[str, str, int, int, int]] = set()
    while len(variants) < variants_per_family:
        index = len(variants)
        item = items[index % len(items)]
        currency = currencies[index % len(currencies)]
        price = rng.randint(5, 100)
        raise_percent = percentages[index % len(percentages)]
        discount_percent = raise_percent
        key = (item, currency, price, raise_percent, discount_percent)
        if key in seen:
            continue
        seen.add(key)
        variants.append(_percentage_variant({
            "item": item,
            "currency": currency,
            "price": price,
            "raise_percent": raise_percent,
            "discount_percent": discount_percent,
        }))
    return variants


def random_family_variants(
    seed: int, variants_per_family: int = 3,
) -> dict[str, list[dict[str, object]]]:
    return {
        "cafeteria": random_variants(seed, variants_per_family),
        "tennis": tennis_variants(seed, variants_per_family),
        "percentage": percentage_variants(seed, variants_per_family),
    }


def random_records(
    seed: int, variants_per_family: int = 3,
) -> list[dict[str, object]]:
    return [
        record
        for variants in random_family_variants(seed, variants_per_family).values()
        for variant in variants
        for record in _records_for_variant(variant)
    ]
