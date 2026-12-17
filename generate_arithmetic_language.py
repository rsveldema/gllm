#!/usr/bin/env python3
"""Generate natural-language number and arithmetic calculator training examples."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path


OUTPUT = Path(__file__).parent / "curriculum_qa" / "arithmetic_language.jsonl"
ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
)
TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


def number_word(value: int) -> str:
    if value < 20:
        return ONES[value]
    if value < 100:
        tens, ones = divmod(value, 10)
        return TENS[tens] if not ones else f"{TENS[tens]}-{ONES[ones]}"
    hundreds, rest = divmod(value, 100)
    prefix = f"{ONES[hundreds]} hundred"
    return prefix if not rest else f"{prefix} {number_word(rest)}"


def variants(value: int) -> tuple[str, ...]:
    canonical = number_word(value)
    forms = {canonical, canonical.replace("-", " ")}
    if value < 100:
        forms.add(canonical.replace("-", ""))
    forms.add(canonical.title())
    return tuple(sorted(forms))


def record(question: str, answer: str, context: list[dict[str, str]] | None = None) -> dict:
    return {
        "context": context or [], "question": question, "answer": answer,
        "output_type": "prose", "epoch": -1,
    }


def calculator_pair(question: str, expression: str, result: int) -> list[dict]:
    call = (
        '<tool>{"name":"calculate","arguments":'
        f'{{"expression":"{expression}"}}}}</tool>'
    )
    reply = f"<reply><stdout>{result}</stdout><stderr></stderr><code>0</code></reply>"
    return [
        record(question, call),
        record(question, str(result), [
            {"type": "tool_reply", "text": reply},
        ]),
    ]


def main() -> None:
    rng = random.Random(20261212)
    records: list[dict] = []

    # Teach canonicalization independently, including spaced, hyphenated,
    # joined, and capitalization variants.
    normalization_values = list(range(200)) + list(range(200, 1000, 7))
    prompts = (
        "What is {word} as a number?",
        "Write {word} using digits.",
        "Convert {word} to numerals.",
    )
    for index, value in enumerate(normalization_values):
        forms = variants(value) if value < 100 else (variants(value)[index % len(variants(value))],)
        for form_index, word in enumerate(forms):
            prompt = prompts[(index + form_index) % len(prompts)]
            records.append(record(prompt.format(word=word), str(value)))

    values = list(range(0, 100)) + list(range(100, 1000, 11))
    rng.shuffle(values)
    operator_templates = {
        "+": (
            "What is {a} plus {b}?",
            "What is the sum of {a} and {b}?",
            "Add {a} and {b}.",
            "What do you get when {b} is added to {a}?",
        ),
        "-": (
            "What is {a} minus {b}?",
            "What is the difference between {a} and {b}?",
            "Subtract {b} from {a}.",
            "What remains when {b} is taken away from {a}?",
        ),
        "*": (
            "What is {a} times {b}?",
            "What is the product of {a} and {b}?",
            "Multiply {a} by {b}.",
            "What do you get from {a} multiplied by {b}?",
        ),
        "//": (
            "What is {a} divided by {b}?",
            "What is the quotient of {a} and {b}?",
            "Divide {a} by {b}.",
            "How many times does {b} fit into {a}?",
        ),
    }
    for index in range(600):
        operator = tuple(operator_templates)[index % 4]
        left = values[index % len(values)]
        right = values[(index * 17 + 13) % len(values)] or 1
        if operator == "-" and left < right:
            left, right = right, left
        if operator == "//":
            right = right % 19 + 1
            left = (left % 50 + 1) * right
        result = {"+": left + right, "-": left - right, "*": left * right,
                  "//": left // right}[operator]
        left_form = str(left) if index % 3 == 0 else variants(left)[index % len(variants(left))]
        right_form = str(right) if index % 3 == 1 else variants(right)[(index + 1) % len(variants(right))]
        template = operator_templates[operator][(index // 4) % 4]
        question = template.format(a=left_form, b=right_form)
        records.extend(calculator_pair(question, f"{left} {operator} {right}", result))

    compound_templates = (
        ("What is {a} plus {b} times {c}?", "{a} + {b} * {c}", lambda a, b, c: a + b * c),
        ("What is {a} times {b} minus {c}?", "{a} * {b} - {c}", lambda a, b, c: a * b - c),
        ("Add {a} and {b}, then multiply the result by {c}.", "({a} + {b}) * {c}", lambda a, b, c: (a + b) * c),
        ("Subtract {b} from {a}, then add {c}.", "({a} - {b}) + {c}", lambda a, b, c: (a - b) + c),
        ("What is the product of the sum of {a} and {b} with {c}?", "({a} + {b}) * {c}", lambda a, b, c: (a + b) * c),
    )
    for index in range(250):
        template, expression, operation = compound_templates[index % len(compound_templates)]
        a = index % 47 + 3
        b = index * 7 % min(a, 31) + 1
        c = index * 11 % 19 + 1
        displayed = {
            "a": variants(a)[index % len(variants(a))],
            "b": str(b) if index % 2 else variants(b)[0],
            "c": variants(c)[-1] if index % 3 else str(c),
        }
        question = template.format(**displayed)
        numeric_expression = expression.format(a=a, b=b, c=c)
        records.extend(calculator_pair(question, numeric_expression, operation(a, b, c)))

    percentage_templates = (
        ("What is {p}% of {value}?", "({p} * {value}) // 100", lambda p, value: p * value // 100),
        ("What is {p} percent of {value}?", "({p} * {value}) // 100", lambda p, value: p * value // 100),
        ("Increase {value} by {p}%.", "{value} + ({p} * {value}) // 100",
         lambda p, value: value + p * value // 100),
        ("Increase {value} by {p} percent.", "{value} + ({p} * {value}) // 100",
         lambda p, value: value + p * value // 100),
        ("Decrease {value} by {p}%.", "{value} - ({p} * {value}) // 100",
         lambda p, value: value - p * value // 100),
        ("Decrease {value} by {p} percent.", "{value} - ({p} * {value}) // 100",
         lambda p, value: value - p * value // 100),
    )
    # Percentages and values form a grid instead of one index-derived curve: every
    # percentage is practiced against one-, two- and three-digit values, and one
    # value per shape is a round multiple of ten. Deriving the value from the
    # percentage index left most (percentage, value shape) pairs unseen, so a
    # fresh operand shape broke copying. Values stay multiples of
    # 100/gcd(percentage, 100) so calculator replies remain integers.
    value_shapes = ((1, 9), (10, 99), (100, 999))
    slot = 0
    for percentage in range(1, 100):
        denominator = 100 // math.gcd(percentage, 100)
        for shape_index, (low, high) in enumerate(value_shapes):
            candidates = [value for value in range(low, high + 1) if value % denominator == 0]
            if not candidates:
                continue
            round_candidates = [value for value in candidates if value % 10 == 0]
            for repeat in range(4):
                pool = round_candidates if repeat == 0 and round_candidates else candidates
                value = pool[(repeat * 37 + percentage * 7 + low) % len(pool)]
                template_index = slot % len(percentage_templates)
                template, expression, operation = percentage_templates[template_index]
                # Spell the two operands independently of the template.  Tying
                # the value's spelling to the template would leave
                # "Increase 240 by 25 percent." (digits value, word percentage)
                # unseen, and the model would have to transfer digit copying
                # across surface forms it never practiced.
                form = (shape_index + repeat) % 4
                value_as_word = bool(form & 1)
                percentage_as_word = bool(form & 2) and "%" not in template
                displayed_value = (
                    variants(value)[slot % len(variants(value))] if value_as_word else str(value)
                )
                displayed_percentage = (
                    variants(percentage)[slot % len(variants(percentage))]
                    if percentage_as_word else str(percentage)
                )
                question = template.format(p=displayed_percentage, value=displayed_value)
                numeric_expression = expression.format(p=percentage, value=value)
                records.extend(calculator_pair(
                    question, numeric_expression, operation(percentage, value),
                ))
                slot += 1

    OUTPUT.write_text(
        "".join(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n" for item in records),
        encoding="utf-8",
    )
    print(f"wrote {len(records)} examples to {OUTPUT}")


if __name__ == "__main__":
    main()
