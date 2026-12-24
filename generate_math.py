#!/usr/bin/env python3
"""Render basic math examples with fresh values and variable names each epoch."""

from __future__ import annotations

import random
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

ROOT = Path(__file__).resolve().parent
ENV = Environment(
    loader=FileSystemLoader(ROOT / "templates" / "math"),
    undefined=StrictUndefined,
    autoescape=False,
    trim_blocks=True,
    lstrip_blocks=True,
)

VARIABLE_NAMES = ("x", "y", "z", "w", "u", "v")
SHAPES = (
    ("triangle", 3),
    ("square", 4),
    ("rectangle", 4),
    ("pentagon", 5),
    ("hexagon", 6),
    ("octagon", 8),
)
ANGLE_SHAPES = (
    ("triangle", 3),
    ("quadrilateral", 4),
    ("pentagon", 5),
    ("hexagon", 6),
    ("octagon", 8),
)
FRACTIONS = (
    (1, 2, "half"),
    (1, 3, "a third"),
    (2, 3, "two thirds"),
    (1, 4, "a quarter"),
    (3, 4, "three quarters"),
    (1, 5, "a fifth"),
    (2, 5, "two fifths"),
    (3, 5, "three fifths"),
    (4, 5, "four fifths"),
)
QUOTIENT_DENOMINATORS = (2, 4, 5, 8, 10)
DISTRACTOR_EXCHANGES = (
    ("git branch", "* main\n  release"),
    ("git diff --stat", "src/main.cpp | 4 +++-\n1 file changed, 3 insertions, 1 deletion"),
    ("Show notes.txt.", "The meeting starts at noon."),
    ("Does the project contain Rust code?", "src/main.rs\nsrc/lib.rs"),
    ("git status --short", "README.md has unstaged changes and notes.txt is untracked."),
    ("Which unit measures mass?", "kilogram"),
)


def _number_text(value: int | float) -> str:
    """Format a numeric result the way the calculate tool reports it."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _record(
    question: str, answer: str, output_type: str,
    context: list[dict[str, str]] | None = None,
) -> dict[str, object]:
    return {
        "context": context or [],
        "question": question,
        "answer": answer,
        "epoch": -1,
        "output_type": output_type,
    }


def _tool_pair(
    question: str, expression: str, result: str,
    context: list[dict[str, str]] | None = None,
) -> list[dict[str, object]]:
    """Emit a calculate tool call plus the reply record carrying its result."""
    return [
        _record(
            question,
            f'<tool>{{"name":"calculate","arguments":{{"expression":"{expression}"}}}}</tool>',
            "code", context=context,
        ),
        _record(
            question, result, "prose",
            context=[
                *(context or []),
                {
                    "type": "tool_reply",
                    "text": f"<reply><stdout>{result}</stdout><stderr></stderr><code>0</code></reply>",
                },
            ],
        ),
    ]


def _apply(operator: str, left: int, right: int) -> int:
    if operator == "+":
        return left + right
    if operator == "-":
        return left - right
    return left * right


def _chain_result(a: int, op1: str, b: int, op2: str, c: int) -> int:
    if op2 == "*":
        return _apply(op1, a, b * c)
    if op1 == "*":
        return _apply(op2, a * b, c)
    return _apply(op2, _apply(op1, a, b), c)


def random_records(seed: int, variants_per_family: int = 3) -> list[dict[str, object]]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)

    def render(template: str, **parameters: object) -> str:
        return ENV.get_template(template).render(**parameters)

    def chain() -> list[dict[str, object]]:
        a, b, c = (rng.randint(2, 9) for _ in range(3))
        op1, op2 = rng.choice((("+", "*"), ("*", "+"), ("-", "*"), ("*", "-")))
        question = render("chain.question.j2", a=a, op1=op1, b=b, op2=op2, c=c)
        expression = f"{a} {op1} {b} {op2} {c}"
        return _tool_pair(question, expression, str(_chain_result(a, op1, b, op2, c)))

    def operation() -> list[dict[str, object]]:
        operator = rng.choice(("+", "-", "*"))
        a = rng.randint(2, 20)
        b = rng.randint(2, a if operator == "-" else 20)
        question = render("operation.question.j2", a=a, op=operator, b=b)
        return _tool_pair(question, f"{a} {operator} {b}", str(_apply(operator, a, b)))

    def division() -> list[dict[str, object]]:
        b = rng.randint(2, 12)
        result = rng.randint(2, 20)
        a = b * result
        question = render("operation.question.j2", a=a, op="/", b=b)
        return _tool_pair(question, f"{a} // {b}", str(result))

    def quotient() -> list[dict[str, object]]:
        a = rng.randint(2, 99)
        b = rng.choice(QUOTIENT_DENOMINATORS)
        question = render("quotient.question.j2", a=a, b=b)
        return _tool_pair(question, f"{a} / {b}", _number_text(a / b))

    def fraction_of() -> list[dict[str, object]]:
        numerator, denominator, word = rng.choice(FRACTIONS)
        whole = rng.randint(4, 40)
        value = denominator * whole
        question = render("fraction_of.question.j2", fraction=word, value=value)
        expression = f"{numerator} * {value} // {denominator}"
        return _tool_pair(question, expression, str(numerator * whole))

    def remainder() -> list[dict[str, object]]:
        b = rng.randint(2, 12)
        a = rng.randint(b + 1, 99)
        question = render("remainder.question.j2", a=a, b=b)
        return _tool_pair(question, f"{a} % {b}", str(a % b))

    def difference() -> list[dict[str, object]]:
        a = rng.randint(5, 99)
        b = rng.randint(2, a - 1)
        question = render("difference.question.j2", a=a, b=b)
        return _tool_pair(question, f"{a} - {b}", str(a - b))

    def product() -> list[dict[str, object]]:
        a = rng.randint(2, 12)
        b = rng.randint(2, 12)
        question = render("product.question.j2", wording=rng.randrange(2), a=a, b=b)
        return _tool_pair(question, f"{a} * {b}", str(a * b))

    def equation() -> list[dict[str, object]]:
        var = rng.choice(VARIABLE_NAMES)
        form = rng.randrange(7)
        if form == 0:
            k = rng.randint(2, 5)
            solution = rng.randint(2, 12)
            c = rng.randint(1, 10)
            rhs = k * solution + c
            parameters = {"form": form, "var": var, "k": k, "c": c, "rhs": rhs}
            expression, result = f"({rhs} - {c}) // {k}", str(solution)
        elif form == 1:
            d = rng.randint(2, 5)
            rhs = rng.randint(2, 9)
            c = rng.randint(1, 10)
            parameters = {"form": form, "var": var, "c": c, "d": d, "rhs": rhs}
            expression, result = f"{rhs} * {d} + {c}", str(rhs * d + c)
        elif form == 2:
            k = rng.choice((2, 3, 5))
            c = rng.randint(1, 10)
            rhs = rng.randint(c + 1, 30)
            parameters = {"form": form, "var": var, "k": k, "c": c, "rhs": rhs}
            difference = rhs - c
            if k == 2:
                expression, result = f"{rhs} - {c}", str(difference)
            elif difference % (k - 1) == 0:
                expression = f"({rhs} - {c}) // {k - 1}"
                result = str(difference // (k - 1))
            else:
                expression = f"({rhs} - {c}) / {k - 1}"
                result = _number_text(difference / (k - 1))
        elif form == 3:
            solution = rng.randint(2, 15)
            c = rng.randint(1, 10)
            rhs = solution + c
            parameters = {"form": form, "var": var, "c": c, "rhs": rhs}
            expression, result = f"{rhs} - {c}", str(solution)
        elif form == 4:
            solution = rng.randint(3, 15)
            c = rng.randint(1, solution - 1)
            rhs = solution - c
            parameters = {"form": form, "var": var, "c": c, "rhs": rhs}
            expression, result = f"{rhs} + {c}", str(solution)
        elif form == 5:
            k = rng.randint(2, 9)
            solution = rng.randint(2, 12)
            rhs = k * solution
            parameters = {"form": form, "var": var, "k": k, "rhs": rhs}
            expression, result = f"{rhs} // {k}", str(solution)
        else:
            d = rng.randint(2, 9)
            rhs = rng.randint(2, 12)
            parameters = {"form": form, "var": var, "d": d, "rhs": rhs}
            expression, result = f"{rhs} * {d}", str(rhs * d)
        question = render("equation.question.j2", **parameters)
        return _tool_pair(question, expression, result)

    def geometry() -> list[dict[str, object]]:
        kind = rng.choice((
            "triangle_area", "triangle_area_cm", "rectangle_area_cm",
            "square_perimeter", "circle_circumference", "shape_angles",
            "interior_angles", "shape_sides",
        ))
        if kind in {"triangle_area", "triangle_area_cm"}:
            b = rng.randint(2, 20)
            h = rng.randint(2, 20)
            if (b * h) % 2:
                h += 1
            question = render("geometry.question.j2", kind=kind, b=b, h=h)
            return _tool_pair(question, f"{b} * {h} // 2", str(b * h // 2))
        if kind == "rectangle_area_cm":
            l, w = rng.randint(2, 20), rng.randint(2, 20)
            question = render("geometry.question.j2", kind=kind, l=l, w=w)
            return _tool_pair(question, f"{l} * {w}", str(l * w))
        if kind == "square_perimeter":
            s = rng.randint(2, 20)
            question = render("geometry.question.j2", kind=kind, s=s)
            return _tool_pair(question, f"4 * {s}", str(4 * s))
        if kind == "circle_circumference":
            r = rng.randint(2, 12)
            question = render("geometry.question.j2", kind=kind, r=r)
            return _tool_pair(question, f"2 * {r} * pi", f"{2 * r} * pi")
        if kind == "interior_angles":
            shape, sides = rng.choice(ANGLE_SHAPES)
            question = render("geometry.question.j2", kind=kind, shape=shape)
            expression = f"({sides} - 2) * 180"
            return _tool_pair(question, expression, str((sides - 2) * 180))
        shape, sides = rng.choice(SHAPES)
        if kind == "shape_angles":
            question = render("geometry.question.j2", kind=kind, shape=shape)
        else:
            question = render(
                "geometry.question.j2", kind=kind, shape=shape, wording=rng.randrange(2),
            )
        answer = render("number.answer.j2", result=sides)
        return [_record(question, answer, "prose")]

    def power() -> list[dict[str, object]]:
        kind = rng.choice(("square", "square_negative", "cube", "cube_negative"))
        n = rng.randint(2, 12)
        question = render("power.question.j2", kind=kind, wording=rng.randrange(2), n=n)
        if kind == "square":
            expression, result = f"{n} ** 2", str(n * n)
        elif kind == "square_negative":
            expression, result = f"(-{n}) ** 2", str(n * n)
        elif kind == "cube":
            expression, result = f"{n} ** 3", str(n ** 3)
        else:
            expression, result = f"(-{n}) ** 3", str(-(n ** 3))
        return _tool_pair(question, expression, result)

    def cube_tool() -> list[dict[str, object]]:
        n = rng.randint(2, 20)
        question = render("cube.question.j2", n=n)
        pool = list(DISTRACTOR_EXCHANGES)
        m = rng.randint(2, 9)
        pool.append((f"What is {m} squared?", str(m * m)))
        pool.append((f"What is {m} cubed?", str(m ** 3)))
        shape, sides = rng.choice(SHAPES)
        pool.append((f"How many sides does a {shape} have?", str(sides)))
        context = [
            {"type": "exchange", "question": prompt, "answer": reply}
            for prompt, reply in rng.sample(pool, rng.randrange(3))
        ]
        return _tool_pair(question, f"{n} ** 3", str(n ** 3), context=context)

    builders = (
        chain, operation, division, quotient, fraction_of, remainder,
        difference, product, equation, geometry, power, cube_tool,
    )
    rows = []
    seen = set()
    for _ in range(variants_per_family):
        for builder in builders:
            for _ in range(100):
                records = builder()
                if records[0]["question"] not in seen:
                    break
            else:
                continue
            seen.add(records[0]["question"])
            rows.extend(records)
    return rows
