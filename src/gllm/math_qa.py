"""Exact arithmetic and elementary geometry over the annotated math grammar."""

from __future__ import annotations

from fractions import Fraction

from lark import Tree

from .parser import GrammarParser, ParseError, _node_text


_NUMBER_WORDS = {
    word: Fraction(index) for index, word in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve".split()
    )
}


def _linear(expression: Tree) -> tuple[Fraction, Fraction]:
    """Return the coefficient and constant of a single-variable expression."""
    children = expression.children
    name = expression.data
    if name == "algebra_variable":
        return Fraction(1), Fraction(0)
    if name in {"algebra_number", "algebra_number_word"}:
        text = _node_text(expression).lower()
        return Fraction(0), _NUMBER_WORDS[text] if text in _NUMBER_WORDS else Fraction(text)
    if len(children) == 1:
        return _linear(children[0])
    if name == "algebra_product" and len(children) == 2:
        return _linear(children[0])[1], Fraction(0)
    if name in {"algebra_factor", "algebra_coefficient"}:
        if len(children) == 3:
            return _linear(children[1])
        a, b = _linear(children[1])
        return (-a, -b) if _node_text(children[0]) in {"-", "minus"} else (a, b)

    left, operator, right = children
    a, b = _linear(left)
    c, d = _linear(right)
    op = _node_text(operator)
    if op in {"+", "plus"}:
        return a + c, b + d
    if op in {"-", "minus"}:
        return a - c, b - d
    if op in {"*", "times"}:
        if a and c:
            raise ValueError("only linear equations are supported")
        return a * d + b * c, b * d
    if c:
        raise ValueError("division by a variable is outside the supported linear equations")
    return a / d, b / d


def _number(expression: Tree) -> Fraction:
    if any(expression.find_data("algebra_variable")):
        raise ValueError("use 'Solve' with an equation to find a variable")
    return _linear(expression)[1]


def _quantity(expression: Tree) -> Fraction:
    children = expression.children
    operator = next(
        child for child in children
        if isinstance(child, Tree) and child.data != "algebra_the"
    )
    if operator.data == "algebra_fraction":
        amount = _number(children[-1])
        if _node_text(operator).lower() == "half":
            return amount / 2
        return _number(operator.children[0]) * amount / 4
    left, right = (_number(child) for child in children if isinstance(child, Tree)
                   and child.data == "algebra_sum")
    name = _node_text(operator)
    if name == "sum":
        return left + right
    if name == "difference":
        return left - right
    if name == "product":
        return left * right
    if name == "quotient":
        return left / right
    if left.denominator != 1 or right.denominator != 1 or left < 0 or right <= 0:
        raise ValueError("remainder requires a nonnegative integer and a positive integer divisor")
    return left % right


def _equation(equation: Tree, requested: str | None = None) -> str:
    variables = {_node_text(node) for node in equation.find_data("algebra_variable")}
    if len(variables) != 1:
        raise ValueError("provide a linear equation with one variable")
    (variable,) = variables
    if requested is not None and variable != requested:
        raise ValueError(f"{requested} is not the variable in the equation")
    left, _, right = equation.children
    a, b = _linear(left)
    c, d = _linear(right)
    if a == c:
        return "Infinitely many solutions." if b == d else "No solution."
    return f"{variable} = {(d - b) / (a - c)}"


def _measure(metric: str, shape: str, dimensions: Tree) -> str:
    entries = [(_node_text(kind), _number(amount))
               for kind, amount in (node.children for node in dimensions.find_data("geometry_dimension"))]
    sizes = dict(entries)
    if len(entries) != len(sizes) or any(value <= 0 for value in sizes.values()):
        raise ValueError("dimensions must be distinct and positive")
    if shape == "square" and sizes.keys() == {"side"}:
        side = sizes["side"]
        if metric in {"area", "perimeter"}:
            return str(side ** 2 if metric == "area" else 4 * side)
    if shape == "rectangle" and sizes.keys() in ({"width", "height"}, {"width", "length"}):
        width, other = sizes.values()
        if metric in {"area", "perimeter"}:
            return str(width * other if metric == "area" else 2 * (width + other))
    if shape == "triangle" and metric == "area" and sizes.keys() == {"base", "height"}:
        return str(sizes["base"] * sizes["height"] / 2)
    if shape == "circle" and sizes.keys() == {"radius"}:
        radius = sizes["radius"]
        coefficient = radius ** 2 if metric == "area" else 2 * radius
        return "pi" if coefficient == 1 else f"{coefficient} * pi"
    raise ValueError(f"unsupported dimensions for the {metric} of a {shape}")


def math_answer(question: str, parser: GrammarParser) -> str | None:
    try:
        tree = parser.parse(question).to_annotated_tree(resolve_ambiguity=True)
    except ParseError:
        return None

    try:
        if commands := list(tree.find_data("math_command")):
            parts = commands[0].children
            command = parts[-1]
            if command.data == "algebra_equation":
                requested = _node_text(parts[2]) if len(parts) == 5 else None
                return _equation(command, requested)
            return str(_number(command))
        (query,) = tree.find_data("math_query")
        children = [child for child in query.children if isinstance(child, Tree)]
        if len(children) == 2 and children[1].data == "algebra_sum":
            return str(_number(children[1]))
        if len(children) == 2 and children[1].data == "algebra_quantity":
            return str(_quantity(children[1]))
        shape = _node_text(next(query.find_data("geometry_shape_name")))
        if dimensions := list(query.find_data("geometry_dimensions")):
            metric = _node_text(next(query.find_data("geometry_metric")))
            return _measure(metric, shape, dimensions[0])
        if shape == "circle":
            raise ValueError("side counts and interior angles are defined here for polygons")
        sides = 3 if shape == "triangle" else 4
        if children[0].data == "math_how":
            return str(sides)
        return f"{(sides - 2) * 180} degrees"
    except ZeroDivisionError as exc:
        raise ValueError("division by zero is undefined") from exc
