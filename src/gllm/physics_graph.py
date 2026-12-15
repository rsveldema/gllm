"""Grammar-derived semantic graphs for controlled numerical physics QA."""

from functools import lru_cache
from pathlib import Path

from lark import Lark, Tree, UnexpectedInput

from .bpe import ByteBPE


PHYSICS_RELATIONS = frozenset({
    "physics_lexeme", "physics_formula", "physics_lhs", "physics_operand",
    "physics_binding", "physics_value", "physics_query", "physics_operator",
    "physics_candidate", "physics_unit",
})
PHYSICS_LABELS = frozenset({
    "physics:query", "physics:quantity", "physics:value",
    "physics:operator:times", "physics:operator:divided",
    "physics:operator:subtract", "physics:operator:convert",
    "physics:operator:square_times", "physics:operator:triple_times",
    "physics:operator:conserve",
})


@lru_cache(maxsize=1)
def _parser() -> Lark:
    path = Path(__file__).resolve().parents[2] / "grammars" / "physics_qa.lark"
    return Lark.open(str(path), parser="earley", ambiguity="resolve")


def _parse(text: str) -> Tree | None:
    try:
        return _parser().parse(text.strip())
    except UnexpectedInput:
        return None


def _words(tree: Tree) -> str:
    return " ".join(str(token).lower() for token in tree.scan_values(lambda value: not isinstance(value, Tree)))


def physics_graph(
    premises: list[str], question: str, tokenizer: ByteBPE,
) -> tuple[list[str], list[tuple[str, int, int, float]], int] | None:
    formulas = [tree for text in premises if (tree := _parse(text)) is not None]
    query = _parse(question)
    query_kind = query.children[0].data if query is not None else None
    narrative_kinds = {"speed_story", "force_story", "conversion_story", "acceleration_story", "unit_story"}
    knowledge = {
        "mass_energy_question": ("square_times", "energy", ("mass", "speed of light")),
        "conservation_question": ("conserve", "total energy", ("isolated system",)),
        "force_question": ("times", "force", ("mass", "acceleration")),
        "momentum_question": ("times", "momentum", ("mass", "velocity")),
        "kinetic_question": ("square_times", "kinetic energy", ("one half mass", "velocity")),
        "potential_question": ("triple_times", "potential energy", ("mass", "gravitational acceleration", "height")),
        "planck_question": ("times", "photon energy", ("Planck constant", "frequency")),
    }
    if query_kind not in {"question", "file_question", *narrative_kinds, *knowledge}:
        return None
    if query_kind in {"question", *knowledge} and not formulas:
        return None

    labels: list[str] = []
    edges: list[tuple[str, int, int, float]] = []
    quantities: dict[str, int] = {}

    def node(label: str) -> int:
        labels.append(f"physics:{label}")
        return len(labels) - 1

    def edge(name: str, source: int, target: int) -> None:
        edges.append((f"physics_{name}", source, target, 1.0))

    def quantity(value: Tree | str) -> int:
        name = _words(value) if isinstance(value, Tree) else value
        if name not in quantities:
            quantities[name] = node("quantity")
            for token in tokenizer.encode(name):
                labels.append(f"answer_token:{tokenizer.token_label(token)}")
                edge("lexeme", len(labels) - 1, quantities[name])
        return quantities[name]

    root = node("query")

    def bind(name: str, value: str) -> None:
        value_node = node("value")
        for token in tokenizer.encode(value):
            labels.append(f"answer_token:{tokenizer.token_label(token)}")
            edge("value", len(labels) - 1, value_node)
        edge("binding", value_node, quantity(name))

    def operation(name: str, result: str, operands: tuple[str, ...]) -> None:
        operation_node = node(f"operator:{name}")
        edge("operator", operation_node, root)
        edge("lhs", operation_node, quantity(result))
        for operand in operands:
            edge("operand", quantity(operand), operation_node)
        edge("formula", operation_node, root)
    for parsed in formulas:
        formula_nodes = list(parsed.find_data("formula"))
        if parsed.children[0].data == "formula":
            formula_nodes.insert(0, parsed.children[0])
        if not formula_nodes:
            continue
        formula = formula_nodes[0]
        measures = [child for child in formula.children if isinstance(child, Tree) and child.data == "measure"]
        if len(measures) != 3:
            continue
        operation_tree = next(child for child in formula.children if isinstance(child, Tree) and child.data in {"times", "divided"})
        operation(str(operation_tree.data), _words(measures[0]), (_words(measures[1]), _words(measures[2])))

    query_tree = query.children[0]
    bindings = list(query_tree.find_data("binding"))
    for parsed in formulas:
        bindings.extend(parsed.find_data("binding"))
    for binding in bindings:
        measure = next(binding.find_data("measure"))
        value = next(binding.scan_values(lambda item: getattr(item, "type", None) == "NUMBER"))
        bind(_words(measure), str(value))

    numbers = [str(token) for token in query_tree.scan_values(lambda item: getattr(item, "type", None) == "NUMBER")]
    requested: str | Tree
    if query_kind == "speed_story":
        bind("distance", numbers[0]); bind("time", numbers[1])
        operation("divided", "speed", ("distance", "time")); requested = "speed"
    elif query_kind == "force_story":
        bind("mass", numbers[0]); bind("acceleration", numbers[1])
        operation("times", "force", ("mass", "acceleration")); requested = "force"
    elif query_kind == "conversion_story":
        bind("mass in kilograms", numbers[0]); bind("kilograms to grams", "1000")
        operation("convert", "mass in grams", ("mass in kilograms", "kilograms to grams")); requested = "mass in grams"
    elif query_kind == "acceleration_story":
        bind("initial velocity", numbers[0]); bind("final velocity", numbers[1]); bind("time", numbers[2])
        operation("subtract", "change in velocity", ("final velocity", "initial velocity"))
        operation("divided", "acceleration", ("change in velocity", "time")); requested = "acceleration"
    elif query_kind == "unit_story":
        tokens = list(query_tree.scan_values(lambda item: getattr(item, "type", None) in {"UNIT_KIND", "UNIT_NAME"}))
        requested = f"unit of {tokens[0]}"
        for choice in tokens[1:]:
            edge("candidate", quantity(str(choice)), root)
            edge("unit", quantity(str(choice)), quantity(requested))
    elif query_kind in knowledge:
        operator, result, operands = knowledge[query_kind]
        operation(operator, result, operands)
        requested = result
    else:
        requested = [child for child in query_tree.children if isinstance(child, Tree) and child.data == "measure"][-1]
    edge("query", quantity(requested), root)
    return labels, edges, root
