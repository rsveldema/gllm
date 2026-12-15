"""Build grounded question graphs over code, logic, and physics contexts."""

from __future__ import annotations

import re
from collections import defaultdict

from lark import Token, Tree

from .parser import GrammarParser, RelationEdge, _node_text


ANSWER_CANDIDATE = "qa_answer_candidate"
LOGIC_IMPLICATION = "qa_logic_implication"
LOGIC_SUPPORTED = "qa_logic_supported"
OPENMP_ELIGIBLE = "qa_openmp_eligible"
OPENMP_DIRECTIVE = "#pragma omp parallel for"
_IDENTIFIER = r"[A-Za-z_][A-Za-z0-9_]*"
_ELEMENTWISE_LOOP = re.compile(
    rf"for \( int (?P<index>{_IDENTIFIER}) = 0 ; (?P=index) < {_IDENTIFIER} ; "
    rf"(?P=index) \+\+ \) \{{ {_IDENTIFIER} \[ (?P=index) \] \+\+ ; \}}"
)


def _openmp_question(query: Tree, context: Tree, answer_slot: Tree) -> Tree:
    attributes = query.meta.attributes
    requested = attributes["requested_function"]
    functions = [
        function for function in context.find_data("function_definition")
        if (symbol := getattr(function.meta, "attributes", {}).get("symbol_path")) is not None
        and _node_text(symbol) == str(requested)
    ]
    if len(functions) != 1:
        raise ValueError(f"expected exactly one definition of {requested}")
    body = next(edge.target for edge in functions[0].meta.relations if edge.name == "has_body")
    if any(body.find_data("preprocessor_directive")):
        raise ValueError("the function already contains a preprocessor directive")

    edges = [RelationEdge("qa_question_intent", attributes["intent"], answer_slot)]
    statements = body.children[1]
    while statements.children:
        statement, statements = statements.children
        head = statement.children[0]
        if head != "for":
            continue
        edges.append(RelationEdge(ANSWER_CANDIDATE, answer_slot, head))
        tokens = statement.scan_values(lambda node: isinstance(node, Token))
        if _ELEMENTWISE_LOOP.fullmatch(" ".join(tokens)):
            edges.append(RelationEdge(OPENMP_ELIGIBLE, requested, head))
    if not any(edge.name == OPENMP_ELIGIBLE for edge in edges):
        raise ValueError("no supported elementwise loop found in the requested function")
    combined = Tree("qa_openmp_sample", [query, context, answer_slot])
    combined.meta.relations = tuple(edges)
    return combined


def insert_openmp_directive(source: str, offset: int) -> str:
    line_start = source.rfind("\n", 0, offset) + 1
    prefix = source[line_start:offset]
    indent = prefix[:len(prefix) - len(prefix.lstrip(" \t"))]
    newline = "\r\n" if "\r\n" in source else "\n"
    if prefix.strip():
        indent += "    "
        return f"{source[:offset]}{newline}{indent}{OPENMP_DIRECTIVE}{newline}{indent}{source[offset:]}"
    return f"{source[:offset]}{OPENMP_DIRECTIVE}{newline}{indent}{source[offset:]}"


def question_tree(
    question: str, context: Tree, question_parser: GrammarParser,
) -> Tree:
    query = question_parser.parse(question).to_annotated_tree(resolve_ambiguity=True)
    return ground_question(query, context)


def _logic_question(query: Tree, context: Tree, answer_slot: Tree) -> Tree:
    attributes = query.meta.attributes
    premise = attributes["logic_premise"]
    choices = (attributes["first_choice"], attributes["second_choice"])
    if choices[0] == choices[1] or premise in choices:
        raise ValueError("provide two distinct conclusions other than the premise")

    propositions = {}
    successors: dict[str, set[str]] = defaultdict(set)
    edges = []
    for implication in context.find_data("logic_implication"):
        statement = implication.meta.attributes
        left, right = statement["antecedent"], statement["consequent"]
        if left.children[-1] != "holds" or right.children[-1] != "holds":
            raise ValueError("logic QA premises must use named propositions such as 'P holds'")
        antecedent = left.meta.attributes["head"]
        consequent = right.meta.attributes["head"]
        source = propositions.setdefault(str(antecedent), antecedent)
        target = propositions.setdefault(str(consequent), consequent)
        edges.append(RelationEdge(LOGIC_IMPLICATION, source, target))
        successors[str(antecedent)].add(str(consequent))
    for term in (premise, *choices):
        if str(term) not in propositions:
            raise ValueError(f"{term} is absent from the logical premises")
    edges.append(RelationEdge("qa_logic_given", premise, propositions[str(premise)]))
    reachable = {str(premise)}
    pending = [str(premise)]
    while pending:
        unseen = successors[pending.pop()] - reachable
        reachable.update(unseen)
        pending.extend(unseen)
    supported = [choice for choice in choices if str(choice) in reachable]
    if len(supported) != 1:
        raise ValueError("exactly one answer choice must follow from the given proposition")
    edges.append(RelationEdge(LOGIC_SUPPORTED, premise, supported[0]))
    for choice in choices:
        edges.append(RelationEdge("qa_logic_option", propositions[str(choice)], choice))
        edges.append(RelationEdge(ANSWER_CANDIDATE, answer_slot, choice))
    combined = Tree("qa_logic_sample", [query, context, answer_slot])
    combined.meta.relations = tuple(edges)
    return combined


def ground_question(query: Tree, context: Tree) -> Tree:
    answer_slot = Tree("qa_answer_slot", [])
    if "logic_premise" in query.meta.attributes:
        return _logic_question(query, context, answer_slot)
    if "requested_function" in query.meta.attributes:
        return _openmp_question(query, context, answer_slot)
    intent = query.meta.attributes["intent"]
    requested_type = query.meta.attributes["requested_type"]
    edges = [RelationEdge("qa_question_intent", intent, answer_slot)]
    candidates = []
    for function in context.find_data("function_definition"):
        symbol = getattr(function.meta, "attributes", {}).get("symbol")
        if isinstance(symbol, Token):
            candidates.append((symbol, function))
    candidates.sort(key=lambda candidate: candidate[0].start_pos)
    if not candidates:
        raise ValueError("the context contains no named function definitions")
    has_evidence = False
    requested_role = "return" if intent == "returns" else "parameter"
    for symbol, function in candidates:
        edges.append(RelationEdge(ANSWER_CANDIDATE, answer_slot, symbol))
        evidence = []
        for relation in getattr(function.meta, "relations", ()):
            if relation.name == "returns_type":
                evidence.append(("return", relation.target))
            elif relation.name == "takes_parameters" and isinstance(relation.target, Tree):
                evidence.extend(
                    ("parameter", edge.target)
                    for parameter in relation.target.find_data("parameter")
                    for edge in getattr(parameter.meta, "relations", ())
                    if edge.name == "parameter_type"
                )
        for role, type_node in evidence:
            edges.append(RelationEdge(f"qa_{role}_type", type_node, symbol))
            if _node_text(type_node) == str(requested_type):
                has_evidence |= role == requested_role
                edges.append(RelationEdge("qa_type_match", requested_type, type_node))

    if not has_evidence:
        raise ValueError(f"the context contains no function that {intent} {requested_type}")
    combined = Tree("qa_sample", [query, context, answer_slot])
    combined.meta.relations = tuple(edges)
    return combined
