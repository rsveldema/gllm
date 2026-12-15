"""Build a semantic input graph from controlled logic QA language."""

from functools import lru_cache
from pathlib import Path
import re

from lark import Lark, Tree, UnexpectedInput

from .bpe import ByteBPE


LOGIC_RELATIONS = frozenset({
    "logic_lexeme", "logic_premise", "logic_fact", "logic_antecedent",
    "logic_consequent", "logic_assumption", "logic_candidate",
    "logic_query_claim", "logic_quantified_subject", "logic_quantified_predicate",
    "logic_order_before", "logic_order_after", "logic_constraint",
})
_CLAIM_QUERY = re.compile(
    r"^(?:does this statement follow from the facts and rules|"
    r"is this claim entailed, contradicted, or undetermined by the premises)\?\s*(.+)$",
    re.IGNORECASE | re.DOTALL,
)
_SENTENCES = re.compile(r"[.!?](?=\s|$)|\n+")
_QUANTIFIED_BODY = re.compile(r"(.+?)\s+((?:does not|is not|are not|is|are|has|have|needs?)\s+.+)", re.I)
_CONJUNCTION = re.compile(r"\s+and\s+", re.I)
_SHARED_PREDICATE = re.compile(r"(.+?)\s+are\s+(.+)$", re.I)


@lru_cache(maxsize=1)
def _parser() -> Lark:
    grammar = Path(__file__).resolve().parents[2] / "grammars" / "logic_qa.lark"
    return Lark.open(str(grammar), parser="earley", ambiguity="resolve")


@lru_cache(maxsize=8192)
def _parse(text: str) -> Tree | None:
    try:
        return _parser().parse(text.strip(" .!?\t\n"))
    except UnexpectedInput:
        return None


def _canonical(text: str) -> str:
    text = " ".join(text.lower().strip(" ,.!?").split())
    return text.removesuffix(" holds")


def logic_choice_options(question: str) -> tuple[str, ...]:
    query = _parse(question)
    if query is None or query.data == "fact":
        query = _parse(question.split("?", 1)[0])
    if query is not None and query.data in {"choice", "narrative_choice"}:
        return tuple(str(child).strip() for child in query.children[-2:])
    return ()


def logic_graph(
    premises: list[str], question: str, tokenizer: ByteBPE,
) -> tuple[list[str], list[tuple[str, int, int, float]], int] | None:
    parsed = [
        tree for text in premises for sentence in _SENTENCES.split(text)
        if sentence.strip() and (tree := _parse(sentence)) is not None
    ]
    claim = _CLAIM_QUERY.fullmatch(question.strip())
    query = _parse(question)
    if query is None or query.data == "fact":
        query = _parse(question.split("?", 1)[0])
    query_kind = str(query.data) if query is not None else "fact"
    structured = any(tree.data != "fact" for tree in parsed)
    if not (claim or query_kind in {"choice", "narrative_choice"} or (parsed and structured)):
        return None

    labels: list[str] = []
    edges: list[tuple[str, int, int, float]] = []
    propositions: dict[str, int] = {}

    def node(label: str) -> int:
        labels.append(f"logic:{label}")
        return len(labels) - 1

    def edge(relation: str, source: int, target: int) -> None:
        edges.append((f"logic_{relation}", source, target, 1.0))

    def proposition(text: str) -> int:
        key = _canonical(text)
        if key not in propositions:
            index = node("proposition")
            propositions[key] = index
            for token in tokenizer.encode(key):
                labels.append(f"answer_token:{tokenizer.token_label(token)}")
                edge("lexeme", len(labels) - 1, index)
        return propositions[key]

    def implication(antecedents: list[str], consequent: str) -> int:
        rule = node("rule")
        for antecedent in antecedents:
            edge("antecedent", proposition(antecedent), rule)
        edge("consequent", rule, proposition(consequent))
        return rule

    root = node(f"query:{'claim' if claim else query_kind}")
    for tree in parsed:
        kind = str(tree.data)
        parts = [str(child) for child in tree.children if child is not None]
        if kind == "conditional":
            antecedents = _CONJUNCTION.split(parts[0].strip(" ,"))
            if len(antecedents) > 1 and (shared := _SHARED_PREDICATE.fullmatch(antecedents[-1])):
                subjects = [*antecedents[:-1], shared[1]]
                antecedents = [f"{subject} is {shared[2]}" for subject in subjects]
            result = implication(antecedents, parts[1])
        elif kind == "equivalence":
            result = implication([parts[1]], parts[0])
            edge("premise", implication([parts[0]], parts[1]), root)
        elif kind == "necessary":
            result = implication([parts[0]], parts[1])
        elif kind == "whenever":
            result = implication([parts[1]], parts[0])
        elif kind == "quantified":
            quantifier, body = parts
            result = node(f"quantifier:{quantifier.lower()}")
            if split := _QUANTIFIED_BODY.fullmatch(body):
                edge("quantified_subject", proposition(split[1]), result)
                edge("quantified_predicate", result, proposition(split[2]))
            else:
                edge("quantified_subject", proposition(body), result)
        elif kind == "ordering":
            left, relation, right = parts
            first, second = (right, left) if relation.lower().endswith("after") else (left, right)
            result = node("ordering")
            edge("order_before", proposition(first), result)
            edge("order_after", result, proposition(second))
        elif kind == "cardinality":
            result = node(f"cardinality:{parts[0].lower()}")
            edge("constraint", proposition(parts[1]), result)
        else:
            result = node("fact")
            edge("fact", result, proposition(" ".join(parts)))
        edge("premise", result, root)
    if claim:
        edge("query_claim", proposition(claim[1]), root)
    elif query_kind in {"choice", "narrative_choice"}:
        parts = list(map(str, query.children))
        assumption = parts[0]
        candidates = parts[-2:]
        edge("assumption", node("assumption"), proposition(assumption))
        for candidate in candidates:
            edge("candidate", proposition(candidate), root)
    elif query_kind == "polar":
        subject, predicate = map(str, query.children)
        edge("query_claim", proposition(f"{subject} is {predicate}"), root)
    else:
        edge("query_claim", proposition(question), root)
    return labels, edges, root
