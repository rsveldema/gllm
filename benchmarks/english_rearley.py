"""Compare the production generated Earley and reference Lark parsers."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

from lark import Lark, Tree
from lark.exceptions import UnexpectedInput

from gllm import GrammarParser, ParseError
from gllm.english_syntax import english_spans
from gllm.parser import _annotate_tree


ROOT = Path(__file__).resolve().parents[1]


def samples(count):
    seen = set()
    sources = ("arithmetic_multidigit_addition.jsonl", "arithmetic_multidigit_multiplication.jsonl")
    for name, remaining in zip(sources, ((count + 1) // 2, count // 2), strict=True):
        if not remaining:
            continue
        with (ROOT / "curriculum_qa" / name).open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                for span in english_spans(row["question"]) + english_spans(row["answer"]):
                    if span not in seen:
                        seen.add(span)
                        yield span
                        remaining -= 1
                        if remaining == 0:
                            break
                if remaining == 0:
                    break


def lark_reference(grammar):
    """Build the former Earley grammar for comparison only."""
    names = {name: f"rule_{i}" for i, name in enumerate(dict.fromkeys(p.lhs for p in grammar.productions))}
    terms = {}
    rules = defaultdict(list)
    for index, production in enumerate(grammar.productions):
        rhs = []
        for symbol in production.rhs:
            if symbol.terminal:
                key = (symbol.name, symbol.regex)
                rhs.append(terms.setdefault(key, f"TERM_{len(terms)}"))
            else:
                rhs.append(names[symbol.name])
        rules[production.lhs].append(f"{' '.join(rhs)} -> production_{index}")
    definition = [f"{names[head]}: {' | '.join(alts)}" for head, alts in rules.items()]
    for (name, regex), key in terms.items():
        pattern = f"/{name}/" if regex else json.dumps(name, ensure_ascii=False)
        definition.append(f"{key}: {pattern}")
    definition.extend(("%import common.WS", "%ignore WS"))
    starts = [names[grammar.start_symbol], names["technical_sentence"]]
    parser = Lark("\n".join(definition), parser="earley", ambiguity="resolve", start=starts)

    def convert(tree):
        if not isinstance(tree, Tree):
            return tree
        production = grammar.productions[int(str(tree.data).removeprefix("production_"))]
        restored = Tree(production.lhs, [convert(child) for child in tree.children], meta=tree.meta)
        restored.meta.production = production
        return restored

    def parse(span):
        for start in starts:
            try:
                return _annotate_tree(convert(parser.parse(span, start=start)), span)
            except UnexpectedInput:
                continue
        return None

    return parse


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--samples", type=int, default=48)
    count = args.parse_args().samples
    if count <= 0:
        args.error("--samples must be positive")
    spans = list(samples(count))
    parser = GrammarParser.from_file(ROOT / "grammars/simple_english.bnf")
    baseline = lark_reference(parser.grammar)

    def rearley(span):
        try:
            return parser.parse(span).to_annotated_tree(resolve_ambiguity=True)
        except ParseError:
            return None

    def fingerprint(tree):
        if tree is None:
            return None
        if not isinstance(tree, Tree):
            return str(tree), tree.start_pos, tree.end_pos
        production = getattr(tree.meta, "production", None)
        return production, tuple(fingerprint(child) for child in tree.children)

    start = perf_counter()
    parser.prepare()
    print(f"Rearley build/cache preparation: {perf_counter() - start:.3f}s", flush=True)
    results = []
    for label, parse in (("Lark", baseline), ("Rearley", rearley)):
        start = perf_counter()
        trees = [parse(span) for span in spans]
        elapsed = perf_counter() - start
        print(f"{label} parse and annotate: {elapsed:.3f}s, accepted {sum(t is not None for t in trees)}/{len(spans)}")
        results.append(trees)

    pairs = list(zip(*results, strict=True))
    both = [(a, b) for a, b in pairs if a is not None and b is not None]
    print(f"Acceptance agreement: {sum((a is None) == (b is None) for a, b in pairs)}/{len(spans)}")
    print(f"Exact production-tree agreement: {sum(fingerprint(a) == fingerprint(b) for a, b in both)}/{len(both)}")
    for span, (left, right) in zip(spans, pairs, strict=True):
        if (left is None) != (right is None):
            print(f"Acceptance mismatch (Lark={left is not None}, Rearley={right is not None}): {span}")


if __name__ == "__main__":
    main()
