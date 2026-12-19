"""Generate Python and C++ algorithm/data-structure QA records.

The same families are instantiated with disjoint identifier and type names in
train and validation so the coding expert must learn code patterns rather than
specific symbol names. Static files are deterministic; `random_records` builds
fresh identifier sets for per-epoch regeneration. Questions name every
identifier used by the answer so unseen identifiers can be copied from the
prompt instead of guessed.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from generator_names import random_identifier

ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / "curriculum_qa" / "coding_algorithms_train.jsonl"
VALIDATION_PATH = ROOT / "curriculum_qa" / "coding_algorithms_validation.jsonl"
_ENV = Environment(
    loader=FileSystemLoader(ROOT / "templates" / "coding_algorithms"),
    undefined=StrictUndefined,
    keep_trailing_newline=True,
    autoescape=False,
)
_LANGUAGE_SUFFIXES = {"Python": "py", "C++": "cpp"}


def _code_template(language: str, family: str):
    return _ENV.get_template(f"{family}.{_LANGUAGE_SUFFIXES[language]}.j2")


def _question_template(family: str):
    return _ENV.get_template(f"{family}.question.j2")

def _variant(**values: str) -> dict[str, str]:
    return values


TRAIN_VARIANTS = {
    "quick_sort": [
        _variant(fn="quick_order", arr="values", pivot="split_value", low="lower", high="upper", item="entry"),
        _variant(fn="fast_partition_sort", arr="records", pivot="chosen", low="smaller", high="larger", item="element"),
    ],
    "merge_sort": [
        _variant(fn="merge_order", arr="numbers", mid="middle", left="left_half", right="right_half", result="merged", i="left_index", j="right_index"),
        _variant(fn="split_merge_sort", arr="values", mid="center", left="low_half", right="high_half", result="combined", i="first_index", j="second_index"),
    ],
    "binary_search": [
        _variant(fn="find_sorted_index", arr="sorted_values", target="wanted", low="left", high="right", mid="middle"),
        _variant(fn="binary_lookup", arr="ordered_numbers", target="needle", low="start", high="end", mid="probe"),
    ],
    "heap_search": [
        _variant(fn="heap_lookup", arr="heap_values", target="wanted", pending="queue", index="position"),
        _variant(fn="tree_array_search", arr="array_values", target="needle", pending="stack", index="slot"),
    ],
    "bfs": [
        _variant(fn="breadth_walk", graph="network", start="root", seen="frontier", order="visited", node="current", neighbor="next_node"),
        _variant(fn="level_order", graph="links", start="origin", seen="queue", order="result", node="item", neighbor="linked"),
    ],
    "dfs": [
        _variant(fn="depth_walk", graph="network", start="root", seen="visited", order="result", pending="stack", node="current", neighbor="next_node"),
        _variant(fn="deep_order", graph="links", start="origin", seen="known", order="sequence", pending="work", node="item", neighbor="linked"),
    ],
    "bplus_search": [
        _variant(fn="leaf_lookup", keys="leaf_entries", target="wanted", low="left", high="right", mid="middle", key="current_key"),
        _variant(fn="plus_tree_search", keys="leaf_pairs", target="needle", low="start", high="end", mid="probe", key="item_key"),
    ],
    "binary_tree": [
        _variant(node="TreeNode", tree="BinarySearchTree", value="key"),
        _variant(node="BranchNode", tree="OrderedTree", value="payload"),
    ],
    "heap": [
        _variant(cls="MinHeapStore", items="heap_items", value="item"),
        _variant(cls="PriorityHeap", items="values", value="entry"),
    ],
    "bplus_tree": [
        _variant(cls="BPlusTree", keys="tree_keys", value="key"),
        _variant(cls="PlusTreeStore", keys="stored_keys", value="entry"),
    ],
}

VALIDATION_VARIANTS = {
    "quick_sort": [
        _variant(fn="sort_samples", arr="samples", pivot="anchor", low="low", high="high", item="sample"),
    ],
    "merge_sort": [
        _variant(fn="combine_sort", arr="scores", mid="cut", left="left_side", right="right_side", result="output", i="a_index", j="b_index"),
    ],
    "binary_search": [
        _variant(fn="locate_sorted", arr="ranked_items", target="goal", low="begin", high="finish", mid="mid_value"),
    ],
    "heap_search": [
        _variant(fn="heap_find", arr="heap_data", target="goal", pending="todo", index="item_index"),
    ],
    "bfs": [
        _variant(fn="bfs_scan", graph="graph_data", start="begin", seen="open_set", order="output", node="place", neighbor="nearby"),
    ],
    "dfs": [
        _variant(fn="dfs_scan", graph="graph_data", start="begin", seen="done", order="output", pending="todo", node="place", neighbor="nearby"),
    ],
    "bplus_search": [
        _variant(fn="leaf_search", keys="leaf_items", target="goal", low="begin", high="finish", mid="midpoint", key="key_item"),
    ],
    "binary_tree": [
        _variant(node="TreeValue", tree="TreeStore", value="tree_value"),
    ],
    "heap": [
        _variant(cls="HeapStore", items="items", value="piece"),
    ],
    "bplus_tree": [
        _variant(cls="BPlusLeafStore", keys="middle_items", value="tree_entry"),
    ],
}

DATA_STRUCTURE_VARIANTS = {
    "hash_map_impl": [
        _variant(cls="HashMapStore", buckets="map_buckets", key="entry_key", value="entry_value"),
    ],
    "hash_map_stdlib": [
        _variant(fn="store_lookup", items="map_items", key="map_key", value="map_value"),
    ],
    "hash_unordered_impl": [
        _variant(cls="HashSetStore", buckets="set_buckets", value="set_value"),
    ],
    "hash_unordered_stdlib": [
        _variant(fn="insert_contains", items="set_items", value="set_value"),
    ],
    "stack_impl": [
        _variant(cls="ArrayStack", items="stack_items", value="stack_value"),
    ],
    "stack_stdlib": [
        _variant(fn="push_peek", items="stack_items", value="stack_value"),
    ],
    "deque_impl": [
        _variant(cls="ListDeque", items="deque_items", value="deque_value"),
    ],
    "deque_stdlib": [
        _variant(fn="push_front_value", items="deque_items", value="deque_value"),
    ],
}

GENERATED_FAMILIES = (*TRAIN_VARIANTS, *DATA_STRUCTURE_VARIANTS)

_TEMPLATE_DEFAULTS = {
    "left": "left",
    "right": "right",
    "insert": "insert",
    "search": "search",
    "push": "push",
    "pop": "pop",
    "root": "root",
    "found": "found",
    "low": "low",
    "high": "high",
    "mid": "mid",
    "order": "order",
    "buckets": "buckets",
    "key": "key",
    "index": "index",
    "item": "item",
    "lookup": "lookup",
    "contains": "contains",
    "peek": "peek",
    "push_back": "push_back",
    "push_front": "push_front",
    "pop_back": "pop_back",
    "pop_front": "pop_front",
}

_FAMILY_PLACEHOLDERS = {
    "quick_sort": ("fn", "arr", "pivot", "low", "high", "item", "left", "right"),
    "merge_sort": ("fn", "arr", "mid", "left", "right", "result", "i", "j"),
    "binary_search": ("fn", "arr", "target", "low", "high", "mid"),
    "heap_search": ("fn", "arr", "target", "pending", "index"),
    "bfs": ("fn", "graph", "start", "seen", "order", "node", "neighbor", "found"),
    "dfs": ("fn", "graph", "start", "seen", "order", "pending", "node", "neighbor", "found"),
    "bplus_search": ("fn", "keys", "target", "low", "high", "mid", "key"),
    "binary_tree": ("node", "tree", "value", "left", "right", "insert", "search", "root"),
    "heap": ("cls", "items", "value", "push", "pop"),
    "bplus_tree": ("cls", "keys", "value", "insert", "search", "low", "high", "mid", "order"),
    "hash_map_impl": ("cls", "buckets", "key", "value", "item", "index", "insert", "lookup"),
    "hash_map_stdlib": ("fn", "items", "key", "value"),
    "hash_unordered_impl": ("cls", "buckets", "value", "index", "insert", "contains"),
    "hash_unordered_stdlib": ("fn", "items", "value"),
    "stack_impl": ("cls", "items", "value", "push", "pop", "peek"),
    "stack_stdlib": ("fn", "items", "value"),
    "deque_impl": ("cls", "items", "value", "push_back", "push_front", "pop_back", "pop_front"),
    "deque_stdlib": ("fn", "items", "value"),
}
_PASCAL_PLACEHOLDERS = frozenset({"node", "tree", "cls"})
_RESERVED_NAMES = frozenset({
    "and", "as", "assert", "async", "await", "auto", "bool", "break", "case",
    "catch", "char", "class", "const", "continue", "default", "def", "delete",
    "do", "double", "else", "enum", "extends", "false", "final", "float", "for",
    "from", "global", "goto", "if", "import", "in", "inline", "int", "is",
    "lambda", "long", "namespace", "new", "none", "nonlocal", "not", "null",
    "nullptr", "operator", "or", "pass", "private", "protected", "public",
    "raise", "return", "self", "short", "signed", "sizeof", "static", "struct",
    "super", "switch", "template", "this", "throw", "true", "try", "typedef",
    "typename", "unsigned", "using", "virtual", "void", "volatile", "while",
    "with", "yield", "left", "right", "std", "vector", "map", "queue", "stack",
})
_SYLLABLES = (
    "ba", "be", "bi", "bo", "ca", "ce", "co", "da", "de", "di", "do", "fa",
    "fe", "fi", "fo", "ga", "ge", "gi", "go", "ha", "he", "hi", "ho", "ka",
    "ke", "ki", "ko", "la", "le", "li", "lo", "ma", "me", "mi", "mo", "na",
    "ne", "ni", "no", "pa", "pe", "pi", "po", "ra", "re", "ri", "ro", "sa",
    "se", "si", "so", "ta", "te", "ti", "to", "va", "ve", "vi", "vo", "wa",
    "we", "wi", "wo", "za", "ze", "zi", "zo",
)


def _all_fixed_names() -> frozenset[str]:
    names = set(_TEMPLATE_DEFAULTS.values()) | set(_RESERVED_NAMES)
    for variants_by_family in (TRAIN_VARIANTS, VALIDATION_VARIANTS, DATA_STRUCTURE_VARIANTS):
        for variants in variants_by_family.values():
            for variant in variants:
                names.update(value.casefold() for value in variant.values())
    return frozenset(names)


_FIXED_NAMES = _all_fixed_names()


def _random_name(rng: random.Random, used: set[str], *, pascal: bool) -> str:
    return random_identifier(rng, used, pascal=pascal, reserved=_FIXED_NAMES)


def random_variants(seed: int, variants_per_family: int = 3) -> dict[str, list[dict[str, str]]]:
    """Build fresh identifier sets for epoch-by-epoch regeneration.

    Validation and static seed names are excluded so every generated epoch is
    held out from the validation file and from earlier epochs.
    """
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used = set(_FIXED_NAMES)
    generated: dict[str, list[dict[str, str]]] = {}
    for family in GENERATED_FAMILIES:
        family_variants = []
        for _ in range(variants_per_family):
            variant = {
                placeholder: _random_name(
                    rng, used, pascal=placeholder in _PASCAL_PLACEHOLDERS,
                )
                for placeholder in _FAMILY_PLACEHOLDERS[family]
            }
            family_variants.append(variant)
        generated[family] = family_variants
    return generated


def _render_records(variants: dict[str, list[dict[str, str]]]) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for family, family_variants in variants.items():
        for language in ("Python", "C++"):
            template = _code_template(language, family)
            for variant in family_variants:
                values = {**_TEMPLATE_DEFAULTS, **variant}
                if family == "binary_tree":
                    values["cls"] = values["tree"]
                output.append({
                    "context": [],
                    "question": _question_template(family).render(
                        language=language, **values,
                    ),
                    "answer": template.render(**values),
                    "epoch": -1,
                    "output_type": "code",
                })
    return output


def records(split: str) -> list[dict[str, object]]:
    variants = TRAIN_VARIANTS if split == "train" else VALIDATION_VARIANTS
    return _render_records(variants)


def random_records(seed: int, variants_per_family: int = 3) -> list[dict[str, object]]:
    return _render_records(random_variants(seed, variants_per_family))


def main() -> None:
    for path, split in ((TRAIN_PATH, "train"), (VALIDATION_PATH, "validation")):
        rows = records(split)
        path.write_text(
            "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows),
            encoding="utf-8",
        )
        print(f"wrote {len(rows)} records to {path}")


if __name__ == "__main__":
    main()
