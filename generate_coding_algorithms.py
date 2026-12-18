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
from string import Template

ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / "curriculum_qa" / "coding_algorithms_train.jsonl"
VALIDATION_PATH = ROOT / "curriculum_qa" / "coding_algorithms_validation.jsonl"

_QUICK_PY = Template("""def $fn($arr):
    if len($arr) <= 1:
        return $arr
    $pivot = $arr[0]
    $low = [$item for $item in $arr[1:] if $item < $pivot]
    $high = [$item for $item in $arr[1:] if $item >= $pivot]
    return $fn($low) + [$pivot] + $fn($high)
""")

_QUICK_CPP = Template("""#include <vector>
std::vector<int> $fn(std::vector<int> $arr) {
    if ($arr.size() <= 1) return $arr;
    int $pivot = $arr[0];
    std::vector<int> $low;
    std::vector<int> $high;
    for (std::size_t $item = 1; $item < $arr.size(); ++$item) {
        if ($arr[$item] < $pivot) $low.push_back($arr[$item]);
        else $high.push_back($arr[$item]);
    }
    auto $left = $fn($low);
    auto $right = $fn($high);
    $left.push_back($pivot);
    $left.insert($left.end(), $right.begin(), $right.end());
    return $left;
}
""")

_MERGE_PY = Template("""def $fn($arr):
    if len($arr) <= 1:
        return $arr
    $mid = len($arr) // 2
    $left = $fn($arr[:$mid])
    $right = $fn($arr[$mid:])
    $result = []
    $i = $j = 0
    while $i < len($left) and $j < len($right):
        if $left[$i] <= $right[$j]:
            $result.append($left[$i])
            $i += 1
        else:
            $result.append($right[$j])
            $j += 1
    return $result + $left[$i:] + $right[$j:]
""")

_MERGE_CPP = Template("""#include <vector>
std::vector<int> $fn(std::vector<int> $arr) {
    if ($arr.size() <= 1) return $arr;
    std::size_t $mid = $arr.size() / 2;
    std::vector<int> $left($arr.begin(), $arr.begin() + $mid);
    std::vector<int> $right($arr.begin() + $mid, $arr.end());
    $left = $fn($left);
    $right = $fn($right);
    std::vector<int> $result;
    std::size_t $i = 0;
    std::size_t $j = 0;
    while ($i < $left.size() && $j < $right.size()) {
        if ($left[$i] <= $right[$j]) $result.push_back($left[$i++]);
        else $result.push_back($right[$j++]);
    }
    while ($i < $left.size()) $result.push_back($left[$i++]);
    while ($j < $right.size()) $result.push_back($right[$j++]);
    return $result;
}
""")

_BINARY_PY = Template("""def $fn($arr, $target):
    $low = 0
    $high = len($arr) - 1
    while $low <= $high:
        $mid = ($low + $high) // 2
        if $arr[$mid] == $target:
            return $mid
        if $arr[$mid] < $target:
            $low = $mid + 1
        else:
            $high = $mid - 1
    return -1
""")

_BINARY_CPP = Template("""#include <vector>
int $fn(std::vector<int> $arr, int $target) {
    int $low = 0;
    int $high = static_cast<int>($arr.size()) - 1;
    while ($low <= $high) {
        int $mid = ($low + $high) / 2;
        if ($arr[$mid] == $target) return $mid;
        if ($arr[$mid] < $target) $low = $mid + 1;
        else $high = $mid - 1;
    }
    return -1;
}
""")

_HEAP_SEARCH_PY = Template("""def $fn($arr, $target):
    $pending = [0]
    while $pending:
        $index = $pending.pop()
        if $index >= len($arr) or $arr[$index] < $target:
            continue
        if $arr[$index] == $target:
            return $index
        $pending.append($index * 2 + 1)
        $pending.append($index * 2 + 2)
    return -1
""")

_HEAP_SEARCH_CPP = Template("""#include <vector>
int $fn(std::vector<int> $arr, int $target) {
    std::vector<int> $pending = {0};
    while (!$pending.empty()) {
        int $index = $pending.back();
        $pending.pop_back();
        if ($index >= static_cast<int>($arr.size()) || $arr[$index] < $target) continue;
        if ($arr[$index] == $target) return $index;
        $pending.push_back($index * 2 + 1);
        $pending.push_back($index * 2 + 2);
    }
    return -1;
}
""")

_BFS_PY = Template("""def $fn($graph, $start):
    $seen = [$start]
    $order = []
    while $seen:
        $node = $seen.pop(0)
        $order.append($node)
        for $neighbor in $graph.get($node, []):
            if $neighbor not in $seen and $neighbor not in $order:
                $seen.append($neighbor)
    return $order
""")

_BFS_CPP = Template("""#include <algorithm>
#include <map>
#include <vector>
std::vector<int> $fn(const std::map<int, std::vector<int>>& $graph, int $start) {
    std::vector<int> $seen = {$start};
    std::vector<int> $order;
    while (!$seen.empty()) {
        int $node = $seen.front();
        $seen.erase($seen.begin());
        $order.push_back($node);
        auto $found = $graph.find($node);
        if ($found == $graph.end()) continue;
        for (int $neighbor : $found->second) {
            if (std::find($seen.begin(), $seen.end(), $neighbor) == $seen.end() &&
                std::find($order.begin(), $order.end(), $neighbor) == $order.end()) {
                $seen.push_back($neighbor);
            }
        }
    }
    return $order;
}
""")

_DFS_PY = Template("""def $fn($graph, $start):
    $seen = set()
    $order = []
    $pending = [$start]
    while $pending:
        $node = $pending.pop()
        if $node in $seen:
            continue
        $seen.add($node)
        $order.append($node)
        for $neighbor in $graph.get($node, []):
            if $neighbor not in $seen:
                $pending.append($neighbor)
    return $order
""")

_DFS_CPP = Template("""#include <algorithm>
#include <map>
#include <vector>
std::vector<int> $fn(const std::map<int, std::vector<int>>& $graph, int $start) {
    std::vector<int> $seen;
    std::vector<int> $order;
    std::vector<int> $pending = {$start};
    while (!$pending.empty()) {
        int $node = $pending.back();
        $pending.pop_back();
        if (std::find($seen.begin(), $seen.end(), $node) != $seen.end()) continue;
        $seen.push_back($node);
        $order.push_back($node);
        auto $found = $graph.find($node);
        if ($found == $graph.end()) continue;
        for (int $neighbor : $found->second) {
            if (std::find($seen.begin(), $seen.end(), $neighbor) == $seen.end()) {
                $pending.push_back($neighbor);
            }
        }
    }
    return $order;
}
""")

_BPLUS_SEARCH_PY = Template("""def $fn($keys, $target):
    $low = 0
    $high = len($keys) - 1
    while $low <= $high:
        $mid = ($low + $high) // 2
        $key = $keys[$mid][0]
        if $key == $target:
            return $keys[$mid][1]
        if $key < $target:
            $low = $mid + 1
        else:
            $high = $mid - 1
    return -1
""")

_BPLUS_SEARCH_CPP = Template("""#include <utility>
#include <vector>
int $fn(const std::vector<std::pair<int, int>>& $keys, int $target) {
    int $low = 0;
    int $high = static_cast<int>($keys.size()) - 1;
    while ($low <= $high) {
        int $mid = ($low + $high) / 2;
        int $key = $keys[$mid].first;
        if ($key == $target) return $keys[$mid].second;
        if ($key < $target) $low = $mid + 1;
        else $high = $mid - 1;
    }
    return -1;
}
""")

_TREE_PY = Template("""class $node:
    def __init__(self, $value):
        self.$value = $value
        self.$left = None
        self.$right = None

class $tree:
    def $insert(self, $root, $value):
        if $root is None:
            return $node($value)
        if $value < $root.$value:
            $root.$left = self.$insert($root.$left, $value)
        else:
            $root.$right = self.$insert($root.$right, $value)
        return $root

    def $search(self, $root, $value):
        if $root is None:
            return False
        if $root.$value == $value:
            return True
        if $value < $root.$value:
            return self.$search($root.$left, $value)
        return self.$search($root.$right, $value)
""")

_TREE_CPP = Template("""struct $node {
    int $value;
    $node* $left;
    $node* $right;
    $node(int $value) : $value($value), $left(nullptr), $right(nullptr) {}
};

class $tree {
public:
    $node* $insert($node* $root, int $value) {
        if ($root == nullptr) return new $node($value);
        if ($value < $root->$value) $root->$left = $insert($root->$left, $value);
        else $root->$right = $insert($root->$right, $value);
        return $root;
    }
    bool $search($node* $root, int $value) {
        if ($root == nullptr) return false;
        if ($root->$value == $value) return true;
        if ($value < $root->$value) return $search($root->$left, $value);
        return $search($root->$right, $value);
    }
};
""")

_HEAP_CLASS_PY = Template("""import heapq

class $cls:
    def __init__(self):
        self.$items = []

    def $push(self, $value):
        heapq.heappush(self.$items, $value)

    def $pop(self):
        return heapq.heappop(self.$items)
""")

_HEAP_CLASS_CPP = Template("""#include <functional>
#include <queue>
#include <vector>
class $cls {
public:
    void $push(int $value) {
        $items.push($value);
    }
    int $pop() {
        int $value = $items.top();
        $items.pop();
        return $value;
    }
private:
    std::priority_queue<int, std::vector<int>, std::greater<int>> $items;
};
""")

_BPLUS_CLASS_PY = Template("""class $cls:
    def __init__(self, $order=4):
        self.$order = $order
        self.$keys = []

    def $insert(self, $value):
        self.$keys.append($value)
        self.$keys.sort()

    def $search(self, $value):
        $low = 0
        $high = len(self.$keys) - 1
        while $low <= $high:
            $mid = ($low + $high) // 2
            if self.$keys[$mid] == $value:
                return True
            if self.$keys[$mid] < $value:
                $low = $mid + 1
            else:
                $high = $mid - 1
        return False
""")

_BPLUS_CLASS_CPP = Template("""#include <algorithm>
#include <vector>
class $cls {
public:
    void $insert(int $value) {
        $keys.push_back($value);
        std::sort($keys.begin(), $keys.end());
    }
    bool $search(int $value) const {
        int $low = 0;
        int $high = static_cast<int>($keys.size()) - 1;
        while ($low <= $high) {
            int $mid = ($low + $high) / 2;
            if ($keys[$mid] == $value) return true;
            if ($keys[$mid] < $value) $low = $mid + 1;
            else $high = $mid - 1;
        }
        return false;
    }
private:
    std::vector<int> $keys;
};
""")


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
        _variant(fn="locate_sorted", arr="sorted_items", target="goal", low="begin", high="finish", mid="mid_value"),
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
        _variant(fn="leaf_search", keys="leaf_items", target="goal", low="begin", high="finish", mid="half", key="key_item"),
    ],
    "binary_tree": [
        _variant(node="TreeValue", tree="TreeStore", value="tree_value"),
    ],
    "heap": [
        _variant(cls="HeapStore", items="items", value="piece"),
    ],
    "bplus_tree": [
        _variant(cls="BPlusLeafStore", keys="index_items", value="tree_item"),
    ],
}

_QUESTIONS = {
    "quick_sort": "Write a {language} function {fn}({arr}) that returns {arr} sorted with quick sort using {pivot}, {low}, {high}, {item}, {left} and {right}.",
    "merge_sort": "Write a {language} function {fn}({arr}) that returns {arr} sorted with merge sort using {mid}, {left}, {right}, {result}, {i} and {j}.",
    "binary_search": "Write a {language} function {fn}({arr}, {target}) that returns the index of {target} in a sorted list using binary search and {low}, {high} and {mid}.",
    "heap_search": "Write a {language} function {fn}({arr}, {target}) that returns the index of {target} in a heap array using heap search and {pending} and {index}.",
    "bfs": "Write a {language} function {fn}({graph}, {start}) that returns the visited values in breadth-first order using {seen}, {order}, {node}, {neighbor} and {found}.",
    "dfs": "Write a {language} function {fn}({graph}, {start}) that returns the visited values in depth-first order using {seen}, {order}, {pending}, {node}, {neighbor} and {found}.",
    "bplus_search": "Write a {language} function {fn}({keys}, {target}) that returns the matching value in a B+ tree leaf using key search and {low}, {high}, {mid} and {key}.",
    "binary_tree": "Write a {language} class {tree} with node class {node}, field {value}, children {left} and {right}, {root} and methods {insert} and {search}.",
    "heap": "Write a {language} class {cls} with a min-heap, field {items}, value {value}, and methods {push} and {pop}.",
    "bplus_tree": "Write a {language} class {cls} with a B+ tree, field {keys}, value {value}, capacity {order}, {low}, {high}, {mid}, and methods {insert} and {search}.",
}

_TEMPLATES = {
    ("Python", "quick_sort"): _QUICK_PY,
    ("C++", "quick_sort"): _QUICK_CPP,
    ("Python", "merge_sort"): _MERGE_PY,
    ("C++", "merge_sort"): _MERGE_CPP,
    ("Python", "binary_search"): _BINARY_PY,
    ("C++", "binary_search"): _BINARY_CPP,
    ("Python", "heap_search"): _HEAP_SEARCH_PY,
    ("C++", "heap_search"): _HEAP_SEARCH_CPP,
    ("Python", "bfs"): _BFS_PY,
    ("C++", "bfs"): _BFS_CPP,
    ("Python", "dfs"): _DFS_PY,
    ("C++", "dfs"): _DFS_CPP,
    ("Python", "bplus_search"): _BPLUS_SEARCH_PY,
    ("C++", "bplus_search"): _BPLUS_SEARCH_CPP,
    ("Python", "binary_tree"): _TREE_PY,
    ("C++", "binary_tree"): _TREE_CPP,
    ("Python", "heap"): _HEAP_CLASS_PY,
    ("C++", "heap"): _HEAP_CLASS_CPP,
    ("Python", "bplus_tree"): _BPLUS_CLASS_PY,
    ("C++", "bplus_tree"): _BPLUS_CLASS_CPP,
}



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
    for variants_by_family in (TRAIN_VARIANTS, VALIDATION_VARIANTS):
        for variants in variants_by_family.values():
            for variant in variants:
                names.update(value.casefold() for value in variant.values())
    return frozenset(names)


_FIXED_NAMES = _all_fixed_names()


def _random_name(rng: random.Random, used: set[str], *, pascal: bool) -> str:
    while True:
        syllable_count = rng.choice((2, 2, 3))
        parts = [rng.choice(_SYLLABLES) for _ in range(syllable_count)]
        if pascal:
            name = "".join(part.capitalize() for part in parts)
        else:
            name = "".join(parts)
        folded = name.casefold()
        if folded not in used and folded not in _FIXED_NAMES:
            used.add(folded)
            return name


def random_variants(seed: int, variants_per_family: int = 2) -> dict[str, list[dict[str, str]]]:
    """Build fresh identifier sets for epoch-by-epoch regeneration.

    Validation and static seed names are excluded so every generated epoch is
    held out from the validation file and from earlier epochs.
    """
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used = set(_FIXED_NAMES)
    generated: dict[str, list[dict[str, str]]] = {}
    for family in TRAIN_VARIANTS:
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
            template = _TEMPLATES[(language, family)]
            for variant in family_variants:
                values = {**_TEMPLATE_DEFAULTS, **variant}
                if family == "binary_tree":
                    values["cls"] = values["tree"]
                output.append({
                    "context": [],
                    "question": _QUESTIONS[family].format(
                        language=language, **values,
                    ),
                    "answer": template.substitute(values),
                    "epoch": -1,
                    "output_type": "code",
                })
    return output


def records(split: str) -> list[dict[str, object]]:
    variants = TRAIN_VARIANTS if split == "train" else VALIDATION_VARIANTS
    return _render_records(variants)


def random_records(seed: int, variants_per_family: int = 2) -> list[dict[str, object]]:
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
