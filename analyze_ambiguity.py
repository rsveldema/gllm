"""Measure how often curriculum prose parses ambiguously.

Parses every question and context prose span of the curriculum JSONL files
with the English grammar and inspects the packed parse forest for
alternatives. A span counts as ambiguous when its forest contains a
branching node with more than one distinct alternative -- the situation that
expands to `_ambig` nodes and that `to_annotated_tree(resolve_ambiguity=True)`
would otherwise discard before graph construction. Use the report to estimate
whether parse-level forking (one graph per ambiguous alternative) is worth
its cost.
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
from pathlib import Path

from gllm import ParseError
from gllm.english_syntax import english_spans
from gllm.parser import GrammarParser

ROOT = Path(__file__).resolve().parent
CATEGORIES = ("question", "context")


class ParseTimeout(Exception):
    """Raised when a single span exceeds the per-span parse timeout."""


def _alarm_handler(signum, frame) -> None:
    raise ParseTimeout


def forest_has_ambiguity(forest) -> bool:
    """Check the packed parse forest for alternatives without expanding trees.

    In the packed record, kind-2 nodes branch into alternative parses. When
    such a node offers more than one distinct alternative, the expanded tree
    contains an `_ambig` node.
    """
    record = forest.root.record
    nodes = record["nodes"]

    def choices(index: int):
        if nodes[index][0] == 2:
            for child in nodes[index][1:]:
                yield from choices(child)
        else:
            yield index

    seen: set[int] = set()
    stack = [record["root"]]
    while stack:
        index = stack.pop()
        if index in seen:
            continue
        seen.add(index)
        kind, *data = nodes[index]
        if kind == 2:
            if len(dict.fromkeys(choices(index))) > 1:
                return True
            stack.extend(data)
        elif kind != 0:
            stack.extend(data[1:])


def record_prose(record: dict) -> list[tuple[str, str]]:
    texts = [("question", record.get("question", ""))]
    for entry in record.get("context", []):
        if entry.get("type") == "text":
            texts.append(("context", entry.get("text", "")))
        elif entry.get("type") == "exchange":
            texts.append(("context", entry.get("question", "")))
    return texts


def new_stats() -> dict:
    return {
        category: {"spans": 0, "ambiguous": 0, "unparseable": 0, "records_ambiguous": 0}
        for category in CATEGORIES
    }


def new_stats() -> dict:
    return {
        category: {
            "spans": 0, "ambiguous": 0, "unparseable": 0, "timeout": 0,
            "records_ambiguous": 0,
        }
        for category in CATEGORIES
    }


def analyze_file(
    path: Path, parser: GrammarParser, limit: int | None, max_examples: int,
    timeout: int,
) -> tuple[dict, list[tuple[str, int, str, str]]]:
    stats = new_stats()
    stats["records"] = 0
    examples: list[tuple[str, int, str, str]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if limit is not None and stats["records"] >= limit:
            break
        if not line.strip():
            continue
        record = json.loads(line)
        stats["records"] += 1
        seen_ambiguous = {category: False for category in CATEGORIES}
        for category, text in record_prose(record):
            for span in english_spans(text):
                bucket = stats[category]
                bucket["spans"] += 1
                if timeout:
                    signal.signal(signal.SIGALRM, _alarm_handler)
                    signal.alarm(timeout)
                try:
                    forest = parser.parse(span)
                except ParseError:
                    bucket["unparseable"] += 1
                    continue
                except ParseTimeout:
                    bucket["timeout"] += 1
                    continue
                finally:
                    if timeout:
                        signal.alarm(0)
                if forest_has_ambiguity(forest):
                    bucket["ambiguous"] += 1
                    seen_ambiguous[category] = True
                    if len(examples) < max_examples:
                        examples.append((path.name, line_number, category, span))
        for category in CATEGORIES:
            if seen_ambiguous[category]:
                stats[category]["records_ambiguous"] += 1
    return stats, examples


def merge(total: dict, stats: dict) -> None:
    total["records"] += stats["records"]
    for category in CATEGORIES:
        for key in ("spans", "ambiguous", "unparseable", "timeout", "records_ambiguous"):
            total[category][key] += stats[category][key]


def report(label: str, stats: dict) -> None:
    records = stats["records"]
    print(f"{label}: {records} records")
    for category in CATEGORIES:
        bucket = stats[category]
        spans = bucket["spans"]
        ambiguous = bucket["ambiguous"]
        percent = f"{100 * ambiguous / spans:.1f}%" if spans else "n/a"
        record_percent = (
            f"{100 * bucket['records_ambiguous'] / records:.1f}%" if records else "n/a"
        )
        print(
            f"  {category}: {ambiguous}/{spans} spans ambiguous ({percent}), "
            f"{bucket['unparseable']} unparseable, {bucket['timeout']} timed out; "
            f"{bucket['records_ambiguous']}/{records} records affected ({record_percent})"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths", type=Path, nargs="*",
        help="JSONL files or directories (default: curriculum_qa)",
    )
    parser.add_argument("--limit", type=int, help="maximum records to read per file")
    parser.add_argument(
        "--timeout", type=int, default=5, metavar="SECONDS",
        help="per-span parse timeout; 0 disables it (default: 5)",
    )
    parser.add_argument(
        "--examples", type=int, default=10,
        help="ambiguous spans to print as examples",
    )
    args = parser.parse_args()
    files: list[Path] = []
    for path in args.paths or [ROOT / "curriculum_qa"]:
        if path.is_dir():
            files.extend(sorted(path.glob("*.jsonl")))
        else:
            files.append(path)
    if not files:
        print("no JSONL files found", file=sys.stderr)
        return 1
    grammar_parser = GrammarParser.from_file(ROOT / "grammars" / "simple_english.bnf")
    overall = new_stats()
    overall["records"] = 0
    examples: list[tuple[str, int, str, str]] = []
    for path in files:
        stats, file_examples = analyze_file(
            path, grammar_parser, args.limit, args.examples, args.timeout,
        )
        merge(overall, stats)
        examples.extend(file_examples)
        report(path.name, stats)
    print()
    report("TOTAL", overall)
    if examples:
        print("\nexamples:")
        for name, line_number, category, span in examples[: args.examples]:
            print(f"  {name}:{line_number} [{category}] {span}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
