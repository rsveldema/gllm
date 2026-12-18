#!/projects/gllm/.venv/bin/python
"""Validate that every prose span in QA records parses under the strict grammar.

Runs each record through the trainer's graph builder (train._text_answer_graph),
which is the exact gate the trainer applies, and reports the spans that fail.
Failures are grouped by a normalized word pattern so one grammar gap shows up
as a single line with counts and examples instead of thousands of records.

Usage:
    ./validate_prose.py                       # sweep curriculum_qa/*.jsonl
    ./validate_prose.py path/to/file.jsonl    # sweep specific files
    ./validate_prose.py --top 40 --jobs 8
    ./validate_prose.py --full failures.txt   # write every failure line
"""

import argparse
import importlib.util
import multiprocessing
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CORPUS_GLOB = "curriculum_qa/*.jsonl"


def _load_trainer():
    spec = importlib.util.spec_from_file_location("gllm_train_validate_prose", ROOT / "train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_TRAINER = None


def _trainer():
    global _TRAINER
    if _TRAINER is None:
        _TRAINER = _load_trainer()
    return _TRAINER


def _record_jobs(path: Path) -> list[tuple[str, int, str]]:
    jobs = []
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                jobs.append((str(path), number, line.strip()))
    return jobs


def _check_batch(batch: list[tuple[str, int, str]]) -> list[tuple[str, int, str]]:
    graph = _trainer()._text_answer_graph
    failures = []
    for source, number, line in batch:
        try:
            graph(source, line)
        except Exception as exc:  # noqa: BLE001
            failures.append((source, number, f"{type(exc).__name__}: {exc}"))
    return failures


def _normalized(span: str) -> str:
    text = re.sub(r"[A-Z]\b", "X", span)
    text = re.sub(r"[A-Za-z]+", "w", text)
    text = re.sub(r"[0-9]+", "N", text)
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="*", help="JSONL files (default: curriculum_qa/*.jsonl)")
    parser.add_argument("--top", type=int, default=25, help="patterns to show")
    parser.add_argument("--jobs", type=int, default=8, help="worker processes")
    parser.add_argument("--full", type=Path, help="write every failure to this file")
    args = parser.parse_args()

    paths = args.paths or sorted(ROOT.glob(CORPUS_GLOB))
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise SystemExit(f"missing files: {', '.join(map(str, missing))}")

    batches = [batch for path in paths for batch in _record_jobs(path)]
    total = sum(len(batch) for batch in batches)
    print(f"validating {total} records in {len(paths)} files with {args.jobs} workers")

    if args.jobs <= 1 or total < 2000:
        failures = _check_batch(batches)
    else:
        chunk = max(1, len(batches) // (args.jobs * 4))
        chunks = [batches[i:i + chunk] for i in range(0, len(batches), chunk)]
        with multiprocessing.Pool(args.jobs) as pool:
            failures = [item for part in pool.imap_unordered(_check_batch, chunks) for item in part]

    if args.full is not None:
        with args.full.open("w", encoding="utf-8") as out:
            for source, number, message in failures:
                out.write(f"{source}:{number}: {message}\n")

    if not failures:
        print("all prose parses")
        return 0

    per_file = Counter(source.rsplit("/", 1)[-1] for source, _, _ in failures)
    print(f"\n{len(failures)} failing records across {len(per_file)} files:")
    for name, count in per_file.most_common(15):
        print(f"  {count:6d}  {name}")

    by_pattern: dict[str, list[str]] = defaultdict(list)
    for source, _, message in failures:
        match = re.search(r"grammar: (.*)$", message)
        span = match.group(1) if match else message
        if len(span) >= 2 and span[0] == span[-1] and span[0] in "'\"":
            span = span[1:-1]
        by_pattern[_normalized(span)].append(f"{source.rsplit('/', 1)[-1]}: {span}")

    print(f"\ntop {min(args.top, len(by_pattern))} failure patterns ({len(by_pattern)} distinct):")
    for pattern, examples in sorted(by_pattern.items(), key=lambda item: -len(item[1]))[:args.top]:
        sample = examples[0]
        print(f"  {len(examples):6d}  {pattern[:90]}")
        print(f"          e.g. {sample[:140]}")
    print("\nre-run with --full <file> for the complete list")
    return 1


if __name__ == "__main__":
    sys.exit(main())
