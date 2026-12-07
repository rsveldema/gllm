from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent
CLI = ROOT / "cli.py"
DEFAULT_QUESTIONS = ROOT / "tests" / "score_questions.jsonl"


def _positive_int(value: str) -> int:
    try:
        result = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if result <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def load_questions(path: Path) -> list[tuple[str, str]]:
    questions = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc
            if not isinstance(record, dict) or set(record) != {"question", "answer"}:
                raise ValueError(f"{path}:{line_number}: expected question and answer fields")
            question, answer = record["question"], record["answer"]
            if not isinstance(question, str) or not question.strip():
                raise ValueError(f"{path}:{line_number}: question must be a nonempty string")
            if not isinstance(answer, str) or not answer:
                raise ValueError(f"{path}:{line_number}: answer must be a nonempty string")
            questions.append((question, answer))
    if not questions:
        raise ValueError(f"{path}: no scoring questions")
    return questions


def score_questions(checkpoint: Path, questions: list[tuple[str, str]]) -> tuple[int, int]:
    correct = 0
    with TemporaryDirectory(prefix="gllm-score-") as workdir:
        for index, (question, expected) in enumerate(questions, 1):
            result = subprocess.run(
                [
                    sys.executable,
                    str(CLI),
                    str(checkpoint),
                    "--question",
                    question,
                ],
                cwd=workdir,
                capture_output=True,
                text=True,
                check=False,
            )
            actual = result.stdout.strip()
            passed = result.returncode == 0 and actual == expected
            correct += passed
            print(f"[{'PASS' if passed else 'FAIL'}] {index}/{len(questions)} {question}")
            if not passed:
                print(f"  expected: {expected!r}")
                if result.returncode:
                    print(f"  CLI exited {result.returncode}: {result.stderr.strip()}")
                else:
                    print(f"  actual:   {actual!r}")

    percentage = 100 * correct / len(questions)
    print(f"Score: {correct}/{len(questions)} ({percentage:.1f}%)")
    return correct, len(questions)


def main() -> int:
    parser = argparse.ArgumentParser(description="Score a checkpoint on held-out CLI questions.")
    parser.add_argument(
        "checkpoint",
        nargs="?",
        type=Path,
        default=Path("checkpoints/curriculum.pt"),
        help="checkpoint path (default: checkpoints/curriculum.pt)",
    )
    parser.add_argument(
        "--count",
        type=_positive_int,
        default=10,
        help="number of questions to score from the start of the set (default: 10)",
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=DEFAULT_QUESTIONS,
        help="JSONL file containing question and answer fields",
    )
    args = parser.parse_args()
    checkpoint = args.checkpoint if args.checkpoint.is_absolute() else ROOT / args.checkpoint
    question_path = args.questions if args.questions.is_absolute() else ROOT / args.questions
    if not checkpoint.is_file():
        parser.error(f"checkpoint does not exist: {checkpoint}")
    try:
        questions = load_questions(question_path)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.count > len(questions):
        parser.error(f"requested {args.count} questions, but only {len(questions)} are available")
    score_questions(checkpoint, questions[:args.count])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
