from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "cli.py"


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


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    config = metafunc.config
    checkpoint = ROOT / config.getoption("--checkpoint")
    if not checkpoint.is_file():
        raise pytest.UsageError(f"checkpoint does not exist: {checkpoint}")
    count = config.getoption("--count")
    if count <= 0:
        raise pytest.UsageError("--count must be a positive integer")
    try:
        questions = load_questions(ROOT / config.getoption("--questions"))
    except (OSError, ValueError) as exc:
        raise pytest.UsageError(str(exc)) from exc
    if count > len(questions):
        raise pytest.UsageError(f"requested {count} questions, but only {len(questions)} are available")

    metafunc.parametrize(
        ("checkpoint", "question", "expected"),
        [
            pytest.param(checkpoint, question, expected, id=f"{index}: {question}")
            for index, (question, expected) in enumerate(questions[:count], 1)
        ],
    )


def test_checkpoint_answer(
    checkpoint: Path, question: str, expected: str, tmp_path: Path,
) -> None:
    result = subprocess.run(
        [sys.executable, str(CLI), str(checkpoint), "--question", question],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"CLI exited {result.returncode}: {result.stderr.strip()}"
    assert result.stdout.strip() == expected
