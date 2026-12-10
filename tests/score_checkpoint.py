from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import cli


ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "cli.py"


def load_questions(path: Path) -> list[tuple[str, str, str | None]]:
    questions = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc
            if not isinstance(record, dict) or set(record) - {"question", "answer", "context"}:
                raise ValueError(f"{path}:{line_number}: expected question, answer, and optional text context")
            question, answer = record.get("question"), record.get("answer")
            context = record.get("context")
            if not isinstance(question, str) or not question.strip():
                raise ValueError(f"{path}:{line_number}: question must be a nonempty string")
            if not isinstance(answer, str) or not answer:
                raise ValueError(f"{path}:{line_number}: answer must be a nonempty string")
            if "context" in record and (not isinstance(context, str) or not context.strip()):
                raise ValueError(f"{path}:{line_number}: context must be nonempty text")
            questions.append((question, answer, context))
    if not questions:
        raise ValueError(f"{path}: no scoring questions")
    return questions


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    if "expected" not in metafunc.fixturenames:
        return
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
        ("checkpoint", "question", "expected", "context"),
        [
            pytest.param(checkpoint, question, expected, context, id=f"{index}: {question}")
            for index, (question, expected, context) in enumerate(questions[:count], 1)
        ],
    )


def test_checkpoint_answer(
    checkpoint: Path, question: str, expected: str, context: str | None, tmp_path: Path, trace_case,
) -> None:
    command = [sys.executable, str(CLI), str(checkpoint), "--question", question]
    if context is not None:
        context_path = tmp_path / "context.txt"
        context_path.write_text(context, encoding="utf-8")
        command.extend(("--context", str(context_path)))
    result = subprocess.run(
        command,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    trace_path = tmp_path / "cli.log"
    events = (
        [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
        if trace_path.is_file() else []
    )
    trace_case(
        question, events, stdout=result.stdout, stderr=result.stderr, returncode=result.returncode,
    )
    assert result.returncode == 0, f"CLI exited {result.returncode}: {result.stderr.strip()}"
    assert result.stdout.strip() == expected


@pytest.fixture(scope="module")
def score_log(pytestconfig: pytest.Config):
    path = ROOT / pytestconfig.getoption("--score-log")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        yield stream


@pytest.fixture
def trace_case(score_log, request: pytest.FixtureRequest):
    def write(question, events, **result):
        case = {
            "case": request.node.nodeid,
            "checkpoint": str(ROOT / request.config.getoption("--checkpoint")),
            "question": question,
        }
        for event in events:
            print(json.dumps({**case, **event}), file=score_log)
        print(json.dumps({**case, "event": "score.result", **result}), file=score_log, flush=True)

    return write


@pytest.fixture(scope="module")
def tool_predictor(pytestconfig: pytest.Config):
    checkpoint = ROOT / pytestconfig.getoption("--checkpoint")
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield cli.NextWordPredictor(checkpoint)
    finally:
        torch.set_num_threads(previous_threads)


@pytest.mark.parametrize(
    ("question", "tool", "arguments"),
    [
        pytest.param("Print the text of pyproject.toml.", "cat", {"path": "pyproject.toml"}, id="cat-config"),
        pytest.param("Read the contents of score.sh.", "cat", {"path": "score.sh"}, id="cat-script"),
        pytest.param("Extract whitespace-separated field 2 from each line of README.md.", "awk",
                     {"path": "README.md", "field": 2}, id="awk-second-field"),
        pytest.param("Print whitespace-separated column 1 of pyproject.toml.", "awk",
                     {"path": "pyproject.toml", "field": 1}, id="awk-first-field"),
        pytest.param("Find lines beginning with def in cli.py using the regex ^def .", "grep",
                     {"path": "cli.py", "pattern": "^def "}, id="grep-definitions"),
        pytest.param("Search README.md for the regex pytest.", "grep",
                     {"path": "README.md", "pattern": "pytest"}, id="grep-readme"),
        pytest.param("Find files matching test_*.py under tests.", "find",
                     {"path": "tests", "name": "test_*.py"}, id="find-tests"),
        pytest.param("Find files named train-*.json under configs.", "find",
                     {"path": "configs", "name": "train-*.json"}, id="find-configs"),
        pytest.param("Run git status with --porcelain=v1.", "git",
                     {"args": ["status", "--porcelain=v1"]}, id="git-status"),
        pytest.param("Run git log --oneline -n 3.", "git",
                     {"args": ["log", "--oneline", "-n", "3"]}, id="git-log"),
    ],
)
def test_checkpoint_tool_call(tool_predictor, question, tool, arguments, monkeypatch, caplog, trace_case) -> None:
    run_tool = cli.run_workspace_tool
    executed = []

    def check_and_run(name, args, workspace):
        assert (name, args) == (tool, arguments)
        output = run_tool(name, args, workspace)
        executed.append(output)
        return output

    monkeypatch.setattr(cli, "run_workspace_tool", check_and_run)
    answer = None
    error = None
    try:
        with caplog.at_level(logging.INFO, logger="gllm.cli.trace"):
            answer = tool_predictor.answer(question)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        events = [
            json.loads(record.getMessage()) for record in caplog.records
            if record.name == "gllm.cli.trace"
        ]
        trace_case(question, events, answer=answer, error=error)
    assert executed, f"Model returned text without executing a tool: {answer!r}"
    assert executed == [answer]
