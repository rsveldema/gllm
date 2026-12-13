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
    command = [sys.executable, str(CLI), str(checkpoint), "--calculator-only", "--question", question]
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


def _requested_tool(answer: str) -> tuple[str, dict] | None:
    block = cli._generated_tool_block(answer)
    if block is None:
        return None
    call = cli.parse_tool_call(block)
    return (call.name, call.arguments)


def _trained_tool_name(line: str) -> str | None:
    answer = json.loads(line).get("answer")
    if not isinstance(answer, str) or not answer.startswith("<tool>"):
        return None
    return json.loads(answer[len("<tool>"):-len("</tool>")])["name"]


def _curriculum_tool_examples() -> dict[str, set[tuple[str, str, str]]]:
    examples: dict[str, set[tuple[str, str, str]]] = {}
    for path in sorted((ROOT / "curriculum_qa").glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            question = record.get("question")
            answer = record.get("answer")
            if not isinstance(question, str) or not isinstance(answer, str):
                continue
            requested = _requested_tool(answer)
            if requested is None:
                continue
            tool, arguments = requested
            examples.setdefault(question, set()).add(
                (tool, json.dumps(arguments, sort_keys=True), path.name),
            )
    return examples


@pytest.mark.parametrize(
    ("provenance", "question", "tool", "arguments"),
    [
        pytest.param("reproduction", "Display the complete contents of CHANGELOG.md.", "cat",
                     {"path": "CHANGELOG.md"}, id="reproduction-cat"),
        pytest.param("reproduction", "Extract column 4 from each whitespace-separated line in data/report.txt.",
                     "awk", {"path": "data/report.txt", "field": 4}, id="reproduction-awk"),
        pytest.param("reproduction", "Search docs/guide.md for lines matching the regex TODO|FIXME.", "grep",
                     {"path": "docs/guide.md", "pattern": "TODO|FIXME"}, id="reproduction-grep"),
        pytest.param("reproduction", "Find every package-*.json file beneath examples.", "find",
                     {"path": "examples", "name": "package-*.json"}, id="reproduction-find"),
        pytest.param("reproduction", "Ask git for machine-readable status using porcelain version 2.", "git",
                     {"args": ["status", "--porcelain=v2"]}, id="reproduction-git-status"),
        pytest.param("reproduction", "Show the five most recent commits in compact one-line form.", "git",
                     {"args": ["log", "--oneline", "-n", "5"]}, id="reproduction-git-log"),
        pytest.param("reproduction", "Count consecutive copies of each entry in the already sorted file cities.txt.",
                     "uniq", {"args": ["-c", "cities.txt"]}, id="reproduction-uniq"),
        pytest.param("reproduction", "Display the first 25 lines from LICENSE.", "head",
                     {"args": ["-n", "25", "LICENSE"]}, id="reproduction-head"),
        pytest.param("reproduction", "Count the number of lines in src/main.rs.", "wc",
                     {"args": ["-l", "src/main.rs"]}, id="reproduction-wc"),
        pytest.param("reproduction", "List gzip statistics for snapshots/db.sql.gz.", "zcat",
                     {"args": ["-l", "snapshots/db.sql.gz"]}, id="reproduction-zcat"),
        pytest.param("reproduction", "Compare image-a.bin with image-b.bin one byte at a time.", "cmp",
                     {"args": ["image-a.bin", "image-b.bin"]}, id="reproduction-cmp"),
        pytest.param("reproduction", "Produce a unified diff of before.ini and after.ini.", "diff",
                     {"args": ["-u", "before.ini", "after.ini"]}, id="reproduction-diff"),
        pytest.param("novel", "Inspect the member table of bundles/nightly-assets.zip without unpacking it.", "unzip",
                     {"args": ["-l", "bundles/nightly-assets.zip"]}, id="novel-unzip"),
        pytest.param("novel", "Reveal readable character sequences embedded in out/telemetry-agent.", "strings",
                     {"args": ["out/telemetry-agent"]}, id="novel-strings"),
        pytest.param("novel", "Render engine/lexer.cc on standard output using clang-format's Mozilla preset.",
                     "clang-format", {"args": ["--style=Mozilla", "engine/lexer.cc"]},
                     id="novel-clang-format"),
        pytest.param("novel", "Explain how this shell resolves the command named wait.", "type",
                     {"args": ["wait"]}, id="novel-type"),
        pytest.param("novel", "Locate the executable selected for perl by the current PATH.", "which",
                     {"args": ["perl"]}, id="novel-which"),
        pytest.param("novel", "Query the maximum open-descriptor count applied to this shell session.", "ulimit",
                     {"args": ["-n"]}, id="novel-ulimit"),
        pytest.param("novel", "Duplicate assets/theme.css as staging/theme.snapshot.css.", "cp",
                     {"args": ["assets/theme.css", "staging/theme.snapshot.css"]}, id="novel-cp"),
        pytest.param("novel", "Read the timeout nested below gateway from environments/preview.yaml with yq.", "yq",
                     {"args": [".gateway.timeout", "environments/preview.yaml"]}, id="novel-yq"),
        pytest.param("novel", "Output all of docs/migration-notes.txt exactly as stored.", "cat",
                     {"path": "docs/migration-notes.txt"}, id="novel-cat"),
        pytest.param("novel", "Select whitespace field 6 from every row of metrics/weekly.dat.", "awk",
                     {"path": "metrics/weekly.dat", "field": 6}, id="novel-awk"),
        pytest.param("novel", "Locate lines matching ^export  inside packaging/env.sh.", "grep",
                     {"path": "packaging/env.sh", "pattern": "^export "}, id="novel-grep"),
        pytest.param("novel", "Search below fixtures for filenames matching response-??.json.", "find",
                     {"path": "fixtures", "name": "response-??.json"}, id="novel-find"),
        pytest.param("novel", "Request git's short status while retaining branch information.", "git",
                     {"args": ["status", "--short", "--branch"]}, id="novel-git"),
        # Invented tools exist only in curriculum_qa/tool_routing_synthetic.jsonl.
        # Their name and arguments are trained, but these sentences are not, so
        # each case measures whether routing survived the paraphrase.
        pytest.param("invented", "Have checksum read snippet-6.ini, draft-6.rs and e:\\modules\\scripts\\final-6.zip.",
                     "checksum",
                     {"args": ["snippet-6.ini", "draft-6.rs", "e:\\modules\\scripts\\final-6.zip"]},
                     id="invented-checksum"),
        pytest.param("invented", "Answer with q, passing --exclude who, --team, -o and --name.", "q",
                     {"args": ["--exclude who", "--team", "-o", "--name"]}, id="invented-q"),
        pytest.param("invented", "Let clang-check handle the -q chunk parameter.", "clang-check",
                     {"args": ["-q chunk"]}, id="invented-clang-check"),
        pytest.param(
            "invented",
            "Point bandwidth at the pipeline using 3764, -g before, -c 258, --realm sort, -e project, "
            "-p, archive/notes-6.sh, /src/report-6.py, -y and summary-6.gz.",
            "bandwidth",
            {"args": ["3764", "-g before", "-c 258", "--realm sort", "-e project", "-p",
                      "archive/notes-6.sh", "/src/report-6.py", "-y", "summary-6.gz"]},
            id="invented-bandwidth",
        ),
        pytest.param(
            "invented",
            "safe-copy should take --dir team, --kind width, theme-4.rs, -j 919, snapshot-4.xml, "
            "--project unit and e:\\assets\\api\\schema-4.rs.",
            "safe-copy",
            {"args": ["--dir team", "--kind width", "theme-4.rs", "-j 919", "snapshot-4.xml",
                      "--project unit", "e:\\assets\\api\\schema-4.rs"]},
            id="invented-safe-copy",
        ),
        pytest.param("invented", "Run tool-kit over 6497, notes-5.sql, 8096, --realm, specs/report-5.ini and summary-5.tsv.",
                     "tool-kit",
                     {"args": ["6497", "notes-5.sql", "8096", "--realm", "specs/report-5.ini", "summary-5.tsv"]},
                     id="invented-tool-kit"),
        pytest.param("invented", "lint is the right tool for -z, packaging/ledger-5.csv, -v, --label width and matrix-5.py.",
                     "lint",
                     {"args": ["-z", "packaging/ledger-5.csv", "-v", "--label width", "matrix-5.py"]},
                     id="invented-lint"),
        pytest.param("invented", "Reach for view-all with agent-6.xml, --where, lexer-6.json and -d.", "view-all",
                     {"args": ["agent-6.xml", "--where", "lexer-6.json", "-d"]}, id="invented-view-all"),
    ],
)
def test_checkpoint_tool_call(
    tool_predictor, provenance, question, tool, arguments, caplog, trace_case,
) -> None:
    # Scoring compares the tool request the model produced. The policy never
    # executes anything, so the CLI reports the request instead of running it.
    examples = _curriculum_tool_examples()
    matches = examples.get(question, set())
    expected = (tool, json.dumps(arguments, sort_keys=True), "tool_routing_generalization.jsonl")
    if provenance == "reproduction":
        assert expected in matches, "reproduction case must exactly match the focused training corpus"
    else:
        assert provenance in {"novel", "invented"}
        assert not matches, "novel scoring question leaked into a curriculum JSONL file"
    if provenance == "invented":
        trained = {
            name
            for path in (ROOT / "curriculum_qa").glob("*.jsonl")
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and (name := _trained_tool_name(line)) is not None
        }
        assert tool in trained, f"invented tool {tool!r} is not part of the training corpus"
    answer = None
    error = None
    try:
        with caplog.at_level(logging.INFO, logger="gllm.cli.trace"):
            answer = tool_predictor.answer(question, policy=cli.ToolPolicy(execute=False))
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        events = [
            json.loads(record.getMessage()) for record in caplog.records
            if record.name == "gllm.cli.trace"
        ]
        trace_case(question, events, answer=answer, error=error)
    request = _requested_tool(answer)
    assert request is not None, f"Model returned text without a tool call: {answer!r}"
    assert request == (tool, arguments)
