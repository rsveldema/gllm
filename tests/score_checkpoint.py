from __future__ import annotations

import ast
import json
import logging
import subprocess
import sys
import threading
from pathlib import Path

import pytest
import torch

import cli
import generate_code_classes
from train import ContextEntry, _parse_qa_record, _qa_jsonl_record

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "cli.py"


def _score_observation(events: list[dict]) -> dict[str, object]:
    completions = [
        event.get("completion")
        for event in events
        if event.get("event") == "model.completed"
    ]
    tools = []
    for event in events:
        if event.get("event") == "tool.sent":
            tools.append({
                "name": event.get("name"),
                "arguments": event.get("arguments"),
            })
        elif event.get("event") == "tool.received":
            if not tools:
                tools.append({"name": event.get("name")})
            tools[-1]["error" if "error" in event else "reply"] = event.get(
                "error" if "error" in event else "reply"
            )
    return {
        "model_completion": completions[-1] if completions else None,
        "tools": tools,
    }


def _format_score_observation(observation: dict[str, object]) -> str:
    return (
        "model completion and tool activity:\n"
        + json.dumps(observation, ensure_ascii=False, indent=2)
    )


def _run_cli_with_live_stderr(command: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    process = subprocess.Popen(
        command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True,
    )
    assert process.stdout is not None and process.stderr is not None
    stderr_lines: list[str] = []

    def relay_stderr() -> None:
        for line in process.stderr:
            stderr_lines.append(line)
            print(line, end="", file=sys.stderr, flush=True)

    relay = threading.Thread(target=relay_stderr, daemon=True)
    relay.start()
    stdout = process.stdout.read()
    returncode = process.wait()
    relay.join()
    return subprocess.CompletedProcess(
        command, returncode, stdout, "".join(stderr_lines),
    )


def load_questions(path: Path) -> list[tuple[str, str, list[ContextEntry], int, str]]:
    questions = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc
            if not isinstance(record, dict) or set(record) - {
                "question", "answer", "context", "fork_depth", "output_type",
            }:
                raise ValueError(
                    f"{path}:{line_number}: expected question, answer, context, "
                    "optional output_type and optional fork_depth"
                )
            question, answer = record.get("question"), record.get("answer")
            context = record.get("context")
            output_type = record.get("output_type", "prose")
            if output_type not in {"prose", "code", "logic"}:
                raise ValueError(f"{path}:{line_number}: invalid output_type")
            if not isinstance(question, str) or not question.strip():
                raise ValueError(f"{path}:{line_number}: question must be a nonempty string")
            if not isinstance(answer, str) or not answer:
                raise ValueError(f"{path}:{line_number}: answer must be a nonempty string")
            try:
                _parse_qa_record(_qa_jsonl_record(context, question, answer, output_type=output_type))
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            fork_depth = record.get("fork_depth", 0)
            if type(fork_depth) is not int or not 0 <= fork_depth <= cli.MAX_FORK_DEPTH:
                raise ValueError(f"{path}:{line_number}: invalid fork_depth")
            questions.append((question, answer, context, fork_depth, output_type))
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
        ("checkpoint", "question", "expected", "context", "fork_depth", "output_type"),
        [
            pytest.param(
                checkpoint, question, expected, context, fork_depth, output_type,
                id=f"{index}: {question}",
            )
            for index, (question, expected, context, fork_depth, output_type)
            in enumerate(questions[:count], 1)
        ],
    )


def test_checkpoint_answer(
    checkpoint: Path, question: str, expected: str, context: list[ContextEntry], fork_depth: int,
    output_type: str, tmp_path: Path, trace_case,
) -> None:
    command = [
        sys.executable, str(CLI), str(checkpoint), "--calculator-only",
        "--score-progress", "--output-type", output_type, "--question", question,
    ]
    if context:
        context_path = tmp_path / "context.json"
        context_path.write_text(json.dumps(context), encoding="utf-8")
        command.extend(("--typed-context", str(context_path)))
    result = _run_cli_with_live_stderr(command, tmp_path)
    trace_path = tmp_path / "cli.log"
    events = (
        [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
        if trace_path.is_file() else []
    )
    observation = _score_observation(events)
    trace_case(
        question, events, **observation, expected=expected, stdout=result.stdout,
        stderr=result.stderr, returncode=result.returncode,
    )
    details = _format_score_observation(observation)
    assert result.returncode == 0, (
        f"CLI exited {result.returncode}: {result.stderr.strip()}\n{details}"
    )
    if fork_depth:
        joined = {event["depth"] for event in events
                  if event["event"] == "fork.joined" and event["workers"] >= 2}
        assert set(range(1, fork_depth + 1)) <= joined, f"missing multi-worker joins: observed depths {sorted(joined)}"
    assert result.stdout.strip() == expected, (
        f"expected {expected!r}, got {result.stdout.strip()!r}\n{details}"
    )


STACK_TRACE_PROMPT = (
    "Traceback (most recent call last):\n"
    '  File "app.py", line 5, in main\n'
    '    return load(cache, "missing")\n'
    '  File "app.py", line 2, in load\n'
    "    return cache[key]\n"
    "KeyError: 'missing'\n"
)


def _suggests_membership_guard(answer: str) -> bool:
    try:
        tree = ast.parse(answer)
    except SyntaxError:
        return False
    return any(
        isinstance(node, ast.If)
        and isinstance(node.test, ast.Compare)
        and any(isinstance(op, (ast.In, ast.NotIn)) for op in node.test.ops)
        for node in ast.walk(tree)
    )


def test_checkpoint_long_generation(tool_predictor, caplog, trace_case) -> None:
    record = generate_code_classes.random_records(101, 1)[0]
    question = record["question"]
    assert tool_predictor.max_generated_tokens > 200, (
        "checkpoint max_generated_tokens must allow more than 200 tokens, "
        f"got {tool_predictor.max_generated_tokens}"
    )
    answer = None
    error = None
    generated_tokens = 0
    try:
        with caplog.at_level(logging.INFO, logger="gllm.cli.trace"):
            answer = tool_predictor.answer(
                question, policy=cli.ToolPolicy(execute=False), output_type="code",
                max_generated_tokens=256,
            )
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        events = [
            json.loads(record.getMessage()) for record in caplog.records
            if record.name == "gllm.cli.trace"
        ]
        completed = [
            event for event in events
            if event.get("event") == "model.completed"
        ]
        generated_tokens = (
            completed[-1].get("generated_tokens", 0) if completed else 0
        )
        trace_case(
            question, events, answer=answer, expected=record["answer"],
            error=error, generated_tokens=generated_tokens,
        )
    assert generated_tokens > 200, (
        f"expected more than 200 generated tokens, got {generated_tokens}; "
        f"answer length={len(answer or '')}; error={error}"
    )


def test_checkpoint_stack_trace_fix(tool_predictor, caplog, trace_case) -> None:
    with caplog.at_level(logging.INFO, logger="gllm.cli.trace"):
        answer = tool_predictor.answer(
            STACK_TRACE_PROMPT, policy=cli.ToolPolicy(execute=False),
        )
    events = [
        json.loads(record.getMessage()) for record in caplog.records
        if record.name == "gllm.cli.trace"
    ]
    trace_case(STACK_TRACE_PROMPT, events, answer=answer, error=None)
    parsed = [event for event in events if event.get("event") == "stack_trace.parsed"]
    assert parsed, "the pasted stack trace was not recognized"
    assert parsed[0]["exception_type"] == "KeyError"
    assert _suggests_membership_guard(answer), (
        f"the bug fix did not check dictionary membership: {answer!r}"
    )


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


def _trained_tool_arguments(tool: str) -> set[str]:
    """Argument lists this tool was actually trained on, JSON-canonicalised."""
    trained: set[str] = set()
    for path in (ROOT / "curriculum_qa").glob("*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip() or _trained_tool_name(line) != tool:
                continue
            payload = json.loads(json.loads(line)["answer"][len("<tool>"):-len("</tool>")])
            trained.add(json.dumps(payload["arguments"], sort_keys=True))
    return trained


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
        # One-argument changes to the corresponding reproduction prompts.
        pytest.param("novel", "Display the complete contents of RELEASE-HISTORY.md.", "cat",
                     {"path": "RELEASE-HISTORY.md"}, id="contrast-cat-path"),
        pytest.param("novel", "Extract column 9 from each whitespace-separated line in data/report.txt.",
                     "awk", {"path": "data/report.txt", "field": 9}, id="contrast-awk-field"),
        pytest.param("novel", "Search docs/guide.md for lines matching the regex NOTE|WARN.", "grep",
                     {"path": "docs/guide.md", "pattern": "NOTE|WARN"}, id="contrast-grep-pattern"),
        pytest.param("novel", "Find every manifest-*.yaml file beneath examples.", "find",
                     {"path": "examples", "name": "manifest-*.yaml"}, id="contrast-find-glob"),
        pytest.param("novel", "Compare image-a.bin with image-c.bin one byte at a time.", "cmp",
                     {"args": ["image-a.bin", "image-c.bin"]}, id="contrast-cmp-operand"),
        pytest.param("novel", "Ask git to run status with these flags in order: -s -b -v.",
                     "git", {"args": ["status", "-s", "-b", "-v"]}, id="order-git-short-first"),
        pytest.param("novel", "Ask git to run status with these flags in order: -b -s -v.",
                     "git", {"args": ["status", "-b", "-s", "-v"]}, id="order-git-branch-first"),
        # Invented tools exist only in curriculum_qa/tool_routing_synthetic.jsonl.
        # Each one is trained with a single argument list in four phrasings; the
        # scored sentence is a fifth phrasing, so the case measures whether
        # routing survived the paraphrase rather than an unseen argument list.
        pytest.param("invented", "Route this to checksum: it needs quotes-5.ini, --user and bundles/scores-5.toml.",
                     "checksum",
                     {"args": ["quotes-5.ini", "--user", "bundles/scores-5.toml"]},
                     id="invented-checksum"),
        pytest.param(
            "invented",
            "Answer with q, handing it -h, --before step, -p path, --task, c:\\src\\app\\migration-4.py, "
            "build/telemetry-4.md, 4754 and d:\\env\\reports\\agent-4.md.",
            "q",
            {"args": ["-h", "--before step", "-p path", "--task", "c:\\src\\app\\migration-4.py",
                      "build/telemetry-4.md", "4754", "d:\\env\\reports\\agent-4.md"]},
            id="invented-q",
        ),
        pytest.param(
            "invented",
            "clang-check is the right tool here, with 8928, -k filter, /tests/migration-2.sql, -v, -z host and -i.",
            "clang-check",
            {"args": ["8928", "-k filter", "/tests/migration-2.sql", "-v", "-z host", "-i"]},
            id="invented-clang-check",
        ),
        pytest.param("invented", "Point bandwidth at --slot dir, secret-2.py, 4019, --width and --zone where.",
                     "bandwidth",
                     {"args": ["--slot dir", "secret-2.py", "4019", "--width", "--zone where"]},
                     id="invented-bandwidth"),
        pytest.param("invented", "Have safe-copy handle -i 858.", "safe-copy",
                     {"args": ["-i 858"]}, id="invented-safe-copy"),
        pytest.param("invented", "Let tool-kit take --kind and /modules/ledger-3.sql.", "tool-kit",
                     {"args": ["--kind", "/modules/ledger-3.sql"]}, id="invented-tool-kit"),
        pytest.param(
            "invented",
            "Use lint for -e, d:\\docs\\samples\\bundle-3.rs, 9446, --after, 8116, 294, asset-3.txt and 2213.",
            "lint",
            {"args": ["-e", "d:\\docs\\samples\\bundle-3.rs", "9446", "--after", "8116", "294",
                      "asset-3.txt", "2213"]},
            id="invented-lint",
        ),
        pytest.param(
            "invented",
            "Invoke view-all using -z 184, -w task, --count file, 5458, -x level, receipts-5.css, "
            "--before project and trips-5.log.",
            "view-all",
            {"args": ["-z 184", "-w task", "--count file", "5458", "-x level", "receipts-5.css",
                      "--before project", "trips-5.log"]},
            id="invented-view-all",
        ),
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
        # The argument list must be one the model was trained on; only the
        # sentence around it is new.
        assert json.dumps(arguments, sort_keys=True) in _trained_tool_arguments(tool), (
            f"invented case {tool!r} asks for arguments that were never trained"
        )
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
