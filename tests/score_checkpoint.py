from __future__ import annotations

import ast
import json
import logging
import os
from pathlib import Path

import pytest
import torch

import cli
from train import ContextEntry, _parse_qa_record, _qa_jsonl_record

ROOT = Path(__file__).resolve().parents[1]
WIKIPEDIA_CURL_URL = (
    "https://en.wikipedia.org/w/api.php?action=query&generator=search"
    "&gsrsearch=photosynthesis&gsrlimit=1&prop=extracts&exintro=1"
    "&explaintext=1&redirects=1&format=json&formatversion=2"
)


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
                "question", "answer", "context", "fork_depth", "output_type", "epoch",
            }:
                raise ValueError(
                    f"{path}:{line_number}: expected question, answer, context, "
                    "optional output_type, fork_depth and epoch"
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
        ("question", "expected", "context", "fork_depth", "output_type"),
        [
            pytest.param(
                question, expected, context, fork_depth, output_type,
                id=f"{index}: {question}",
            )
            for index, (question, expected, context, fork_depth, output_type)
            in enumerate(questions[:count], 1)
        ],
    )


def _generation_cap(pytestconfig: pytest.Config) -> int | None:
    """Default generated-token cap for scoring, or None for the checkpoint value.

    Tests that pass their own max_generated_tokens (e.g. the long-generation
    test) keep their explicit limit; this cap applies everywhere else.
    """
    return pytestconfig.getoption("--max-generated-tokens")


def test_checkpoint_answer(
    predictor, question: str, expected: str, context: list[ContextEntry], fork_depth: int,
    output_type: str, caplog, trace_case, pytestconfig: pytest.Config,
) -> None:
    history = (
        _parse_qa_record(_qa_jsonl_record(context, question, ""))["context"]
        if context else None
    )
    answer = None
    error = None
    try:
        with caplog.at_level(logging.INFO, logger="gllm.cli.trace"):
            answer = predictor.answer(
                question,
                history=history,
                policy=cli.ToolPolicy(execute=True, calculator_only=True),
                output_type=output_type,
                max_generated_tokens=_generation_cap(pytestconfig),
            )
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        events = [
            json.loads(record.getMessage()) for record in caplog.records
            if record.name == "gllm.cli.trace"
        ]
        observation = _score_observation(events)
        trace_case(
            question, events, **observation, expected=expected, answer=answer, error=error,
        )
    details = _format_score_observation(observation)
    assert error is None, f"answering failed: {error}\n{details}"
    if fork_depth:
        joined = {event["depth"] for event in events
                  if event["event"] == "fork.joined" and event["workers"] >= 2}
        assert set(range(1, fork_depth + 1)) <= joined, f"missing multi-worker joins: observed depths {sorted(joined)}"
    assert answer is not None and answer.strip() == expected, (
        f"expected {expected!r}, got {answer!r}\n{details}"
    )


def test_checkpoint_multiple_answers(predictor, caplog, trace_case, pytestconfig: pytest.Config) -> None:
    question = "What is 34 + 56?"
    requested = max(2, getattr(predictor, "num_alternatives", 2))
    beam_width = max(requested, getattr(predictor, "beam_width", requested))
    answers: list[str] = []
    error = None
    try:
        with caplog.at_level(logging.INFO, logger="gllm.cli.trace"):
            answers = predictor.alternatives(
                question,
                policy=cli.ToolPolicy(execute=True, calculator_only=True),
                output_type="prose",
                max_generated_tokens=_generation_cap(pytestconfig),
                num_alternatives=requested,
                beam_width=beam_width,
            )
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        events = [
            json.loads(record.getMessage()) for record in caplog.records
            if record.name == "gllm.cli.trace"
        ]
        trace_case(
            question, events,
            answer=answers[0] if answers else None,
            answers=answers,
            expected="multiple distinct answers",
            error=error,
        )
    assert error is None, f"requesting {requested} answers failed: {error}; got {answers!r}"
    assert len(answers) > 1, (
        f"requested {requested} answers, but the model produced only {answers!r}"
    )
    assert len(set(answers)) == len(answers), f"answers must be distinct: {answers!r}"
    assert all(answer.strip() for answer in answers), f"empty answer in {answers!r}"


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


def test_checkpoint_long_generation(predictor, caplog, trace_case) -> None:
    question, expected, _context, _fork_depth, output_type = load_questions(
        ROOT / "tests" / "score_long_generation.jsonl"
    )[0]
    assert output_type == "code"
    assert predictor.max_generated_tokens > 200, (
        "checkpoint max_generated_tokens must allow more than 200 tokens, "
        f"got {predictor.max_generated_tokens}"
    )
    answer = None
    error = None
    generated_tokens = 0
    try:
        with caplog.at_level(logging.INFO, logger="gllm.cli.trace"):
            answer = predictor.answer(
                question, policy=cli.ToolPolicy(execute=False), output_type=output_type,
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
            question, events, answer=answer, expected=expected,
            error=error, generated_tokens=generated_tokens,
        )
    assert generated_tokens > 200, (
        f"expected more than 200 generated tokens, got {generated_tokens}; "
        f"answer length={len(answer or '')}; error={error}"
    )


def test_checkpoint_stack_trace_fix(predictor, caplog, trace_case, pytestconfig: pytest.Config) -> None:
    with caplog.at_level(logging.INFO, logger="gllm.cli.trace"):
        answer = predictor.answer(
            STACK_TRACE_PROMPT, policy=cli.ToolPolicy(execute=False),
            max_generated_tokens=_generation_cap(pytestconfig),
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
    # Under xdist each worker writes its own part file; the controller merges
    # them into the configured path at session end (see tests/conftest.py).
    worker = os.environ.get("PYTEST_XDIST_WORKER")
    if worker is not None:
        path = path.with_name(f"{path.name}.{worker}")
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
def predictor(pytestconfig: pytest.Config):
    checkpoint = ROOT / pytestconfig.getoption("--checkpoint")
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(pytestconfig.getoption("--threads"))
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
        pytest.param(
            "novel",
            "Use Wikipedia to look up photosynthesis and report the leading article's title.",
            "curl",
            {"args": ["--fail", "--silent", "--show-error", WIKIPEDIA_CURL_URL]},
            id="novel-wikipedia",
        ),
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
        # Invented tools come from the routing generator's training anchors.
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
    predictor, provenance, question, tool, arguments, caplog, trace_case,
    pytestconfig: pytest.Config,
) -> None:
    # Scoring compares only the fixed question's requested tool call. The
    # policy never executes anything, so the request comes back as answer text.
    # Reproduction cases may overlap training; dataset tests own leakage checks.
    # Tool-call behavior is trained under output_type "code" (every tool-call
    # training record uses it), so the request must be scored under the same
    # condition; under the default "prose" the model answers directly instead.
    answer = None
    error = None
    try:
        with caplog.at_level(logging.INFO, logger="gllm.cli.trace"):
            answer = predictor.answer(
                question, policy=cli.ToolPolicy(execute=False), output_type="code",
                max_generated_tokens=_generation_cap(pytestconfig),
            )
    except Exception as exc:
        # Generation failures (e.g. an unparseable completion) are wrong
        # answers, not scorer crashes: report them as clean assertion
        # failures like test_checkpoint_answer does, instead of re-raising.
        error = f"{type(exc).__name__}: {exc}"
    finally:
        events = [
            json.loads(record.getMessage()) for record in caplog.records
            if record.name == "gllm.cli.trace"
        ]
        trace_case(question, events, answer=answer, error=error, provenance=provenance)
    assert error is None, f"answering failed: {error}"
    request = _requested_tool(answer)
    assert request is not None, f"Model returned text without a tool call: {answer!r}"
    assert request == (tool, arguments)
