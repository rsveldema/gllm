import sys

from tests.score_checkpoint import (
    _format_score_observation,
    _run_cli_with_live_stderr,
    _score_observation,
)


def test_score_observation_reports_model_completion_and_failed_tool() -> None:
    events = [
        {"event": "model.completed", "completion": "<tool>bad expression</tool>"},
        {
            "event": "tool.sent",
            "name": "calculate",
            "arguments": {"expression": "len([1, 2]"},
        },
        {
            "event": "tool.received",
            "name": "calculate",
            "error": "calculate requires a valid arithmetic expression",
        },
    ]

    observation = _score_observation(events)

    assert observation == {
        "model_completion": "<tool>bad expression</tool>",
        "tools": [{
            "name": "calculate",
            "arguments": {"expression": "len([1, 2]"},
            "error": "calculate requires a valid arithmetic expression",
        }],
    }
    formatted = _format_score_observation(observation)
    assert "<tool>bad expression</tool>" in formatted
    assert '"expression": "len([1, 2]"' in formatted
    assert "calculate requires a valid arithmetic expression" in formatted


def test_scored_cli_relays_progress_stderr_live(tmp_path, capsys) -> None:
    result = _run_cli_with_live_stderr([
        sys.executable,
        "-c",
        "import sys; print('[score] 1/6 starting', file=sys.stderr); print('answer')",
    ], tmp_path)

    assert result.returncode == 0
    assert result.stdout == "answer\n"
    assert result.stderr == "[score] 1/6 starting\n"
    assert capsys.readouterr().err == "[score] 1/6 starting\n"
