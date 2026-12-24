from tests.score_checkpoint import (
    _format_score_observation,
    _score_observation,
)
import pytest

pytestmark = pytest.mark.smoke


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
