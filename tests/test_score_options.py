"""Tests for the scorer's --max-generated-tokens option plumbing."""

from unittest.mock import MagicMock

import pytest

import tests.score_checkpoint as scorer

pytestmark = pytest.mark.smoke


class _FakeConfig:
    def __init__(self, value):
        self.value = value

    def getoption(self, name):
        assert name == "--max-generated-tokens"
        return self.value


def test_generation_cap_reads_the_option() -> None:
    assert scorer._generation_cap(_FakeConfig(64)) == 64
    assert scorer._generation_cap(_FakeConfig(None)) is None


def _call_answer_test(cap) -> MagicMock:
    predictor = MagicMock()
    predictor.answer.return_value = "expected answer"
    caplog = MagicMock()
    caplog.records = []
    scorer.test_checkpoint_answer(
        predictor, "q?", "expected answer", [], 0, "prose",
        caplog, MagicMock(), _FakeConfig(cap),
    )
    return predictor


def test_answer_test_forwards_the_cap() -> None:
    predictor = _call_answer_test(64)
    assert predictor.answer.call_args.kwargs["max_generated_tokens"] == 64


def test_answer_test_defaults_to_the_checkpoint_limit() -> None:
    predictor = _call_answer_test(None)
    assert predictor.answer.call_args.kwargs["max_generated_tokens"] is None
