import unittest

from grpo_rewards import (
    BREVITY_SCALE,
    BREVITY_WEIGHT,
    REWARD_STRATEGIES,
    answer_reward,
)
import pytest

pytestmark = pytest.mark.smoke

SHORTEST = "prefer_correct_and_shortest_answer"
LONGEST = "prefer_correct_and_longest_answer"


def bonus(text: str, strategy: str) -> float:
    length = len(text.strip())
    if strategy == SHORTEST:
        return BREVITY_WEIGHT / (1.0 + length / BREVITY_SCALE)
    return BREVITY_WEIGHT * length / (length + BREVITY_SCALE)


class GrpoRewardTests(unittest.TestCase):
    def test_python_candidates_use_isolated_differential_execution(self) -> None:
        self.assertEqual(
            answer_reward("Write Python code.", "print(2)", "print(2)", "code", SHORTEST),
            pytest.approx(1.0 + bonus("print(2)", SHORTEST)),
        )
        self.assertEqual(
            answer_reward("Write Python code.", "print(1 + 1)", "print(2)", "code", SHORTEST),
            pytest.approx(0.75 + bonus("print(1 + 1)", SHORTEST)),
        )
        self.assertEqual(
            answer_reward("Write Python code.", "def broken(", "print(2)", "code", SHORTEST),
            pytest.approx(bonus("def broken(", SHORTEST)),
        )

    def test_cpp_candidates_use_isolated_differential_execution(self) -> None:
        expected = "#include <iostream>\nint main(){std::cout << 2;}"
        candidate = "#include <iostream>\nint main(){std::cout << 1 + 1;}"
        self.assertEqual(
            answer_reward("Write C++ code.", candidate, expected, "code", SHORTEST),
            pytest.approx(0.75 + bonus(candidate, SHORTEST)),
        )

    def test_non_code_candidates_require_exact_match(self) -> None:
        self.assertEqual(
            answer_reward("Question?", "Yes.", "Yes.", "prose", SHORTEST),
            pytest.approx(1.0 + bonus("Yes.", SHORTEST)),
        )
        self.assertEqual(
            answer_reward("Question?", "Maybe.", "Yes.", "prose", SHORTEST),
            pytest.approx(bonus("Maybe.", SHORTEST)),
        )

    def test_correctness_dominates_length(self) -> None:
        for strategy in REWARD_STRATEGIES:
            with self.subTest(strategy=strategy):
                long_exact = "Yes. " + "x" * 500
                self.assertGreater(
                    answer_reward("Question?", long_exact, long_exact, "prose", strategy),
                    answer_reward("Question?", "No.", long_exact, "prose", strategy),
                )
                expected = "print(2)"
                same_output = "print(1 + 1)\n#" + "x" * 500
                valid_wrong = "print(3)"
                self.assertGreater(
                    answer_reward("Write Python code.", same_output, expected, "code", strategy),
                    answer_reward("Write Python code.", valid_wrong, expected, "code", strategy),
                )

    def test_shorter_answers_preferred_within_a_tier(self) -> None:
        short = answer_reward("Question?", "Maybe.", "Yes.", "prose", SHORTEST)
        long = answer_reward("Question?", "Maybe. " + "x" * 500, "Yes.", "prose", SHORTEST)
        self.assertGreater(short, long)
        self.assertLess(long, 0.25)

    def test_longer_answers_preferred_within_a_tier(self) -> None:
        short = answer_reward("Question?", "Maybe.", "Yes.", "prose", LONGEST)
        long = answer_reward("Question?", "Maybe. " + "x" * 500, "Yes.", "prose", LONGEST)
        self.assertGreater(long, short)
        self.assertLess(long, 0.25)

    def test_tool_calls_get_structural_partial_credit(self) -> None:
        expected = '<tool>{"name":"calculate","arguments":{"expression":"0 + 0"}}</tool>'
        cases = (
            ('<tool>{"name":"calculate","arguments":{"expression":"0 + 0"}}</tool>', 1.0),
            ('<tool>{ "name": "calculate", "arguments": { "expression": "0 + 0" } }</tool>', 1.0),
            ('<tool>{"name":"calculate","arguments":{"expression":"0 + 1"}}</tool>', 0.75),
            ('<tool>{"name":"calculate","arguments":{"formula":"0 + 0"}}</tool>', 0.5),
            ('<tool>{"name":"cat","arguments":{"expression":"0 + 0"}}</tool>', 0.0),
            ('<tool>{"name":"calculate","arguments":</tool>', 0.0),
            ("0 + 0", 0.0),
        )
        for candidate, tier in cases:
            with self.subTest(candidate=candidate):
                self.assertEqual(
                    answer_reward("What is 0 + 0", candidate, expected, "code", SHORTEST),
                    pytest.approx(tier + bonus(candidate, SHORTEST)),
                )

    def test_tool_correctness_dominates_length(self) -> None:
        expected = '<tool>{"name":"calculate","arguments":{"expression":"0 + 0"}}</tool>'
        right_tool_long = (
            '<tool>{"name":"calculate","arguments":{"expression":"0 + '
            + "1" * 500
            + '"}}</tool>'
        )
        wrong_tool_short = '<tool>{"name":"cat","arguments":{"expression":"0 + 0"}}</tool>'
        for strategy in REWARD_STRATEGIES:
            with self.subTest(strategy=strategy):
                self.assertGreater(
                    answer_reward("What is 0 + 0", right_tool_long, expected, "code", strategy),
                    answer_reward("What is 0 + 0", wrong_tool_short, expected, "code", strategy),
                )

    def test_default_strategy_is_shortest(self) -> None:
        self.assertEqual(
            answer_reward("Question?", "Maybe.", "Yes.", "prose"),
            answer_reward("Question?", "Maybe.", "Yes.", "prose", SHORTEST),
        )

    def test_unknown_strategy_is_rejected(self) -> None:
        self.assertEqual(
            set(REWARD_STRATEGIES), {SHORTEST, LONGEST},
        )
        with self.assertRaises(ValueError):
            answer_reward("Question?", "Maybe.", "Yes.", "prose", "prefer_verbose_answers")


if __name__ == "__main__":
    unittest.main()
