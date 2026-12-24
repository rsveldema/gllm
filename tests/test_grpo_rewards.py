import unittest

from grpo_rewards import answer_reward
import pytest

pytestmark = pytest.mark.smoke


class GrpoRewardTests(unittest.TestCase):
    def test_python_candidates_use_isolated_differential_execution(self) -> None:
        self.assertEqual(answer_reward("Write Python code.", "print(2)", "print(2)", "code"), 1.0)
        self.assertEqual(
            answer_reward("Write Python code.", "print(1 + 1)", "print(2)", "code"),
            0.75,
        )
        self.assertEqual(answer_reward("Write Python code.", "def broken(", "print(2)", "code"), 0.0)

    def test_cpp_candidates_use_isolated_differential_execution(self) -> None:
        expected = "#include <iostream>\nint main(){std::cout << 2;}"
        candidate = "#include <iostream>\nint main(){std::cout << 1 + 1;}"
        self.assertEqual(answer_reward("Write C++ code.", candidate, expected, "code"), 0.75)

    def test_non_code_candidates_require_exact_match(self) -> None:
        self.assertEqual(answer_reward("Question?", "Yes.", "Yes.", "prose"), 1.0)
        self.assertEqual(answer_reward("Question?", "Maybe.", "Yes.", "prose"), 0.0)


if __name__ == "__main__":
    unittest.main()
