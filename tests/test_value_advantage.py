import unittest

import numpy as np

from lessons.lesson_14_value_advantage.value_advantage import (
    advantages,
    bootstrap_target,
    evaluate_first_action,
    state_value,
)


class ValueAdvantageTest(unittest.TestCase):
    def test_positive_first_action_has_higher_q_than_negative(self) -> None:
        negative = evaluate_first_action(-1.0)
        positive = evaluate_first_action(1.0)
        self.assertGreater(positive.q_value, negative.q_value)

    def test_state_value_is_probability_weighted_q(self) -> None:
        q_values = np.array([10.0, 20.0, 30.0])
        probabilities = np.array([0.2, 0.3, 0.5])
        self.assertAlmostEqual(state_value(q_values, probabilities), 23.0)

    def test_advantage_weighted_mean_is_zero(self) -> None:
        q_values = np.array([10.0, 20.0, 30.0])
        probabilities = np.array([0.2, 0.3, 0.5])
        value = state_value(q_values, probabilities)
        advantage_values = advantages(q_values, value)
        self.assertAlmostEqual(float(np.dot(probabilities, advantage_values)), 0.0)

    def test_better_than_average_action_has_positive_advantage(self) -> None:
        q_values = np.array([10.0, 20.0, 30.0])
        value = 23.0
        advantage_values = advantages(q_values, value)
        self.assertLess(advantage_values[0], 0.0)
        self.assertGreater(advantage_values[-1], 0.0)

    def test_invalid_probabilities_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            state_value(np.array([1.0, 2.0]), np.array([0.2, 0.2]))

    def test_bootstrap_uses_no_future_value_after_termination(self) -> None:
        self.assertAlmostEqual(bootstrap_target(1.0, 10.0, 0.9), 10.0)
        self.assertAlmostEqual(
            bootstrap_target(1.0, 10.0, 0.9, terminated=True),
            1.0,
        )


if __name__ == "__main__":
    unittest.main()
