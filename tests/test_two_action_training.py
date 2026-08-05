import unittest

import numpy as np

from lessons.lesson_15_two_action_training.two_action_training import (
    sigmoid,
    train_two_action_policy,
)


class TwoActionTrainingTest(unittest.TestCase):
    def test_sigmoid_starts_at_half(self) -> None:
        self.assertEqual(sigmoid(0.0), 0.5)

    def test_training_increases_probability_of_better_action(self) -> None:
        history = train_two_action_policy(69.6, 71.36, score_noise=0.0)
        self.assertGreater(history.probabilities[-1], history.probabilities[0])
        self.assertGreater(history.probabilities[-1], 0.9)

    def test_equal_scores_leave_probability_unchanged_without_noise(self) -> None:
        history = train_two_action_policy(70.0, 70.0, score_noise=0.0)
        np.testing.assert_allclose(history.probabilities, 0.5, atol=1e-12)

    def test_probabilities_stay_valid(self) -> None:
        history = train_two_action_policy(0.0, 10.0, iterations=50)
        self.assertTrue(np.all(history.probabilities > 0.0))
        self.assertTrue(np.all(history.probabilities < 1.0))

    def test_fixed_seed_is_reproducible(self) -> None:
        first = train_two_action_policy(69.6, 71.36, seed=11)
        second = train_two_action_policy(69.6, 71.36, seed=11)
        np.testing.assert_array_equal(first.probabilities, second.probabilities)
        np.testing.assert_array_equal(first.mean_scores, second.mean_scores)

    def test_invalid_training_size_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            train_two_action_policy(1.0, 2.0, iterations=0)


if __name__ == "__main__":
    unittest.main()
