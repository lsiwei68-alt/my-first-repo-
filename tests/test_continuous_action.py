import unittest

import numpy as np

from lessons.lesson_16_continuous_action.continuous_action import (
    lookup_scores,
    normal_density,
    train_continuous_policy,
)


class ContinuousActionTrainingTest(unittest.TestCase):
    def setUp(self) -> None:
        self.actions = np.linspace(-1.0, 1.0, 21)
        self.scores = 10.0 + self.actions

    def test_interpolation_clips_to_action_range(self) -> None:
        values = lookup_scores(
            np.array([-2.0, 0.25, 2.0]),
            self.actions,
            self.scores,
        )
        np.testing.assert_allclose(values, [9.0, 10.25, 11.0])

    def test_training_moves_mean_toward_higher_score_actions(self) -> None:
        history = train_continuous_policy(
            self.actions,
            self.scores,
            score_noise=0.0,
        )
        self.assertGreater(history.means[-1], 0.8)

    def test_training_improves_score_at_mean(self) -> None:
        history = train_continuous_policy(
            self.actions,
            self.scores,
            score_noise=0.0,
        )
        initial = lookup_scores(history.means[:1], self.actions, self.scores)[0]
        final = lookup_scores(history.means[-1:], self.actions, self.scores)[0]
        self.assertGreater(final, initial)

    def test_flat_scores_do_not_move_mean_without_noise(self) -> None:
        history = train_continuous_policy(
            self.actions,
            np.ones_like(self.actions),
            score_noise=0.0,
        )
        np.testing.assert_allclose(history.means, 0.0, atol=1e-12)

    def test_fixed_seed_is_reproducible(self) -> None:
        first = train_continuous_policy(self.actions, self.scores, seed=3)
        second = train_continuous_policy(self.actions, self.scores, seed=3)
        np.testing.assert_array_equal(first.means, second.means)

    def test_normal_density_peaks_at_mean(self) -> None:
        density = normal_density(np.array([-0.5, 0.0, 0.5]), 0.0, 0.3)
        self.assertGreater(density[1], density[0])
        self.assertGreater(density[1], density[2])

    def test_standard_deviation_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            train_continuous_policy(
                self.actions,
                self.scores,
                action_standard_deviation=0.0,
            )


if __name__ == "__main__":
    unittest.main()
