import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from lessons.lesson_20_policy_exploration.policy_exploration import (
    GaussianPolicy,
    collect_rollout,
    normal_log_probability,
    sample_same_observation,
    save_rollout_csv,
)


class PolicyExplorationTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)
        self.policy = GaussianPolicy(standard_deviation=0.35)
        self.observation = np.array(
            [0.0, 1.0, 0.0, math.sin(math.pi / 3), math.cos(math.pi / 3)],
            dtype=np.float32,
        )

    def test_untrained_policy_starts_with_zero_mean(self) -> None:
        output = self.policy(torch.from_numpy(self.observation).unsqueeze(0))
        self.assertEqual(tuple(output.shape), (1, 1))
        self.assertAlmostEqual(float(output.item()), 0.0)

    def test_same_seed_reproduces_sampled_actions(self) -> None:
        first = sample_same_observation(self.policy, self.observation, 8, seed=3)
        second = sample_same_observation(self.policy, self.observation, 8, seed=3)
        np.testing.assert_allclose(
            [item.raw_action for item in first],
            [item.raw_action for item in second],
        )

    def test_exploration_changes_actions_while_mean_stays_zero(self) -> None:
        choices = sample_same_observation(self.policy, self.observation, 20, seed=7)
        self.assertTrue(all(abs(item.mean) < 1e-8 for item in choices))
        self.assertGreater(np.std([item.raw_action for item in choices]), 0.1)

    def test_normal_log_probability_is_highest_at_mean(self) -> None:
        at_mean = normal_log_probability(0.2, mean=0.2, std=0.35)
        away = normal_log_probability(0.9, mean=0.2, std=0.35)
        self.assertGreater(at_mean, away)

    def test_rollout_shapes_align_transitions(self) -> None:
        rollout = collect_rollout(
            self.policy,
            name="test",
            explore=True,
            seed=7,
            maximum_steps=12,
        )
        self.assertEqual(rollout.observations.shape, (13, 5))
        self.assertEqual(rollout.applied_actions.shape, (12,))
        self.assertEqual(rollout.rewards.shape, (12,))
        self.assertTrue(np.all(np.abs(rollout.applied_actions) <= 1.0))

    def test_evaluation_uses_mean_without_random_sampling(self) -> None:
        rollout = collect_rollout(
            self.policy,
            name="evaluation",
            explore=False,
            seed=7,
            maximum_steps=10,
        )
        np.testing.assert_allclose(rollout.raw_actions, rollout.means)
        np.testing.assert_allclose(rollout.applied_actions, rollout.means)

    def test_saved_csv_has_one_row_per_transition(self) -> None:
        rollout = collect_rollout(
            self.policy,
            name="test",
            explore=True,
            seed=7,
            maximum_steps=5,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rollout.csv"
            save_rollout_csv(rollout, path)
            saved = np.loadtxt(path, delimiter=",", skiprows=1)
        self.assertEqual(saved.shape, (5, 11))

    def test_invalid_standard_deviation_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            GaussianPolicy(standard_deviation=0.0)


if __name__ == "__main__":
    unittest.main()
