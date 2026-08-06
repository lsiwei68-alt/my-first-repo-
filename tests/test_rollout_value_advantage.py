import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from lessons.lesson_20_policy_exploration.policy_exploration import (
    GaussianPolicy,
    collect_rollout,
    save_rollout_csv,
)
from lessons.lesson_21_rollout_value_advantage.rollout_value_advantage import (
    ValueDataset,
    build_value_dataset,
    critic_inputs,
    discounted_returns,
    load_rollout_csv,
    predict_values,
    selected_steps,
    train_value_network,
)


class RolloutValueAdvantageTest(unittest.TestCase):
    def test_discounted_returns_match_hand_calculation(self) -> None:
        rewards = np.array([0.1, 0.2, 0.3])
        actual = discounted_returns(rewards, gamma=0.99)
        expected = np.array([0.1 + 0.99 * (0.2 + 0.99 * 0.3), 0.2 + 0.99 * 0.3, 0.3])
        np.testing.assert_allclose(actual, expected)

    def test_gamma_zero_keeps_each_immediate_reward(self) -> None:
        rewards = np.array([1.0, 2.0, 3.0])
        np.testing.assert_allclose(discounted_returns(rewards, 0.0), rewards)

    def test_invalid_gamma_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            discounted_returns(np.array([1.0]), 1.01)

    def test_csv_round_trip_preserves_transition_fields(self) -> None:
        torch.manual_seed(7)
        policy = GaussianPolicy()
        rollout = collect_rollout(
            policy,
            name="test",
            explore=True,
            seed=7,
            maximum_steps=5,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rollout.csv"
            save_rollout_csv(rollout, path)
            loaded = load_rollout_csv(path)
        self.assertEqual(loaded.observations.shape, (5, 5))
        np.testing.assert_allclose(loaded.actions, rollout.applied_actions, atol=1e-6)
        np.testing.assert_allclose(loaded.rewards, rollout.rewards, atol=1e-6)

    def test_value_dataset_contains_state_and_remaining_time_not_actions(self) -> None:
        torch.manual_seed(7)
        dataset = build_value_dataset(
            GaussianPolicy(),
            rollout_count=3,
            maximum_steps=6,
        )
        self.assertEqual(dataset.critic_inputs.shape, (18, 6))
        self.assertEqual(dataset.returns.shape, (18,))

    def test_critic_input_counts_down_remaining_fraction(self) -> None:
        observations = np.zeros((4, 5), dtype=np.float32)
        inputs = critic_inputs(observations)
        np.testing.assert_allclose(inputs[:, -1], [1.0, 0.75, 0.5, 0.25])

    def test_value_training_reduces_training_rmse(self) -> None:
        generator = np.random.default_rng(4)
        observations = generator.normal(size=(256, 5)).astype(np.float32)
        returns = (2.0 * observations[:, 0] - observations[:, 2] + 0.5).astype(np.float32)
        result = train_value_network(
            ValueDataset(critic_inputs(observations), returns),
            epochs=120,
            seed=5,
        )
        self.assertLess(result.rmse_history[-1], result.rmse_history[0] * 0.2)
        predictions = predict_values(result, observations)
        self.assertEqual(predictions.shape, (256,))

    def test_selected_steps_are_one_second_apart(self) -> None:
        self.assertEqual(selected_steps(200, 0.02), [0, 50, 100, 150])


if __name__ == "__main__":
    unittest.main()
