import unittest

import numpy as np
import torch

from lessons.lesson_20_policy_exploration.policy_exploration import GaussianPolicy
from lessons.lesson_21_rollout_value_advantage.rollout_value_advantage import ValueNetwork
from lessons.lesson_24_minimal_ppo.minimal_ppo import (
    active_clip_mask,
    collect_ppo_batch,
    normalized_advantages,
    ppo_actor_objective,
    train_minimal_ppo,
)


class MinimalPPOTest(unittest.TestCase):
    def test_collected_batch_aligns_old_policy_fields(self) -> None:
        torch.manual_seed(24)
        actor = GaussianPolicy()
        batch = collect_ppo_batch(
            actor,
            update=0,
            rollouts_per_update=3,
            gamma=0.99,
            maximum_steps=8,
        )
        self.assertEqual(batch.observations.shape, (24, 5))
        self.assertEqual(batch.critic_inputs.shape, (24, 6))
        self.assertEqual(batch.raw_actions.shape, (24,))
        self.assertEqual(batch.old_log_probabilities.shape, (24,))
        self.assertEqual(batch.returns.shape, (24,))

    def test_old_log_probabilities_match_actor_before_update(self) -> None:
        torch.manual_seed(24)
        actor = GaussianPolicy()
        batch = collect_ppo_batch(actor, 0, 2, 0.99, maximum_steps=6)
        with torch.no_grad():
            means = actor(torch.from_numpy(batch.observations)).squeeze(1)
            expected = torch.distributions.Normal(
                means,
                actor.standard_deviation,
            ).log_prob(torch.from_numpy(batch.raw_actions))
        np.testing.assert_allclose(
            expected.numpy(),
            batch.old_log_probabilities,
            atol=1e-6,
        )

    def test_unchanged_actor_produces_ratio_one(self) -> None:
        new = torch.tensor([[0.2], [-0.4]])
        old = new.clone()
        advantages = torch.tensor([[1.0], [-1.0]])
        _, ratios = ppo_actor_objective(new, old, advantages, 0.2)
        torch.testing.assert_close(ratios, torch.ones_like(ratios))

    def test_objective_clips_only_favorable_excess(self) -> None:
        ratios = torch.tensor([[1.5], [0.5], [0.5], [1.5]])
        new = torch.log(ratios)
        old = torch.zeros_like(new)
        advantages = torch.tensor([[1.0], [1.0], [-1.0], [-1.0]])
        objective, actual_ratios = ppo_actor_objective(new, old, advantages, 0.2)
        torch.testing.assert_close(
            objective,
            torch.tensor([[1.2], [0.5], [-0.8], [-1.5]]),
        )
        mask = active_clip_mask(actual_ratios, advantages, 0.2)
        torch.testing.assert_close(
            mask,
            torch.tensor([[True], [False], [True], [False]]),
        )

    def test_advantages_are_normalized(self) -> None:
        torch.manual_seed(4)
        critic = ValueNetwork()
        inputs = torch.randn(20, 6)
        returns = torch.linspace(-2.0, 3.0, 20).unsqueeze(1)
        advantages = normalized_advantages(critic, inputs, returns)
        self.assertAlmostEqual(float(advantages.mean()), 0.0, places=5)
        self.assertAlmostEqual(float(advantages.std()), 1.0, places=5)

    def test_short_ppo_training_reuses_batch_and_improves(self) -> None:
        result = train_minimal_ppo(
            updates=4,
            rollouts_per_update=8,
            ppo_epochs=3,
            mini_batch_size=200,
            seed=24,
        )
        self.assertGreater(result.evaluation_returns[-1], result.evaluation_returns[0])
        self.assertEqual(result.first_batch_example_ratios.shape, (4,))
        self.assertAlmostEqual(result.first_batch_example_ratios[0], 1.0, places=5)
        self.assertTrue(np.all(np.isfinite(result.approximate_kls)))

    def test_invalid_configuration_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            train_minimal_ppo(updates=0)


if __name__ == "__main__":
    unittest.main()
