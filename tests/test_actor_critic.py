import unittest

import numpy as np
import torch

from lessons.lesson_20_policy_exploration.policy_exploration import GaussianPolicy
from lessons.lesson_22_actor_critic.actor_critic import (
    collect_training_batch,
    normal_log_probabilities,
    train_actor_critic,
)


class ActorCriticTest(unittest.TestCase):
    def test_training_batch_aligns_all_transitions(self) -> None:
        torch.manual_seed(22)
        batch = collect_training_batch(
            GaussianPolicy(),
            update=0,
            rollouts_per_update=3,
            gamma=0.99,
            maximum_steps=8,
        )
        self.assertEqual(batch.observations.shape, (24, 5))
        self.assertEqual(batch.critic_inputs.shape, (24, 6))
        self.assertEqual(batch.raw_actions.shape, (24,))
        self.assertEqual(batch.returns.shape, (24,))

    def test_log_probability_is_highest_at_mean(self) -> None:
        mean = torch.tensor([[0.2]])
        at_mean = normal_log_probabilities(torch.tensor([[0.2]]), mean, 0.35)
        away = normal_log_probabilities(torch.tensor([[0.9]]), mean, 0.35)
        self.assertGreater(float(at_mean.item()), float(away.item()))

    def test_positive_advantage_moves_mean_toward_sample(self) -> None:
        torch.manual_seed(3)
        actor = GaussianPolicy()
        optimizer = torch.optim.SGD(actor.parameters(), lr=0.05)
        observations = torch.tensor([[0.0, 1.0, 0.0, 0.866, 0.5]])
        sampled_action = torch.tensor([[0.5]])
        before = float(actor(observations).item())
        log_probability = normal_log_probabilities(
            sampled_action,
            actor(observations),
            actor.standard_deviation,
        )
        loss = -(log_probability * torch.tensor([[1.0]])).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        after = float(actor(observations).item())
        self.assertGreater(after, before)

    def test_short_training_changes_actor_and_improves_evaluation(self) -> None:
        result = train_actor_critic(
            updates=5,
            rollouts_per_update=8,
            critic_epochs=5,
            seed=22,
        )
        self.assertGreater(result.evaluation_returns[-1], result.evaluation_returns[0])
        self.assertGreater(abs(result.initial_action_means[-1]), 0.02)
        self.assertTrue(np.all(np.isfinite(result.actor_losses)))

    def test_invalid_training_configuration_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            train_actor_critic(updates=0)


if __name__ == "__main__":
    unittest.main()
