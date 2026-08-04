import unittest

import numpy as np

from lessons.lesson_12_gymnasium_env.pendulum_env import (
    TorquePendulumEnv,
    pd_expert_policy,
)
from lessons.lesson_13_mdp_return.mdp_return import (
    discounted_reward_to_go,
    episode_return,
    run_episode,
    scan_first_step_rewards,
)


class MDPReturnTest(unittest.TestCase):
    def test_reward_to_go_matches_hand_calculation(self) -> None:
        rewards = np.array([1.0, 2.0, 3.0])
        np.testing.assert_allclose(
            discounted_reward_to_go(rewards, 0.5),
            [2.75, 3.5, 3.0],
        )

    def test_gamma_zero_keeps_only_current_reward(self) -> None:
        rewards = np.array([1.0, 2.0, 3.0])
        np.testing.assert_allclose(
            discounted_reward_to_go(rewards, 0.0),
            rewards,
        )

    def test_gamma_one_is_undiscounted_sum(self) -> None:
        rewards = np.array([1.0, 2.0, 3.0])
        np.testing.assert_allclose(
            discounted_reward_to_go(rewards, 1.0),
            [6.0, 5.0, 3.0],
        )

    def test_invalid_gamma_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            discounted_reward_to_go([1.0], 1.01)

    def test_immediate_reward_prefers_zero_over_expert_first_action(self) -> None:
        rewards = scan_first_step_rewards(np.array([0.0, 1.0]))
        self.assertGreater(rewards[0], rewards[1])

    def test_long_term_return_prefers_expert(self) -> None:
        env = TorquePendulumEnv()
        zero = run_episode(
            env,
            "zero",
            lambda observation: np.zeros(1, dtype=np.float32),
        )
        expert = run_episode(
            env,
            "expert",
            lambda observation: pd_expert_policy(
                observation,
                maximum_torque=env.maximum_torque,
            ),
        )
        self.assertGreater(episode_return(expert, 0.99), episode_return(zero, 0.99))


if __name__ == "__main__":
    unittest.main()
