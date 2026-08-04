import math
import unittest

import numpy as np
from gymnasium.utils.env_checker import check_env

from lessons.lesson_12_gymnasium_env.pendulum_env import (
    TorquePendulumEnv,
    pd_expert_policy,
)


class GymnasiumEnvironmentTest(unittest.TestCase):
    def test_environment_passes_official_checker(self) -> None:
        check_env(TorquePendulumEnv(), skip_render_check=True)

    def test_reset_seed_is_reproducible(self) -> None:
        env = TorquePendulumEnv()
        first, _ = env.reset(seed=42)
        second, _ = env.reset(seed=42)
        np.testing.assert_array_equal(first, second)

    def test_action_is_clipped_and_scaled_to_torque(self) -> None:
        env = TorquePendulumEnv()
        env.reset(seed=1, options={"initial_position": 0.0, "initial_velocity": 0.0})
        _, _, _, _, info = env.step(np.array([2.0], dtype=np.float32))
        self.assertEqual(info["applied_torque"], env.maximum_torque)

    def test_time_limit_sets_truncated_not_terminated(self) -> None:
        env = TorquePendulumEnv(maximum_steps=2)
        env.reset(seed=1)
        _, _, terminated, truncated, _ = env.step(np.zeros(1, dtype=np.float32))
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        _, _, terminated, truncated, _ = env.step(np.zeros(1, dtype=np.float32))
        self.assertFalse(terminated)
        self.assertTrue(truncated)

    def test_one_policy_step_contains_decimated_physics_steps(self) -> None:
        env = TorquePendulumEnv(policy_dt=0.02, physics_dt=0.002)
        self.assertEqual(env.decimation, 10)
        env.reset(seed=1, options={"initial_position": 0.0, "initial_velocity": 0.0})
        env.step(np.array([1.0], dtype=np.float32))
        self.assertGreater(env.velocity, 0.0)

    def test_pd_gravity_baseline_reaches_target(self) -> None:
        env = TorquePendulumEnv()
        observation, _ = env.reset(
            seed=1,
            options={"initial_position": 0.0, "initial_velocity": 0.0},
        )
        terminated = truncated = False
        while not (terminated or truncated):
            action = pd_expert_policy(observation, env.maximum_torque)
            observation, _, terminated, truncated, _ = env.step(action)
        error = (env.target_position - env.position + math.pi) % (2 * math.pi) - math.pi
        self.assertLess(abs(error), math.radians(5.0))


if __name__ == "__main__":
    unittest.main()
