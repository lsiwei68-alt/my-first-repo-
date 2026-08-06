import math
import tempfile
import unittest
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
import torch

from lessons.lesson_25_standard_pendulum.standard_pendulum import (
    build_model,
    decode_observation,
    describe_environment,
    manual_reward,
    run_episode,
)


class StandardPendulumTest(unittest.TestCase):
    def test_environment_spaces_and_time_limit(self) -> None:
        description = describe_environment()
        np.testing.assert_allclose(description.observation_low, [-1.0, -1.0, -8.0])
        np.testing.assert_allclose(description.observation_high, [1.0, 1.0, 8.0])
        np.testing.assert_allclose(description.action_low, [-2.0])
        np.testing.assert_allclose(description.action_high, [2.0])
        self.assertEqual(description.maximum_episode_steps, 200)
        self.assertAlmostEqual(description.physics_dt, 0.05)

    def test_decode_observation_uses_cos_then_sin(self) -> None:
        angle, velocity = decode_observation(
            np.array([0.0, 1.0, -0.7], dtype=np.float32)
        )
        self.assertAlmostEqual(angle, math.pi / 2)
        self.assertAlmostEqual(velocity, -0.7, places=6)

    def test_manual_reward_matches_known_cost(self) -> None:
        observation = np.array([0.0, 1.0, 2.0], dtype=np.float32)
        expected = -(math.pi**2 / 4 + 0.1 * 4.0 + 0.001 * 4.0)
        self.assertAlmostEqual(manual_reward(observation, 2.0), expected)

    def test_environment_reward_matches_manual_formula(self) -> None:
        env = gym.make("Pendulum-v1")
        env.reset(seed=3)
        env.unwrapped.state = np.array([0.7, -0.4])
        observation = env.unwrapped._get_obs().copy()
        _, reward, _, _, _ = env.step(np.array([1.2], dtype=np.float32))
        env.close()
        self.assertAlmostEqual(reward, manual_reward(observation, 1.2), places=6)

    def test_time_limit_truncates_without_termination(self) -> None:
        env = gym.make("Pendulum-v1")
        env.reset(seed=4)
        terminated = truncated = False
        for _ in range(200):
            _, _, terminated, truncated, _ = env.step(
                np.array([0.0], dtype=np.float32)
            )
        env.close()
        self.assertFalse(terminated)
        self.assertTrue(truncated)

    def test_sb3_smoke_training_and_checkpoint_reload(self) -> None:
        torch.set_num_threads(1)
        vector_env = __import__(
            "stable_baselines3.common.env_util",
            fromlist=["make_vec_env"],
        ).make_vec_env("Pendulum-v1", n_envs=2, seed=5)
        model = build_model(vector_env, seed=5, n_steps=32, n_epochs=1)
        model.learn(total_timesteps=64)
        episode = run_episode(model, seed=20)
        self.assertEqual(episode.observations.shape, (201, 3))
        self.assertEqual(episode.actions.shape, (200,))
        self.assertFalse(episode.terminated)
        self.assertTrue(episode.truncated)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.zip"
            model.save(str(path))
            loaded = PPO.load(str(path), device="cpu")
            observation = episode.observations[0]
            expected, _ = model.predict(observation, deterministic=True)
            actual, _ = loaded.predict(observation, deterministic=True)
        vector_env.close()
        np.testing.assert_allclose(actual, expected)

    def test_invalid_observation_shape_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            decode_observation(np.zeros(2))


if __name__ == "__main__":
    unittest.main()
