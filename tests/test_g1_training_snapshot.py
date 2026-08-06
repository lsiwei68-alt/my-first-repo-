import re
import unittest
from pathlib import Path

from lessons.lesson_28_isaaclab_g1_training.analyze_training import parse_training_log

SNAPSHOT = (
    Path(__file__).parents[1]
    / "lessons"
    / "lesson_28_isaaclab_g1_training"
    / "upstream_snapshot"
)


class G1TrainingSnapshotTest(unittest.TestCase):
    def test_rsl_training_log_parser_extracts_one_iteration(self) -> None:
        points = parse_training_log(
            """
            Learning iteration 12/1500
            Computation: 93210 steps/s (collection: 1.0s, learning 0.1s)
            Mean reward: 4.25
            Mean episode length: 321.5
            Metrics/base_velocity/error_vel_xy: 0.123
            Metrics/base_velocity/error_vel_yaw: 0.456
            Episode_Termination/base_contact: 0.078
            Total timesteps: 1277952
            """
        )
        self.assertEqual(len(points), 1)
        self.assertEqual(points[0].iteration, 12)
        self.assertEqual(points[0].total_timesteps, 1_277_952)
        self.assertEqual(points[0].computation_steps_per_second, 93_210)
        self.assertAlmostEqual(points[0].mean_reward, 4.25)
        self.assertAlmostEqual(points[0].base_contact_rate, 0.078)

    def test_flat_task_and_play_task_are_registered(self) -> None:
        registration = (SNAPSHOT / "g1" / "__init__.py").read_text()
        self.assertIn('id="Isaac-Velocity-Flat-G1-v0"', registration)
        self.assertIn('id="Isaac-Velocity-Flat-G1-Play-v0"', registration)

    def test_action_is_scaled_joint_position_with_default_offset(self) -> None:
        environment = (SNAPSHOT / "velocity_env_cfg.py").read_text()
        self.assertRegex(
            environment,
            re.compile(
                r"JointPositionActionCfg\(asset_name=\"robot\", joint_names=\[\"\.\*\"\],"
                r" scale=0\.5, use_default_offset=True\)"
            ),
        )
        self.assertIn("self.decimation = 4", environment)
        self.assertIn("self.sim.dt = 0.005", environment)

    def test_flat_ppo_rollout_and_network_configuration(self) -> None:
        agent = (SNAPSHOT / "g1" / "agents" / "rsl_rl_ppo_cfg.py").read_text()
        self.assertIn("num_steps_per_env = 24", agent)
        self.assertIn("self.max_iterations = 1500", agent)
        self.assertIn("self.policy.actor_hidden_dims = [256, 128, 128]", agent)
        self.assertIn("self.policy.critic_hidden_dims = [256, 128, 128]", agent)
        self.assertIn("clip_param=0.2", agent)
        self.assertIn("gamma=0.99", agent)
        self.assertIn("lam=0.95", agent)

    def test_g1_uses_minimal_asset_and_termination_penalty(self) -> None:
        environment = (SNAPSHOT / "g1" / "rough_env_cfg.py").read_text()
        self.assertIn("G1_MINIMAL_CFG", environment)
        self.assertIn("termination_penalty", environment)
        self.assertIn("weight=-200.0", environment)
        self.assertIn('body_names = "torso_link"', environment)


if __name__ == "__main__":
    unittest.main()
