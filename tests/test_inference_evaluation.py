import math
import unittest

import numpy as np

from lessons.lesson_12_gymnasium_env.pendulum_env import pd_expert_policy
from lessons.lesson_18_neural_imitation.neural_imitation import PolicyNetwork
from lessons.lesson_19_inference_evaluation.inference_evaluation import (
    EvaluationRun,
    analyze_run,
    benchmark_inference,
    first_sustained_time,
    rms,
    run_evaluation,
    timed_function_policy,
)


class InferenceEvaluationTest(unittest.TestCase):
    def test_rms_matches_known_values(self) -> None:
        self.assertAlmostEqual(rms(np.array([3.0, 4.0])), math.sqrt(12.5))

    def test_sustained_time_requires_full_window(self) -> None:
        condition = np.array([False, True, True, False, True, True, True])
        self.assertEqual(first_sustained_time(condition, 0.1, 0.3), 0.4)

    def test_stable_wrong_pose_is_not_successful_settling(self) -> None:
        positions = np.full(51, math.radians(50.0))
        run = EvaluationRun(
            name="synthetic",
            target_degrees=60.0,
            initial_degrees=50.0,
            times=np.arange(51) * 0.02,
            positions=positions,
            velocities=np.zeros(51),
            actions=np.zeros(50),
            rewards=np.zeros(50),
            inference_microseconds=np.ones(50),
            policy_dt=0.02,
        )
        metrics = analyze_run(run)
        self.assertEqual(metrics.steady_time, 0.0)
        self.assertIsNone(metrics.settling_time)

    def test_expert_closed_loop_reaches_target(self) -> None:
        run = run_evaluation(
            "expert",
            timed_function_policy(pd_expert_policy),
            target_degrees=60.0,
            initial_degrees=-10.0,
        )
        metrics = analyze_run(run)
        self.assertLess(abs(metrics.final_error_degrees), 0.1)
        self.assertIsNotNone(metrics.settling_time)

    def test_random_model_inference_benchmark_is_finite(self) -> None:
        model = PolicyNetwork()
        observation = np.zeros(5, dtype=np.float32)
        elapsed = benchmark_inference(model, observation, repetitions=10)
        self.assertGreater(elapsed, 0.0)
        self.assertTrue(math.isfinite(elapsed))

    def test_empty_rms_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            rms(np.array([]))


if __name__ == "__main__":
    unittest.main()
