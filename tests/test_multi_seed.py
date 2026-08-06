import unittest

import numpy as np

from lessons.lesson_26_multi_seed_evaluation.multi_seed import (
    train_multiple_seeds,
    validate_training_seeds,
)


class MultiSeedEvaluationTest(unittest.TestCase):
    def test_training_seeds_must_be_unique(self) -> None:
        with self.assertRaises(ValueError):
            validate_training_seeds([1, 1])

    def test_at_least_two_training_seeds_are_required(self) -> None:
        with self.assertRaises(ValueError):
            validate_training_seeds([1])

    def test_short_multi_seed_training_preserves_result_dimensions(self) -> None:
        result = train_multiple_seeds(
            training_seeds=[31, 32],
            total_timesteps=64,
            number_of_envs=2,
            n_steps=32,
            n_epochs=1,
            evaluation_episode_count=1,
        )
        self.assertEqual([run.training_seed for run in result.runs], [31, 32])
        self.assertEqual(result.final_means.shape, (2,))
        self.assertEqual(result.final_return_matrix.shape, (2, 10))
        self.assertEqual(result.evaluation_seeds, tuple(range(1_000, 1_010)))
        self.assertTrue(np.isfinite(result.mean_across_training_seeds))
        self.assertTrue(np.isfinite(result.std_across_training_seeds))
        self.assertIn(result.best_run, result.runs)
        self.assertIn(result.worst_run, result.runs)


if __name__ == "__main__":
    unittest.main()
