import unittest

import numpy as np

from lessons.lesson_23_ppo_clipping.ppo_clipping import (
    clipped_surrogate,
    normal_density,
    probability_ratio,
    sample_table,
    NEGATIVE_SAMPLE,
    POSITIVE_SAMPLE,
)


class PPOClippingTest(unittest.TestCase):
    def test_normal_density_peaks_at_mean(self) -> None:
        self.assertGreater(normal_density(0.2, 0.2, 0.35), normal_density(0.8, 0.2, 0.35))

    def test_unchanged_policy_has_ratio_one(self) -> None:
        ratio = probability_ratio(action=0.5, old_mean=0.1, new_mean=0.1)
        self.assertAlmostEqual(ratio, 1.0)

    def test_positive_advantage_is_capped_above_upper_ratio(self) -> None:
        self.assertAlmostEqual(clipped_surrogate(1.8, advantage=2.0), 2.4)
        self.assertAlmostEqual(clipped_surrogate(1.1, advantage=2.0), 2.2)

    def test_negative_advantage_is_capped_below_lower_ratio(self) -> None:
        self.assertAlmostEqual(clipped_surrogate(0.3, advantage=-2.0), -1.6)
        self.assertAlmostEqual(clipped_surrogate(0.9, advantage=-2.0), -1.8)

    def test_clipping_does_not_hide_wrong_direction(self) -> None:
        self.assertAlmostEqual(clipped_surrogate(0.5, advantage=2.0), 1.0)
        self.assertAlmostEqual(clipped_surrogate(1.5, advantage=-2.0), -3.0)

    def test_small_mean_change_crosses_positive_sample_upper_bound(self) -> None:
        ratio = probability_ratio(POSITIVE_SAMPLE.action, 0.0, 0.05)
        self.assertGreater(ratio, 1.2)
        self.assertLess(ratio, 1.3)

    def test_table_contains_every_sample_and_candidate(self) -> None:
        rows = sample_table((POSITIVE_SAMPLE, NEGATIVE_SAMPLE), (0.0, 0.05, 0.3))
        self.assertEqual(len(rows), 6)
        self.assertTrue(np.all(np.isfinite([row[2] for row in rows])))

    def test_invalid_clip_epsilon_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            clipped_surrogate(1.0, 1.0, clip_epsilon=0.0)


if __name__ == "__main__":
    unittest.main()
