import math
import unittest

import numpy as np

from lessons.lesson_17_linear_policy.linear_policy import (
    build_expert_dataset,
    expert_action,
    linear_action,
    split_dataset,
    train_linear_policy,
)


class LinearPolicyTest(unittest.TestCase):
    def test_expert_uses_positive_action_to_hold_target(self) -> None:
        action = expert_action(math.radians(60.0), 0.0)
        self.assertGreater(action, 0.0)

    def test_positive_velocity_reduces_expert_action(self) -> None:
        stationary = expert_action(math.radians(60.0), 0.0)
        moving_positive = expert_action(math.radians(60.0), 1.0)
        self.assertLess(moving_positive, stationary)

    def test_linear_action_clips_to_environment_range(self) -> None:
        weights = np.array([2.0, 0.0, 0.0])
        self.assertEqual(linear_action(1.0, 0.0, weights), 1.0)
        self.assertEqual(linear_action(-1.0, 0.0, weights), -1.0)

    def test_training_learns_feedback_signs_and_low_error(self) -> None:
        dataset = build_expert_dataset()
        train_x, train_y, validation_x, validation_y = split_dataset(dataset)
        result = train_linear_policy(train_x, train_y, validation_x, validation_y)
        self.assertGreater(result.weights[0], 0.0)
        self.assertLess(result.weights[1], 0.0)
        self.assertLess(result.validation_loss, 0.03)

    def test_training_loss_decreases(self) -> None:
        dataset = build_expert_dataset()
        train_x, train_y, validation_x, validation_y = split_dataset(dataset)
        result = train_linear_policy(train_x, train_y, validation_x, validation_y)
        self.assertLess(result.losses[-1], result.losses[0] * 0.2)

    def test_invalid_weight_shape_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            linear_action(0.0, 0.0, np.zeros(2))


if __name__ == "__main__":
    unittest.main()
