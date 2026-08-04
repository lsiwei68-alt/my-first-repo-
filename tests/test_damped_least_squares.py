import math
import unittest

import numpy as np

from lessons.lesson_07_jacobian.jacobian import planar_jacobian
from lessons.lesson_10_damped_least_squares.damped_least_squares import (
    damped_singular_gain,
    solve_damped_least_squares,
    solve_pseudoinverse,
)


class DampedLeastSquaresTest(unittest.TestCase):
    def test_damping_must_be_positive(self) -> None:
        jacobian = np.eye(2)
        desired = np.array([0.1, 0.0])
        with self.assertRaises(ValueError):
            solve_damped_least_squares(jacobian, desired, 0.0)

    def test_small_damping_is_close_to_inverse_away_from_singularity(self) -> None:
        jacobian = planar_jacobian(math.radians(30), math.radians(60))
        desired = np.array([0.1, -0.05])
        pseudoinverse = solve_pseudoinverse(jacobian, desired)
        damped = solve_damped_least_squares(jacobian, desired, 1e-4)
        np.testing.assert_allclose(
            damped.joint_velocity,
            pseudoinverse.joint_velocity,
            rtol=1e-6,
            atol=1e-8,
        )

    def test_damping_trades_tracking_error_for_lower_joint_speed(self) -> None:
        jacobian = planar_jacobian(0.0, math.radians(1.0))
        desired = np.array([0.1, 0.0])
        pseudoinverse = solve_pseudoinverse(jacobian, desired)
        damped = solve_damped_least_squares(jacobian, desired, 0.05)
        self.assertLess(damped.joint_speed, pseudoinverse.joint_speed)
        self.assertGreater(damped.residual_norm, pseudoinverse.residual_norm)

    def test_dls_cannot_create_a_lost_direction(self) -> None:
        jacobian = planar_jacobian(0.0, 0.0)
        desired = np.array([0.1, 0.0])
        damped = solve_damped_least_squares(jacobian, desired, 0.05)
        np.testing.assert_allclose(damped.achieved_velocity, [0.0, 0.0])
        np.testing.assert_allclose(damped.residual, desired)

    def test_damped_gain_returns_to_zero_for_lost_direction(self) -> None:
        singular_values = np.array([0.0, 0.01, 1.0])
        gains = damped_singular_gain(singular_values, 0.05)
        self.assertEqual(gains[0], 0.0)
        self.assertTrue(np.all(np.isfinite(gains)))
        self.assertGreater(gains[1], 0.0)


if __name__ == "__main__":
    unittest.main()
