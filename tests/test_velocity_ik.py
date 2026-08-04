import math
import unittest

import numpy as np

from lessons.lesson_07_jacobian.jacobian import planar_jacobian
from lessons.lesson_08_velocity_ik.velocity_ik import (
    SingularJacobianError,
    jacobian_determinant_formula,
    simulate_resolved_rate_control,
    solve_joint_velocity,
)


class VelocityIKTest(unittest.TestCase):
    def test_inverse_velocity_solution_reconstructs_desired_velocity(self) -> None:
        jacobian = planar_jacobian(math.radians(45), math.radians(-60))
        desired = np.array([-0.08, 0.12])
        joint_velocity = solve_joint_velocity(jacobian, desired)
        np.testing.assert_allclose(jacobian @ joint_velocity, desired, atol=1e-12)

    def test_determinant_formula_matches_matrix(self) -> None:
        q1 = math.radians(27)
        q2 = math.radians(-43)
        jacobian = planar_jacobian(q1, q2, link1=1.2, link2=0.7)
        self.assertAlmostEqual(
            np.linalg.det(jacobian),
            jacobian_determinant_formula(q2, link1=1.2, link2=0.7),
        )

    def test_straight_arm_is_rejected_as_singular(self) -> None:
        jacobian = planar_jacobian(0.0, 0.0)
        with self.assertRaises(SingularJacobianError):
            solve_joint_velocity(jacobian, np.array([0.0, 0.1]))

    def test_resolved_rate_tracks_a_straight_line(self) -> None:
        desired_velocity = np.array([-0.05, 0.08])
        history = simulate_resolved_rate_control(
            q1=math.radians(45),
            q2=math.radians(-60),
            desired_endpoint_velocity=desired_velocity,
            duration=0.5,
            dt=0.005,
        )
        final_error = history.desired_positions[-1] - history.actual_positions[-1]
        self.assertLess(np.linalg.norm(final_error), 1e-3)

    def test_invalid_determinant_threshold_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            solve_joint_velocity(
                np.eye(2),
                np.ones(2),
                determinant_threshold=0.0,
            )


if __name__ == "__main__":
    unittest.main()
