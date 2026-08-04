import math
import unittest

import numpy as np

from lessons.lesson_07_jacobian.jacobian import planar_jacobian
from lessons.lesson_09_singularity.singularity import (
    analyze_configuration,
    pseudoinverse_result,
    velocity_ellipse,
)


class SingularityTest(unittest.TestCase):
    def test_straight_arm_jacobian_has_rank_one(self) -> None:
        jacobian = planar_jacobian(0.0, 0.0)
        self.assertEqual(np.linalg.matrix_rank(jacobian), 1)
        np.testing.assert_allclose(jacobian[0], [0.0, 0.0])

    def test_velocity_ellipse_collapses_to_vertical_line(self) -> None:
        ellipse = velocity_ellipse(planar_jacobian(0.0, 0.0))
        np.testing.assert_allclose(ellipse[:, 0], 0.0, atol=1e-12)
        self.assertGreater(np.ptp(ellipse[:, 1]), 0.0)

    def test_required_joint_speed_grows_near_singularity(self) -> None:
        desired = np.array([0.1, 0.0])
        at_ten_degrees = analyze_configuration(
            0.0,
            math.radians(10.0),
            desired,
        )
        at_one_degree = analyze_configuration(
            0.0,
            math.radians(1.0),
            desired,
        )
        self.assertGreater(
            at_one_degree.required_joint_speed,
            at_ten_degrees.required_joint_speed * 5.0,
        )

    def test_pseudoinverse_cannot_create_unavailable_velocity(self) -> None:
        jacobian = planar_jacobian(0.0, 0.0)
        desired = np.array([0.1, 0.0])
        _, achieved, residual = pseudoinverse_result(jacobian, desired)
        np.testing.assert_allclose(achieved, [0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(residual, desired, atol=1e-12)

    def test_pseudoinverse_achieves_available_tangent_velocity(self) -> None:
        jacobian = planar_jacobian(0.0, 0.0)
        desired = np.array([0.0, 0.1])
        _, achieved, residual = pseudoinverse_result(jacobian, desired)
        np.testing.assert_allclose(achieved, desired, atol=1e-12)
        np.testing.assert_allclose(residual, [0.0, 0.0], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
