import math
import unittest

import numpy as np

from lessons.lesson_07_jacobian.jacobian import (
    endpoint_velocity,
    finite_difference_jacobian,
    geometric_jacobian,
    planar_jacobian,
    simulate_endpoint_path,
)


class JacobianTest(unittest.TestCase):
    def test_analytical_matches_finite_difference(self) -> None:
        q1 = math.radians(45)
        q2 = math.radians(-60)
        analytical = planar_jacobian(q1, q2)
        numerical = finite_difference_jacobian(q1, q2)
        np.testing.assert_allclose(analytical, numerical, atol=1e-9)

    def test_analytical_matches_geometric_construction(self) -> None:
        q1 = 0.31
        q2 = -0.72
        np.testing.assert_allclose(
            planar_jacobian(q1, q2),
            geometric_jacobian(q1, q2),
            atol=1e-12,
        )

    def test_velocity_is_sum_of_column_contributions(self) -> None:
        jacobian = planar_jacobian(0.4, -0.5)
        joint_velocity = np.array([0.7, -0.2])
        expected = (
            jacobian[:, 0] * joint_velocity[0]
            + jacobian[:, 1] * joint_velocity[1]
        )
        np.testing.assert_allclose(
            endpoint_velocity(jacobian, joint_velocity),
            expected,
        )

    def test_jacobian_is_local_first_order_prediction(self) -> None:
        q1 = 0.4
        q2 = -0.5
        joint_velocity = np.array([0.2, -0.1])
        path = simulate_endpoint_path(
            q1,
            q2,
            joint_velocity,
            link1=1.0,
            link2=0.8,
            horizon=1e-4,
            samples=2,
        )
        np.testing.assert_allclose(
            path.actual[-1],
            path.linearized[-1],
            atol=1e-9,
        )

    def test_invalid_link_length_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            planar_jacobian(0.0, 0.0, link1=-1.0)


if __name__ == "__main__":
    unittest.main()
