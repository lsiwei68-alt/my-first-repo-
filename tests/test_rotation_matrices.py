import math
import unittest

import numpy as np

from lessons.lesson_03_forward_kinematics.forward_kinematics import (
    forward_kinematics,
)
from lessons.lesson_06_rotation_matrices.rotation_matrices import (
    build_two_link_transform_chain,
    rotation_matrix,
    transform_direction,
    transform_point,
    translation_transform,
)


class RotationMatricesTest(unittest.TestCase):
    def test_ninety_degree_rotation(self) -> None:
        rotated = rotation_matrix(math.pi / 2) @ np.array([1.0, 0.0])
        np.testing.assert_allclose(rotated, [0.0, 1.0], atol=1e-12)

    def test_rotation_is_orthogonal_with_positive_determinant(self) -> None:
        rotation = rotation_matrix(0.73)
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(2), atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(rotation), 1.0)

    def test_transpose_reverses_rotation(self) -> None:
        vector = np.array([0.4, -1.2])
        rotation = rotation_matrix(-0.9)
        recovered = rotation.T @ (rotation @ vector)
        np.testing.assert_allclose(recovered, vector, atol=1e-12)

    def test_planar_rotations_compose_by_adding_angles(self) -> None:
        first = 0.7
        second = -0.2
        np.testing.assert_allclose(
            rotation_matrix(first) @ rotation_matrix(second),
            rotation_matrix(first + second),
            atol=1e-12,
        )

    def test_homogeneous_fk_matches_direct_fk(self) -> None:
        q1 = math.radians(45)
        q2 = math.radians(-60)
        chain = build_two_link_transform_chain(q1, q2)
        endpoint = transform_point(chain.world_from_end, np.zeros(2))
        direct = forward_kinematics(q1, q2)
        np.testing.assert_allclose(
            endpoint,
            [direct.end_effector.x, direct.end_effector.y],
            atol=1e-12,
        )

    def test_translation_affects_points_but_not_directions(self) -> None:
        transform = translation_transform(2.0, -3.0)
        np.testing.assert_allclose(
            transform_point(transform, np.array([1.0, 1.0])),
            [3.0, -2.0],
        )
        np.testing.assert_allclose(
            transform_direction(transform, np.array([1.0, 1.0])),
            [1.0, 1.0],
        )


if __name__ == "__main__":
    unittest.main()
