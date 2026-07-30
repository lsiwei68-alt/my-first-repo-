import math
import unittest

from lessons.lesson_03_forward_kinematics.forward_kinematics import (
    forward_kinematics,
    reachable_distance_bounds,
)


class ForwardKinematicsTest(unittest.TestCase):
    def test_straight_arm_points_right(self) -> None:
        pose = forward_kinematics(0.0, 0.0, link1=1.0, link2=0.8)
        self.assertAlmostEqual(pose.elbow.x, 1.0)
        self.assertAlmostEqual(pose.elbow.y, 0.0)
        self.assertAlmostEqual(pose.end_effector.x, 1.8)
        self.assertAlmostEqual(pose.end_effector.y, 0.0)

    def test_straight_arm_points_up(self) -> None:
        pose = forward_kinematics(math.pi / 2, 0.0, link1=1.0, link2=0.8)
        self.assertAlmostEqual(pose.end_effector.x, 0.0, places=7)
        self.assertAlmostEqual(pose.end_effector.y, 1.8)

    def test_second_joint_is_relative(self) -> None:
        pose = forward_kinematics(0.0, math.pi / 2, link1=1.0, link2=0.8)
        self.assertAlmostEqual(pose.elbow.x, 1.0)
        self.assertAlmostEqual(pose.elbow.y, 0.0)
        self.assertAlmostEqual(pose.end_effector.x, 1.0)
        self.assertAlmostEqual(pose.end_effector.y, 0.8)

    def test_reachable_distance_bounds(self) -> None:
        minimum, maximum = reachable_distance_bounds(1.0, 0.8)
        self.assertAlmostEqual(minimum, 0.2)
        self.assertAlmostEqual(maximum, 1.8)

    def test_invalid_link_length_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            forward_kinematics(0.0, 0.0, link1=0.0, link2=1.0)


if __name__ == "__main__":
    unittest.main()
