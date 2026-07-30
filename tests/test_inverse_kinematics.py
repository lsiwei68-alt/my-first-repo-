import math
import unittest

from lessons.lesson_03_forward_kinematics.forward_kinematics import (
    Point,
    forward_kinematics,
)
from lessons.lesson_04_inverse_kinematics.inverse_kinematics import (
    JointConfiguration,
    angular_difference,
    choose_nearest_solution,
    inverse_kinematics,
)


class InverseKinematicsTest(unittest.TestCase):
    def test_both_solutions_reach_the_target(self) -> None:
        target = Point(0.8, 1.0)
        solutions = inverse_kinematics(target)
        self.assertEqual(len(solutions), 2)

        for solution in solutions:
            pose = forward_kinematics(
                solution.joints.q1,
                solution.joints.q2,
            )
            self.assertAlmostEqual(pose.end_effector.x, target.x)
            self.assertAlmostEqual(pose.end_effector.y, target.y)

    def test_nearest_solution_depends_on_current_joints(self) -> None:
        solutions = inverse_kinematics(Point(0.8, 1.0))

        near_down = JointConfiguration(math.radians(80), math.radians(-70))
        selected_down, _ = choose_nearest_solution(solutions, near_down)
        self.assertEqual(selected_down.solution.branch, "elbow-down")

        near_up = JointConfiguration(math.radians(10), math.radians(70))
        selected_up, _ = choose_nearest_solution(solutions, near_up)
        self.assertEqual(selected_up.solution.branch, "elbow-up")

    def test_angular_difference_wraps_at_pi(self) -> None:
        difference = angular_difference(math.radians(-179), math.radians(179))
        self.assertAlmostEqual(math.degrees(difference), 2.0)

    def test_unreachable_target_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            inverse_kinematics(Point(2.0, 0.0))


if __name__ == "__main__":
    unittest.main()
