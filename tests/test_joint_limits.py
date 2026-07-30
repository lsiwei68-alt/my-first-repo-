import math
import unittest

from lessons.lesson_03_forward_kinematics.forward_kinematics import Point
from lessons.lesson_04_inverse_kinematics.inverse_kinematics import (
    JointConfiguration,
    inverse_kinematics,
)
from lessons.lesson_05_joint_limits.joint_limits import (
    JointLimit,
    RobotJointLimits,
    evaluate_feasibility,
    select_nearest_feasible,
)


class JointLimitsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.solutions = inverse_kinematics(Point(0.8, 1.0))
        self.current = JointConfiguration(
            q1=math.radians(10.0),
            q2=math.radians(70.0),
        )

    def test_limit_contains_its_boundaries(self) -> None:
        limit = JointLimit(math.radians(-90), math.radians(90))
        self.assertTrue(limit.contains(math.radians(-90)))
        self.assertTrue(limit.contains(math.radians(90)))
        self.assertFalse(limit.contains(math.radians(91)))

    def test_nearest_solution_can_be_filtered_out(self) -> None:
        limits = RobotJointLimits(
            q1=JointLimit(math.radians(-120), math.radians(120)),
            q2=JointLimit(math.radians(-120), math.radians(80)),
        )
        selected, feasibility, _ = select_nearest_feasible(
            self.solutions,
            self.current,
            limits,
        )
        self.assertEqual(selected.solution.branch, "elbow-down")
        result_by_branch = {
            result.solution.branch: result for result in feasibility
        }
        self.assertFalse(result_by_branch["elbow-up"].feasible)
        self.assertEqual(
            result_by_branch["elbow-up"].reasons,
            ("q2 outside limits",),
        )

    def test_relaxed_limit_allows_nearest_solution(self) -> None:
        limits = RobotJointLimits(
            q1=JointLimit(math.radians(-120), math.radians(120)),
            q2=JointLimit(math.radians(-120), math.radians(100)),
        )
        selected, _, _ = select_nearest_feasible(
            self.solutions,
            self.current,
            limits,
        )
        self.assertEqual(selected.solution.branch, "elbow-up")

    def test_no_feasible_solution_is_an_error(self) -> None:
        limits = RobotJointLimits(
            q1=JointLimit(math.radians(-20), math.radians(20)),
            q2=JointLimit(math.radians(60), math.radians(80)),
        )
        with self.assertRaises(ValueError):
            select_nearest_feasible(self.solutions, self.current, limits)

    def test_feasibility_reports_each_joint(self) -> None:
        limits = RobotJointLimits(
            q1=JointLimit(math.radians(-5), math.radians(5)),
            q2=JointLimit(math.radians(-5), math.radians(5)),
        )
        result = evaluate_feasibility(self.solutions[0], limits)
        self.assertEqual(
            result.reasons,
            ("q1 outside limits", "q2 outside limits"),
        )


if __name__ == "__main__":
    unittest.main()
