import unittest

from lessons.lesson_02_trajectory_control.trajectory_control import (
    cubic_reference,
    linear_reference,
    simulate_tracking,
)


class TrajectoryControlTest(unittest.TestCase):
    def test_cubic_reference_has_zero_endpoint_velocities(self) -> None:
        start = cubic_reference(0.0, start=0.0, end=1.0, duration=2.0)
        end = cubic_reference(2.0, start=0.0, end=1.0, duration=2.0)

        self.assertEqual(start.position, 0.0)
        self.assertEqual(start.velocity, 0.0)
        self.assertEqual(end.position, 1.0)
        self.assertEqual(end.velocity, 0.0)

    def test_cubic_midpoint_is_symmetric(self) -> None:
        midpoint = cubic_reference(1.0, start=0.0, end=1.0, duration=2.0)
        self.assertAlmostEqual(midpoint.position, 0.5)
        self.assertAlmostEqual(midpoint.velocity, 0.75)

    def test_linear_reference_stops_after_duration(self) -> None:
        after = linear_reference(3.0, start=0.0, end=1.0, duration=2.0)
        self.assertEqual(after.position, 1.0)
        self.assertEqual(after.velocity, 0.0)

    def test_cubic_trajectory_can_be_tracked(self) -> None:
        samples = simulate_tracking(cubic_reference)
        final = samples[-1]
        self.assertAlmostEqual(final.position, 1.0, delta=0.01)
        self.assertAlmostEqual(final.velocity, 0.0, delta=0.02)


if __name__ == "__main__":
    unittest.main()
