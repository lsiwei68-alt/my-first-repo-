import unittest

from lessons.lesson_01_pd_control.pd_control import (
    JointParameters,
    JointState,
    PDGains,
    pd_torque,
    simulate,
)


class PDControlTest(unittest.TestCase):
    def test_torque_is_clamped(self) -> None:
        torque = pd_torque(
            state=JointState(position=0.0, velocity=0.0),
            target_position=10.0,
            gains=PDGains(kp=100.0, kd=0.0),
            torque_limit=20.0,
        )
        self.assertEqual(torque, 20.0)

    def test_default_controller_converges(self) -> None:
        samples = simulate()
        final = samples[-1]
        self.assertAlmostEqual(final.position, 1.0, delta=0.01)
        self.assertAlmostEqual(final.velocity, 0.0, delta=0.02)

    def test_invalid_physics_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(parameters=JointParameters(inertia=0.0))

    def test_negative_gain_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(gains=PDGains(kp=-1.0, kd=0.0))


if __name__ == "__main__":
    unittest.main()
