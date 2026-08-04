import math
import unittest

import numpy as np

from lessons.lesson_11_gravity_compensation.gravity_compensation import (
    PendulumParameters,
    control_torque,
    forward_dynamics,
    gravity_load,
    simulate,
)


class GravityCompensationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.parameters = PendulumParameters()

    def test_uniform_rod_inertia_about_endpoint(self) -> None:
        self.assertAlmostEqual(self.parameters.inertia, 1.0 / 3.0)

    def test_gravity_load_is_zero_when_hanging_down(self) -> None:
        self.assertAlmostEqual(gravity_load(0.0, self.parameters), 0.0)

    def test_gravity_accelerates_horizontal_link_downward(self) -> None:
        acceleration = forward_dynamics(
            math.pi / 2.0,
            0.0,
            0.0,
            self.parameters,
        )
        self.assertLess(acceleration, 0.0)

    def test_gravity_feedforward_holds_a_static_pose(self) -> None:
        position = math.radians(60.0)
        _, _, commanded = control_torque(
            position=position,
            velocity=0.0,
            target_position=position,
            target_velocity=0.0,
            kp=15.0,
            kd=3.0,
            parameters=self.parameters,
            compensate_gravity=True,
        )
        acceleration = forward_dynamics(
            position,
            0.0,
            commanded,
            self.parameters,
        )
        self.assertAlmostEqual(acceleration, 0.0, places=12)

    def test_compensation_reduces_steady_state_error(self) -> None:
        plain = simulate(self.parameters, compensate_gravity=False)
        compensated = simulate(self.parameters, compensate_gravity=True)
        self.assertGreater(abs(plain.final_error), math.radians(5.0))
        self.assertLess(abs(compensated.final_error), math.radians(0.1))

    def test_compensated_pd_tends_to_zero_at_steady_state(self) -> None:
        history = simulate(self.parameters, compensate_gravity=True)
        self.assertLess(abs(history.pd_torques[-1]), 1e-3)
        np.testing.assert_allclose(
            history.commanded_torques[-1],
            history.gravity_loads[-1],
            atol=1e-3,
        )


if __name__ == "__main__":
    unittest.main()
