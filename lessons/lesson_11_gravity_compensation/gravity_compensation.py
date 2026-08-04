"""Simulate a single rigid link with PD control and gravity compensation."""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


@dataclass(frozen=True)
class PendulumParameters:
    mass: float = 1.0
    length: float = 1.0
    gravity: float = 9.81
    viscous_damping: float = 0.15

    def __post_init__(self) -> None:
        if self.mass <= 0 or self.length <= 0 or self.gravity < 0:
            raise ValueError("mass and length must be positive; gravity cannot be negative")
        if self.viscous_damping < 0:
            raise ValueError("viscous_damping cannot be negative")

    @property
    def center_of_mass(self) -> float:
        return self.length / 2.0

    @property
    def inertia(self) -> float:
        """Moment of inertia of a uniform rod about one endpoint."""

        return self.mass * self.length**2 / 3.0


@dataclass(frozen=True)
class SimulationHistory:
    times: Array
    positions: Array
    velocities: Array
    accelerations: Array
    pd_torques: Array
    gravity_feedforward: Array
    commanded_torques: Array
    gravity_loads: Array
    target_position: float
    gravity_compensated: bool

    @property
    def final_error(self) -> float:
        return float(self.target_position - self.positions[-1])


def gravity_load(position: float, parameters: PendulumParameters) -> float:
    """Torque required to statically hold q, with q=0 hanging downward."""

    return (
        parameters.mass
        * parameters.gravity
        * parameters.center_of_mass
        * math.sin(position)
    )


def forward_dynamics(
    position: float,
    velocity: float,
    commanded_torque: float,
    parameters: PendulumParameters,
) -> float:
    """Solve I*qdd + b*qdot + g(q) = tau for qdd."""

    return (
        commanded_torque
        - parameters.viscous_damping * velocity
        - gravity_load(position, parameters)
    ) / parameters.inertia


def control_torque(
    position: float,
    velocity: float,
    target_position: float,
    target_velocity: float,
    kp: float,
    kd: float,
    parameters: PendulumParameters,
    compensate_gravity: bool,
) -> tuple[float, float, float]:
    """Return PD, gravity feedforward, and total commanded torque."""

    if kp < 0 or kd < 0:
        raise ValueError("kp and kd cannot be negative")
    pd_torque = kp * (target_position - position) + kd * (
        target_velocity - velocity
    )
    feedforward = gravity_load(position, parameters) if compensate_gravity else 0.0
    return pd_torque, feedforward, pd_torque + feedforward


def simulate(
    parameters: PendulumParameters,
    target_position: float = math.radians(60.0),
    initial_position: float = 0.0,
    initial_velocity: float = 0.0,
    kp: float = 15.0,
    kd: float = 3.0,
    duration: float = 4.0,
    dt: float = 0.002,
    compensate_gravity: bool = False,
) -> SimulationHistory:
    """Simulate the closed loop with semi-implicit Euler integration."""

    if duration <= 0 or dt <= 0:
        raise ValueError("duration and dt must be positive")
    if kp < 0 or kd < 0:
        raise ValueError("kp and kd cannot be negative")

    steps = int(duration / dt)
    times = np.arange(steps + 1, dtype=np.float64) * dt
    positions = np.empty(steps + 1, dtype=np.float64)
    velocities = np.empty(steps + 1, dtype=np.float64)
    accelerations = np.empty(steps + 1, dtype=np.float64)
    pd_torques = np.empty(steps + 1, dtype=np.float64)
    gravity_feedforward = np.empty(steps + 1, dtype=np.float64)
    commanded_torques = np.empty(steps + 1, dtype=np.float64)
    gravity_loads = np.empty(steps + 1, dtype=np.float64)

    position = initial_position
    velocity = initial_velocity
    for index in range(steps + 1):
        pd_torque, feedforward, commanded = control_torque(
            position=position,
            velocity=velocity,
            target_position=target_position,
            target_velocity=0.0,
            kp=kp,
            kd=kd,
            parameters=parameters,
            compensate_gravity=compensate_gravity,
        )
        acceleration = forward_dynamics(
            position,
            velocity,
            commanded,
            parameters,
        )

        positions[index] = position
        velocities[index] = velocity
        accelerations[index] = acceleration
        pd_torques[index] = pd_torque
        gravity_feedforward[index] = feedforward
        commanded_torques[index] = commanded
        gravity_loads[index] = gravity_load(position, parameters)

        if index < steps:
            velocity += acceleration * dt
            position += velocity * dt

    return SimulationHistory(
        times=times,
        positions=positions,
        velocities=velocities,
        accelerations=accelerations,
        pd_torques=pd_torques,
        gravity_feedforward=gravity_feedforward,
        commanded_torques=commanded_torques,
        gravity_loads=gravity_loads,
        target_position=target_position,
        gravity_compensated=compensate_gravity,
    )


def plot_comparison(
    plain_pd: SimulationHistory,
    compensated: SimulationHistory,
    path: Path,
    show: bool = False,
) -> None:
    matplotlib_config = Path("outputs/.matplotlib")
    matplotlib_config.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_config))

    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(18, 5.8))
    angle_axis, error_axis, torque_axis = axes
    target_degrees = math.degrees(plain_pd.target_position)

    angle_axis.plot(
        plain_pd.times,
        np.degrees(plain_pd.positions),
        linewidth=2.5,
        label="PD only",
    )
    angle_axis.plot(
        compensated.times,
        np.degrees(compensated.positions),
        linewidth=2.5,
        label="PD + gravity compensation",
    )
    angle_axis.axhline(
        target_degrees,
        color="black",
        linestyle="--",
        label="target",
    )
    angle_axis.set_xlabel("time (s)")
    angle_axis.set_ylabel("joint angle (deg)")
    angle_axis.set_title("Gravity creates PD steady-state error")
    angle_axis.grid(True, alpha=0.3)
    angle_axis.legend(fontsize=8)

    error_axis.plot(
        plain_pd.times,
        np.degrees(plain_pd.target_position - plain_pd.positions),
        linewidth=2.5,
        label="PD-only error",
    )
    error_axis.plot(
        compensated.times,
        np.degrees(compensated.target_position - compensated.positions),
        linewidth=2.5,
        label="compensated error",
    )
    error_axis.axhline(0.0, color="black", linewidth=0.8)
    error_axis.set_xlabel("time (s)")
    error_axis.set_ylabel("position error (deg)")
    error_axis.set_title("Feedforward removes static gravity burden")
    error_axis.grid(True, alpha=0.3)
    error_axis.legend(fontsize=8)

    torque_axis.plot(
        compensated.times,
        compensated.pd_torques,
        linewidth=2,
        label="PD feedback",
    )
    torque_axis.plot(
        compensated.times,
        compensated.gravity_feedforward,
        linewidth=2,
        label="gravity feedforward",
    )
    torque_axis.plot(
        compensated.times,
        compensated.commanded_torques,
        linewidth=2.5,
        label="total command",
    )
    torque_axis.plot(
        compensated.times,
        compensated.gravity_loads,
        linestyle="--",
        color="black",
        linewidth=1.5,
        label="actual gravity load",
    )
    torque_axis.set_xlabel("time (s)")
    torque_axis.set_ylabel("torque (N m)")
    torque_axis.set_title("Feedback corrects; feedforward supports")
    torque_axis.grid(True, alpha=0.3)
    torque_axis.legend(fontsize=8)

    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    if show:
        plt.show()
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-deg", type=float, default=60.0)
    parser.add_argument("--kp", type=float, default=15.0)
    parser.add_argument("--kd", type=float, default=3.0)
    parser.add_argument("--duration", type=float, default=4.0)
    parser.add_argument("--dt", type=float, default=0.002)
    parser.add_argument(
        "--plot",
        type=Path,
        default=Path("outputs/lesson_11_gravity_compensation.png"),
    )
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    parameters = PendulumParameters()
    target = math.radians(args.target_deg)
    common = dict(
        parameters=parameters,
        target_position=target,
        kp=args.kp,
        kd=args.kd,
        duration=args.duration,
        dt=args.dt,
    )
    plain_pd = simulate(**common, compensate_gravity=False)
    compensated = simulate(**common, compensate_gravity=True)

    print("Angle convention: q=0 points vertically downward; positive is CCW")
    print(f"rod inertia about joint = {parameters.inertia:.4f} kg m^2")
    print(f"target = {args.target_deg:.1f} deg")
    print()
    print("controller                 final angle   final error   PD torque   gravity FF")
    for label, history in (("PD only", plain_pd), ("PD + gravity compensation", compensated)):
        print(
            f"{label:27s} "
            f"{math.degrees(history.positions[-1]):10.3f} deg "
            f"{math.degrees(history.final_error):10.3f} deg "
            f"{history.pd_torques[-1]:10.4f} Nm "
            f"{history.gravity_feedforward[-1]:10.4f} Nm"
        )
    print()
    print(
        "At compensated steady state, feedforward supplies gravity torque and "
        "PD tends toward zero."
    )

    plot_comparison(plain_pd, compensated, args.plot, show=args.show)
    print(f"plot: {args.plot}")


if __name__ == "__main__":
    main()
