"""Simulate a single rotational joint controlled by a PD controller."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class JointParameters:
    """Physical parameters of a single rotational joint."""

    inertia: float = 1.0
    viscous_damping: float = 0.1
    torque_limit: float = 20.0

    def validate(self) -> None:
        if self.inertia <= 0:
            raise ValueError("inertia must be positive")
        if self.viscous_damping < 0:
            raise ValueError("viscous_damping cannot be negative")
        if self.torque_limit <= 0:
            raise ValueError("torque_limit must be positive")


@dataclass(frozen=True)
class PDGains:
    kp: float = 25.0
    kd: float = 5.0

    def validate(self) -> None:
        if self.kp < 0 or self.kd < 0:
            raise ValueError("PD gains cannot be negative")


@dataclass
class JointState:
    position: float = 0.0
    velocity: float = 0.0


@dataclass(frozen=True)
class Sample:
    time: float
    target: float
    position: float
    velocity: float
    torque: float


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(value, upper))


def pd_torque(
    state: JointState,
    target_position: float,
    gains: PDGains,
    torque_limit: float,
    target_velocity: float = 0.0,
) -> float:
    """Return a torque command with symmetric saturation."""

    position_error = target_position - state.position
    velocity_error = target_velocity - state.velocity
    raw_torque = gains.kp * position_error + gains.kd * velocity_error
    return clamp(raw_torque, -torque_limit, torque_limit)


def step_joint(
    state: JointState,
    torque: float,
    parameters: JointParameters,
    dt: float,
) -> JointState:
    """Advance the joint using semi-implicit Euler integration."""

    if dt <= 0:
        raise ValueError("dt must be positive")

    acceleration = (
        torque - parameters.viscous_damping * state.velocity
    ) / parameters.inertia
    next_velocity = state.velocity + acceleration * dt
    next_position = state.position + next_velocity * dt
    return JointState(position=next_position, velocity=next_velocity)


def simulate(
    target_position: float = 1.0,
    gains: PDGains = PDGains(),
    parameters: JointParameters = JointParameters(),
    duration: float = 3.0,
    dt: float = 0.002,
    initial_state: JointState | None = None,
) -> list[Sample]:
    """Run the closed-loop simulation and return every sampled state."""

    gains.validate()
    parameters.validate()
    if duration <= 0:
        raise ValueError("duration must be positive")
    if dt <= 0:
        raise ValueError("dt must be positive")

    state = initial_state or JointState()
    samples: list[Sample] = []
    steps = int(duration / dt)

    for step in range(steps + 1):
        time = step * dt
        torque = pd_torque(
            state=state,
            target_position=target_position,
            gains=gains,
            torque_limit=parameters.torque_limit,
        )
        samples.append(
            Sample(
                time=time,
                target=target_position,
                position=state.position,
                velocity=state.velocity,
                torque=torque,
            )
        )
        state = step_joint(state, torque, parameters, dt)

    return samples


def write_csv(samples: Sequence[Sample], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            ["time_s", "target_rad", "position_rad", "velocity_rad_s", "torque_nm"]
        )
        for sample in samples:
            writer.writerow(
                [
                    sample.time,
                    sample.target,
                    sample.position,
                    sample.velocity,
                    sample.torque,
                ]
            )


def summarize(samples: Sequence[Sample]) -> str:
    if not samples:
        raise ValueError("cannot summarize an empty trajectory")

    final = samples[-1]
    final_error = final.target - final.position
    max_position = max(sample.position for sample in samples)
    max_abs_torque = max(abs(sample.torque) for sample in samples)
    return "\n".join(
        [
            "PD simulation complete",
            f"  duration:       {final.time:.3f} s",
            f"  target:         {final.target:.4f} rad",
            f"  final position: {final.position:.4f} rad",
            f"  final velocity: {final.velocity:.4f} rad/s",
            f"  final error:    {final_error:.4f} rad",
            f"  max position:   {max_position:.4f} rad",
            f"  max |torque|:   {max_abs_torque:.4f} N·m",
        ]
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=float, default=1.0, help="target angle in rad")
    parser.add_argument("--kp", type=float, default=25.0)
    parser.add_argument("--kd", type=float, default=5.0)
    parser.add_argument("--duration", type=float, default=3.0, help="seconds")
    parser.add_argument("--dt", type=float, default=0.002, help="simulation step in seconds")
    parser.add_argument("--inertia", type=float, default=1.0)
    parser.add_argument("--damping", type=float, default=0.1)
    parser.add_argument("--torque-limit", type=float, default=20.0)
    parser.add_argument("--csv", type=Path, help="optional output trajectory path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    samples = simulate(
        target_position=args.target,
        gains=PDGains(kp=args.kp, kd=args.kd),
        parameters=JointParameters(
            inertia=args.inertia,
            viscous_damping=args.damping,
            torque_limit=args.torque_limit,
        ),
        duration=args.duration,
        dt=args.dt,
    )
    print(summarize(samples))
    if args.csv is not None:
        write_csv(samples, args.csv)
        print(f"  trajectory:     {args.csv}")


if __name__ == "__main__":
    main()

