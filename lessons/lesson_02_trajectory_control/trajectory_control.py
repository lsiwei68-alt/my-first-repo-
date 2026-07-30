"""Compare step, linear, and cubic reference trajectory tracking."""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from lessons.lesson_01_pd_control.pd_control import (
    JointParameters,
    JointState,
    PDGains,
    pd_torque,
    step_joint,
)


@dataclass(frozen=True)
class ReferencePoint:
    position: float
    velocity: float


@dataclass(frozen=True)
class TrackingSample:
    time: float
    target_position: float
    target_velocity: float
    position: float
    velocity: float
    torque: float

    @property
    def position_error(self) -> float:
        return self.target_position - self.position


ReferenceFunction = Callable[[float, float, float, float], ReferencePoint]


def clamp_unit(value: float) -> float:
    return max(0.0, min(value, 1.0))


def step_reference(
    time: float,
    start: float,
    end: float,
    duration: float,
) -> ReferencePoint:
    """Jump immediately from start to end."""

    if duration <= 0:
        raise ValueError("duration must be positive")
    del time, start
    return ReferencePoint(position=end, velocity=0.0)


def linear_reference(
    time: float,
    start: float,
    end: float,
    duration: float,
) -> ReferencePoint:
    """Move at constant velocity, with velocity jumps at both endpoints."""

    if duration <= 0:
        raise ValueError("duration must be positive")
    progress = clamp_unit(time / duration)
    position = start + (end - start) * progress
    velocity = (end - start) / duration if 0.0 <= time < duration else 0.0
    return ReferencePoint(position=position, velocity=velocity)


def cubic_reference(
    time: float,
    start: float,
    end: float,
    duration: float,
) -> ReferencePoint:
    """Use smoothstep interpolation with zero endpoint velocities."""

    if duration <= 0:
        raise ValueError("duration must be positive")
    progress = clamp_unit(time / duration)
    blend = 3.0 * progress**2 - 2.0 * progress**3
    position = start + (end - start) * blend

    if 0.0 < time < duration:
        blend_rate = 6.0 * progress * (1.0 - progress) / duration
        velocity = (end - start) * blend_rate
    else:
        velocity = 0.0

    return ReferencePoint(position=position, velocity=velocity)


def simulate_tracking(
    reference: ReferenceFunction,
    start: float = 0.0,
    end: float = 1.0,
    move_duration: float = 1.5,
    simulation_duration: float = 3.0,
    dt: float = 0.002,
    gains: PDGains = PDGains(),
    parameters: JointParameters = JointParameters(),
    use_target_velocity: bool = True,
) -> list[TrackingSample]:
    """Track a reference trajectory with the torque-level PD controller."""

    if simulation_duration <= 0:
        raise ValueError("simulation_duration must be positive")
    if dt <= 0:
        raise ValueError("dt must be positive")
    gains.validate()
    parameters.validate()

    state = JointState(position=start, velocity=0.0)
    samples: list[TrackingSample] = []
    steps = int(simulation_duration / dt)

    for step in range(steps + 1):
        time = step * dt
        target = reference(time, start, end, move_duration)
        target_velocity = target.velocity if use_target_velocity else 0.0
        torque = pd_torque(
            state=state,
            target_position=target.position,
            target_velocity=target_velocity,
            gains=gains,
            torque_limit=parameters.torque_limit,
        )
        samples.append(
            TrackingSample(
                time=time,
                target_position=target.position,
                target_velocity=target.velocity,
                position=state.position,
                velocity=state.velocity,
                torque=torque,
            )
        )
        state = step_joint(state, torque, parameters, dt)

    return samples


def summarize(samples: Sequence[TrackingSample]) -> str:
    if not samples:
        raise ValueError("cannot summarize an empty trajectory")
    final = samples[-1]
    rms_error = math.sqrt(
        sum(sample.position_error**2 for sample in samples) / len(samples)
    )
    max_abs_torque = max(abs(sample.torque) for sample in samples)
    return (
        f"final={final.position:.4f} rad, "
        f"final_error={final.position_error:.4f} rad, "
        f"rms_error={rms_error:.4f} rad, "
        f"max|torque|={max_abs_torque:.2f} N·m"
    )


def plot_comparison(
    experiments: Sequence[tuple[str, Sequence[TrackingSample]]],
    path: Path,
    show: bool = False,
) -> None:
    """Save position, velocity, error, and torque comparison curves."""

    if not experiments or any(not samples for _, samples in experiments):
        raise ValueError("non-empty experiments are required")

    matplotlib_config = Path("outputs/.matplotlib")
    matplotlib_config.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_config))

    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(4, 1, figsize=(11, 12), sharex=True)
    position_axis, velocity_axis, error_axis, torque_axis = axes

    for label, samples in experiments:
        times = [sample.time for sample in samples]
        target_line = position_axis.plot(
            times,
            [sample.target_position for sample in samples],
            linestyle="--",
            linewidth=1.2,
            alpha=0.75,
            label=f"{label} target",
        )[0]
        color = target_line.get_color()
        position_axis.plot(
            times,
            [sample.position for sample in samples],
            color=color,
            linewidth=1.8,
            label=f"{label} actual",
        )
        velocity_axis.plot(
            times,
            [sample.target_velocity for sample in samples],
            color=color,
            linestyle="--",
            linewidth=1.2,
            alpha=0.75,
        )
        velocity_axis.plot(
            times,
            [sample.velocity for sample in samples],
            color=color,
            linewidth=1.8,
            label=label,
        )
        error_axis.plot(
            times,
            [sample.position_error for sample in samples],
            color=color,
            linewidth=1.5,
            label=label,
        )
        torque_axis.plot(
            times,
            [sample.torque for sample in samples],
            color=color,
            linewidth=1.5,
            label=label,
        )

    position_axis.set_title("Step vs. linear vs. cubic trajectory tracking")
    position_axis.set_ylabel("position (rad)")
    velocity_axis.set_ylabel("velocity (rad/s)")
    error_axis.set_ylabel("position error (rad)")
    torque_axis.set_ylabel("torque (N·m)")
    torque_axis.set_xlabel("time (s)")

    for axis in axes:
        axis.grid(True, alpha=0.3)
        axis.legend(loc="best", ncols=2)

    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    if show:
        plt.show()
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--end", type=float, default=1.0)
    parser.add_argument("--move-duration", type=float, default=1.5)
    parser.add_argument("--simulation-duration", type=float, default=3.0)
    parser.add_argument("--dt", type=float, default=0.002)
    parser.add_argument("--kp", type=float, default=25.0)
    parser.add_argument("--kd", type=float, default=5.0)
    parser.add_argument(
        "--ignore-target-velocity",
        action="store_true",
        help="use only measured velocity damping instead of velocity tracking",
    )
    parser.add_argument(
        "--plot",
        type=Path,
        default=Path("outputs/lesson_02_trajectory_comparison.png"),
    )
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    gains = PDGains(kp=args.kp, kd=args.kd)
    reference_types = (
        ("step", step_reference),
        ("linear", linear_reference),
        ("cubic", cubic_reference),
    )
    experiments = []

    for label, reference in reference_types:
        samples = simulate_tracking(
            reference=reference,
            start=args.start,
            end=args.end,
            move_duration=args.move_duration,
            simulation_duration=args.simulation_duration,
            dt=args.dt,
            gains=gains,
            use_target_velocity=not args.ignore_target_velocity,
        )
        experiments.append((label, samples))
        print(f"{label:>6}: {summarize(samples)}")

    plot_comparison(experiments, args.plot, show=args.show)
    print(f"plot saved to: {args.plot}")


if __name__ == "__main__":
    main()

