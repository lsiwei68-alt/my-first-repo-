"""Map desired endpoint velocity to joint velocity using the Jacobian inverse."""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from lessons.lesson_03_forward_kinematics.forward_kinematics import (
    forward_kinematics,
)
from lessons.lesson_07_jacobian.jacobian import (
    endpoint_position,
    planar_jacobian,
)

Matrix2 = NDArray[np.float64]
Vector2 = NDArray[np.float64]


class SingularJacobianError(ValueError):
    """Raised when direct Jacobian inversion is unsafe or impossible."""


@dataclass(frozen=True)
class ResolvedRateHistory:
    times: NDArray[np.float64]
    desired_positions: NDArray[np.float64]
    actual_positions: NDArray[np.float64]
    joint_positions: NDArray[np.float64]
    joint_velocities: NDArray[np.float64]
    commanded_velocities: NDArray[np.float64]
    determinants: NDArray[np.float64]


def jacobian_determinant_formula(
    q2: float,
    link1: float = 1.0,
    link2: float = 0.8,
) -> float:
    """Return det(J) = l1*l2*sin(q2) for the planar two-link arm."""

    return link1 * link2 * math.sin(q2)


def solve_joint_velocity(
    jacobian: Matrix2,
    desired_endpoint_velocity: Vector2,
    determinant_threshold: float = 1e-6,
) -> Vector2:
    """Solve J*qdot=xdot using a direct inverse-equivalent linear solve."""

    if jacobian.shape != (2, 2):
        raise ValueError("jacobian must have shape (2, 2)")
    if desired_endpoint_velocity.shape != (2,):
        raise ValueError("desired_endpoint_velocity must have shape (2,)")
    if determinant_threshold <= 0:
        raise ValueError("determinant_threshold must be positive")

    determinant = float(np.linalg.det(jacobian))
    if abs(determinant) < determinant_threshold:
        raise SingularJacobianError(
            f"Jacobian determinant {determinant:.3e} is below threshold "
            f"{determinant_threshold:.3e}"
        )
    return np.linalg.solve(jacobian, desired_endpoint_velocity)


def simulate_resolved_rate_control(
    q1: float,
    q2: float,
    desired_endpoint_velocity: Vector2,
    link1: float = 1.0,
    link2: float = 0.8,
    duration: float = 1.5,
    dt: float = 0.01,
    position_gain: float = 3.0,
) -> ResolvedRateHistory:
    """Track a Cartesian straight line by recomputing inverse velocity IK."""

    if duration <= 0 or dt <= 0:
        raise ValueError("duration and dt must be positive")
    if position_gain < 0:
        raise ValueError("position_gain cannot be negative")

    steps = int(duration / dt)
    times = np.arange(steps + 1, dtype=np.float64) * dt
    initial_joints = np.array([q1, q2], dtype=np.float64)
    joints = initial_joints.copy()
    initial_endpoint = endpoint_position(q1, q2, link1, link2)

    desired_positions = np.empty((steps + 1, 2), dtype=np.float64)
    actual_positions = np.empty((steps + 1, 2), dtype=np.float64)
    joint_positions = np.empty((steps + 1, 2), dtype=np.float64)
    joint_velocities = np.empty((steps + 1, 2), dtype=np.float64)
    commanded_velocities = np.empty((steps + 1, 2), dtype=np.float64)
    determinants = np.empty(steps + 1, dtype=np.float64)

    for index, time in enumerate(times):
        desired_position = initial_endpoint + desired_endpoint_velocity * time
        actual_position = endpoint_position(
            joints[0],
            joints[1],
            link1,
            link2,
        )
        position_error = desired_position - actual_position
        commanded_velocity = (
            desired_endpoint_velocity + position_gain * position_error
        )
        jacobian = planar_jacobian(
            joints[0],
            joints[1],
            link1,
            link2,
        )
        joint_velocity = solve_joint_velocity(jacobian, commanded_velocity)

        desired_positions[index] = desired_position
        actual_positions[index] = actual_position
        joint_positions[index] = joints
        joint_velocities[index] = joint_velocity
        commanded_velocities[index] = commanded_velocity
        determinants[index] = np.linalg.det(jacobian)

        if index < steps:
            joints = joints + joint_velocity * dt

    return ResolvedRateHistory(
        times=times,
        desired_positions=desired_positions,
        actual_positions=actual_positions,
        joint_positions=joint_positions,
        joint_velocities=joint_velocities,
        commanded_velocities=commanded_velocities,
        determinants=determinants,
    )


def draw_arrow(
    axis,
    start: Vector2,
    vector: Vector2,
    color: str,
    label: str,
) -> None:
    axis.quiver(
        start[0],
        start[1],
        vector[0],
        vector[1],
        angles="xy",
        scale_units="xy",
        scale=1,
        color=color,
        width=0.014,
        label=label,
    )


def plot_velocity_ik(
    history: ResolvedRateHistory,
    link1: float,
    link2: float,
    desired_endpoint_velocity: Vector2,
    path: Path,
    show: bool = False,
) -> None:
    """Save instantaneous velocity IK and resolved-rate tracking plots."""

    matplotlib_config = Path("outputs/.matplotlib")
    matplotlib_config.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_config))

    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(18, 6))
    arm_axis, path_axis, joint_axis = axes

    initial_joints = history.joint_positions[0]
    initial_pose = forward_kinematics(
        initial_joints[0],
        initial_joints[1],
        link1,
        link2,
    )
    base = np.array([initial_pose.base.x, initial_pose.base.y])
    elbow = np.array([initial_pose.elbow.x, initial_pose.elbow.y])
    endpoint = np.array(
        [initial_pose.end_effector.x, initial_pose.end_effector.y]
    )
    arm_axis.plot(
        [base[0], elbow[0], endpoint[0]],
        [base[1], elbow[1], endpoint[1]],
        color="black",
        linewidth=5,
        marker="o",
        label="initial arm",
    )
    velocity_scale = 3.0
    draw_arrow(
        arm_axis,
        endpoint,
        desired_endpoint_velocity * velocity_scale,
        "tab:green",
        f"desired xdot x{velocity_scale:g}",
    )
    arm_axis.set_title("Desired Cartesian velocity at current pose")

    path_axis.plot(
        history.desired_positions[:, 0],
        history.desired_positions[:, 1],
        color="black",
        linestyle="--",
        linewidth=3,
        label="desired straight line",
    )
    path_axis.plot(
        history.actual_positions[:, 0],
        history.actual_positions[:, 1],
        color="tab:blue",
        linewidth=3,
        label="resolved-rate actual path",
    )
    path_axis.scatter(
        [history.actual_positions[0, 0]],
        [history.actual_positions[0, 1]],
        color="black",
        s=80,
        label="start",
        zorder=4,
    )
    path_axis.set_title("Recompute J inverse every control cycle")

    joint_axis.plot(
        history.times,
        history.joint_velocities[:, 0],
        linewidth=2.5,
        label="qdot1",
    )
    joint_axis.plot(
        history.times,
        history.joint_velocities[:, 1],
        linewidth=2.5,
        label="qdot2",
    )
    joint_axis.axhline(0.0, color="gray", linewidth=0.7)
    joint_axis.set_xlabel("time (s)")
    joint_axis.set_ylabel("joint velocity (rad/s)")
    joint_axis.set_title("Constant xdot needs changing qdot")
    joint_axis.grid(True, alpha=0.3)
    joint_axis.legend(loc="best")

    reach = link1 + link2
    arm_axis.axhline(0.0, color="gray", linewidth=0.7)
    arm_axis.axvline(0.0, color="gray", linewidth=0.7)
    arm_axis.set_xlim(-0.4 * reach, 1.4 * reach)
    arm_axis.set_ylim(-0.7 * reach, 1.4 * reach)
    arm_axis.set_aspect("equal")
    arm_axis.set_xlabel("world x (m)")
    arm_axis.set_ylabel("world y (m)")
    arm_axis.grid(True, alpha=0.3)
    arm_axis.legend(loc="best")

    path_points = np.vstack(
        (history.desired_positions, history.actual_positions)
    )
    path_minimum = path_points.min(axis=0)
    path_maximum = path_points.max(axis=0)
    path_center = 0.5 * (path_minimum + path_maximum)
    path_extent = max(0.05, 0.65 * np.max(path_maximum - path_minimum))
    path_axis.set_xlim(path_center[0] - path_extent, path_center[0] + path_extent)
    path_axis.set_ylim(path_center[1] - path_extent, path_center[1] + path_extent)
    path_axis.set_aspect("equal")
    path_axis.set_xlabel("world x (m)")
    path_axis.set_ylabel("world y (m)")
    path_axis.grid(True, alpha=0.3)
    path_axis.legend(loc="best")

    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    if show:
        plt.show()
    plt.close(figure)


def format_matrix(matrix: Matrix2) -> str:
    return np.array2string(matrix, precision=5, suppress_small=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--q1-deg", type=float, default=45.0)
    parser.add_argument("--q2-deg", type=float, default=-60.0)
    parser.add_argument("--vx", type=float, default=-0.08, help="m/s")
    parser.add_argument("--vy", type=float, default=0.12, help="m/s")
    parser.add_argument("--link1", type=float, default=1.0)
    parser.add_argument("--link2", type=float, default=0.8)
    parser.add_argument("--duration", type=float, default=1.5)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--position-gain", type=float, default=3.0)
    parser.add_argument(
        "--plot",
        type=Path,
        default=Path("outputs/lesson_08_velocity_ik.png"),
    )
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    q1 = math.radians(args.q1_deg)
    q2 = math.radians(args.q2_deg)
    desired_velocity = np.array([args.vx, args.vy], dtype=np.float64)
    jacobian = planar_jacobian(q1, q2, args.link1, args.link2)
    determinant = float(np.linalg.det(jacobian))
    formula_determinant = jacobian_determinant_formula(
        q2,
        args.link1,
        args.link2,
    )
    try:
        joint_velocity = solve_joint_velocity(jacobian, desired_velocity)
    except SingularJacobianError as error:
        raise SystemExit(f"velocity IK failed: {error}") from None
    achieved_velocity = jacobian @ joint_velocity

    print(f"q = ({args.q1_deg:.2f}°, {args.q2_deg:.2f}°)")
    print(f"desired xdot = {desired_velocity} m/s")
    print()
    print("J =")
    print(format_matrix(jacobian))
    print(f"det(J) from matrix  = {determinant:.6f}")
    print(f"det(J) from formula = {formula_determinant:.6f}")
    print()
    print(f"qdot = solve(J, xdot) = {joint_velocity} rad/s")
    print(f"J*qdot              = {achieved_velocity} m/s")
    print(
        "velocity reconstruction error = "
        f"{np.linalg.norm(achieved_velocity - desired_velocity):.3e}"
    )

    try:
        history = simulate_resolved_rate_control(
            q1=q1,
            q2=q2,
            desired_endpoint_velocity=desired_velocity,
            link1=args.link1,
            link2=args.link2,
            duration=args.duration,
            dt=args.dt,
            position_gain=args.position_gain,
        )
    except SingularJacobianError as error:
        raise SystemExit(f"resolved-rate control failed: {error}") from None
    final_error = (
        history.desired_positions[-1] - history.actual_positions[-1]
    )
    maximum_joint_velocity = np.max(
        np.abs(history.joint_velocities),
        axis=0,
    )
    print()
    print(f"final Cartesian tracking error = {final_error} m")
    print(f"max |qdot| = {maximum_joint_velocity} rad/s")
    print(
        f"det(J) range = [{history.determinants.min():.6f}, "
        f"{history.determinants.max():.6f}]"
    )

    plot_velocity_ik(
        history=history,
        link1=args.link1,
        link2=args.link2,
        desired_endpoint_velocity=desired_velocity,
        path=args.plot,
        show=args.show,
    )
    print(f"plot: {args.plot}")


if __name__ == "__main__":
    main()
