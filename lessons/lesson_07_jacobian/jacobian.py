"""Derive and visualize the planar two-link Jacobian."""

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

Matrix2 = NDArray[np.float64]
Vector2 = NDArray[np.float64]


@dataclass(frozen=True)
class EndpointPath:
    times: NDArray[np.float64]
    actual: NDArray[np.float64]
    linearized: NDArray[np.float64]


def endpoint_position(
    q1: float,
    q2: float,
    link1: float = 1.0,
    link2: float = 0.8,
) -> Vector2:
    pose = forward_kinematics(q1, q2, link1, link2)
    return np.array(
        [pose.end_effector.x, pose.end_effector.y],
        dtype=np.float64,
    )


def planar_jacobian(
    q1: float,
    q2: float,
    link1: float = 1.0,
    link2: float = 0.8,
) -> Matrix2:
    """Return d(x, y) / d(q1, q2) in the world frame."""

    if link1 <= 0 or link2 <= 0:
        raise ValueError("link lengths must be positive")

    q12 = q1 + q2
    return np.array(
        [
            [
                -link1 * math.sin(q1) - link2 * math.sin(q12),
                -link2 * math.sin(q12),
            ],
            [
                link1 * math.cos(q1) + link2 * math.cos(q12),
                link2 * math.cos(q12),
            ],
        ],
        dtype=np.float64,
    )


def geometric_jacobian(
    q1: float,
    q2: float,
    link1: float = 1.0,
    link2: float = 0.8,
) -> Matrix2:
    """Build Jacobian columns by rotating joint-to-end vectors by 90 degrees."""

    pose = forward_kinematics(q1, q2, link1, link2)
    endpoint = np.array([pose.end_effector.x, pose.end_effector.y])
    base = np.array([pose.base.x, pose.base.y])
    elbow = np.array([pose.elbow.x, pose.elbow.y])
    rotate_ninety = np.array([[0.0, -1.0], [1.0, 0.0]])
    first_column = rotate_ninety @ (endpoint - base)
    second_column = rotate_ninety @ (endpoint - elbow)
    return np.column_stack((first_column, second_column))


def finite_difference_jacobian(
    q1: float,
    q2: float,
    link1: float = 1.0,
    link2: float = 0.8,
    epsilon: float = 1e-6,
) -> Matrix2:
    """Estimate each partial derivative using central differences."""

    if epsilon <= 0:
        raise ValueError("epsilon must be positive")

    q = np.array([q1, q2], dtype=np.float64)
    columns = []
    for index in range(2):
        perturbation = np.zeros(2)
        perturbation[index] = epsilon
        forward = endpoint_position(
            *(q + perturbation),
            link1=link1,
            link2=link2,
        )
        backward = endpoint_position(
            *(q - perturbation),
            link1=link1,
            link2=link2,
        )
        columns.append((forward - backward) / (2.0 * epsilon))
    return np.column_stack(columns)


def endpoint_velocity(jacobian: Matrix2, joint_velocity: Vector2) -> Vector2:
    if jacobian.shape != (2, 2):
        raise ValueError("jacobian must have shape (2, 2)")
    if joint_velocity.shape != (2,):
        raise ValueError("joint_velocity must have shape (2,)")
    return jacobian @ joint_velocity


def simulate_endpoint_path(
    q1: float,
    q2: float,
    joint_velocity: Vector2,
    link1: float,
    link2: float,
    horizon: float = 0.5,
    samples: int = 101,
) -> EndpointPath:
    """Compare exact FK motion with the initial Jacobian tangent prediction."""

    if horizon <= 0:
        raise ValueError("horizon must be positive")
    if samples < 2:
        raise ValueError("samples must be at least 2")

    times = np.linspace(0.0, horizon, samples)
    start = endpoint_position(q1, q2, link1, link2)
    initial_velocity = planar_jacobian(q1, q2, link1, link2) @ joint_velocity
    actual = np.array(
        [
            endpoint_position(
                q1 + joint_velocity[0] * time,
                q2 + joint_velocity[1] * time,
                link1,
                link2,
            )
            for time in times
        ]
    )
    linearized = start + times[:, None] * initial_velocity
    return EndpointPath(times=times, actual=actual, linearized=linearized)


def draw_arrow(
    axis,
    start: Vector2,
    vector: Vector2,
    color: str,
    label: str,
    width: float = 0.012,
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
        width=width,
        label=label,
    )


def plot_jacobian(
    q1: float,
    q2: float,
    joint_velocity: Vector2,
    link1: float,
    link2: float,
    jacobian: Matrix2,
    path_data: EndpointPath,
    path: Path,
    show: bool = False,
) -> None:
    """Save Jacobian columns, velocity composition, and local linearization."""

    matplotlib_config = Path("outputs/.matplotlib")
    matplotlib_config.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_config))

    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(18, 6))
    geometry_axis, velocity_axis, tangent_axis = axes
    pose = forward_kinematics(q1, q2, link1, link2)
    base = np.array([pose.base.x, pose.base.y])
    elbow = np.array([pose.elbow.x, pose.elbow.y])
    end = np.array([pose.end_effector.x, pose.end_effector.y])

    geometry_axis.plot(
        [base[0], elbow[0], end[0]],
        [base[1], elbow[1], end[1]],
        color="black",
        linewidth=5,
        marker="o",
        label="two-link arm",
    )
    draw_arrow(
        geometry_axis,
        end,
        jacobian[:, 0],
        "tab:blue",
        "J column 1: q1 = 1 rad/s",
    )
    draw_arrow(
        geometry_axis,
        end,
        jacobian[:, 1],
        "tab:orange",
        "J column 2: q2 = 1 rad/s",
    )
    geometry_axis.plot(
        [base[0], end[0]],
        [base[1], end[1]],
        linestyle=":",
        color="tab:blue",
        alpha=0.7,
        label="base to end",
    )
    geometry_axis.plot(
        [elbow[0], end[0]],
        [elbow[1], end[1]],
        linestyle=":",
        color="tab:orange",
        alpha=0.7,
        label="elbow to end",
    )
    geometry_axis.set_title("Each Jacobian column is an endpoint velocity")

    contribution1 = jacobian[:, 0] * joint_velocity[0]
    contribution2 = jacobian[:, 1] * joint_velocity[1]
    total_velocity = contribution1 + contribution2
    velocity_origin = np.zeros(2)
    draw_arrow(
        velocity_axis,
        velocity_origin,
        contribution1,
        "tab:blue",
        f"J1*qdot1 = {contribution1.round(3)}",
    )
    draw_arrow(
        velocity_axis,
        contribution1,
        contribution2,
        "tab:orange",
        f"J2*qdot2 = {contribution2.round(3)}",
    )
    draw_arrow(
        velocity_axis,
        velocity_origin,
        total_velocity,
        "tab:green",
        f"J*qdot = {total_velocity.round(3)}",
        width=0.016,
    )
    velocity_axis.set_title("Velocity contributions add linearly")

    tangent_axis.plot(
        path_data.actual[:, 0],
        path_data.actual[:, 1],
        color="tab:blue",
        linewidth=3,
        label="exact FK path",
    )
    tangent_axis.plot(
        path_data.linearized[:, 0],
        path_data.linearized[:, 1],
        color="tab:orange",
        linestyle="--",
        linewidth=3,
        label="initial J tangent",
    )
    tangent_axis.scatter(
        [path_data.actual[0, 0]],
        [path_data.actual[0, 1]],
        color="black",
        s=80,
        label="current endpoint",
        zorder=4,
    )
    tangent_axis.set_title(
        f"Jacobian is local ({path_data.times[-1]:.2f} s shown)"
    )

    reach = link1 + link2
    geometry_axis.axhline(0.0, color="gray", linewidth=0.7)
    geometry_axis.axvline(0.0, color="gray", linewidth=0.7)
    geometry_axis.set_xlim(-0.4 * reach, 1.4 * reach)
    geometry_axis.set_ylim(-0.8 * reach, 1.5 * reach)
    geometry_axis.set_aspect("equal")
    geometry_axis.set_xlabel("world x (m)")
    geometry_axis.set_ylabel("world y (m)")
    geometry_axis.grid(True, alpha=0.3)
    geometry_axis.legend(loc="best", fontsize=8)

    local_points = np.vstack((path_data.actual, path_data.linearized))
    local_minimum = local_points.min(axis=0)
    local_maximum = local_points.max(axis=0)
    local_center = 0.5 * (local_minimum + local_maximum)
    local_extent = max(0.05, 0.65 * np.max(local_maximum - local_minimum))
    tangent_axis.set_xlim(
        local_center[0] - local_extent,
        local_center[0] + local_extent,
    )
    tangent_axis.set_ylim(
        local_center[1] - local_extent,
        local_center[1] + local_extent,
    )
    tangent_axis.set_aspect("equal")
    tangent_axis.set_xlabel("world x (m)")
    tangent_axis.set_ylabel("world y (m)")
    tangent_axis.grid(True, alpha=0.3)
    tangent_axis.legend(loc="best", fontsize=8)

    velocity_extent = max(0.5, np.linalg.norm(total_velocity) * 1.6)
    velocity_axis.axhline(0.0, color="gray", linewidth=0.7)
    velocity_axis.axvline(0.0, color="gray", linewidth=0.7)
    velocity_axis.set_xlim(-velocity_extent, velocity_extent)
    velocity_axis.set_ylim(-velocity_extent, velocity_extent)
    velocity_axis.set_aspect("equal")
    velocity_axis.set_xlabel("vx (m/s)")
    velocity_axis.set_ylabel("vy (m/s)")
    velocity_axis.grid(True, alpha=0.3)
    velocity_axis.legend(loc="best", fontsize=8)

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
    parser.add_argument("--qdot1", type=float, default=0.5, help="rad/s")
    parser.add_argument("--qdot2", type=float, default=-0.3, help="rad/s")
    parser.add_argument("--link1", type=float, default=1.0)
    parser.add_argument("--link2", type=float, default=0.8)
    parser.add_argument("--horizon", type=float, default=0.5)
    parser.add_argument(
        "--plot",
        type=Path,
        default=Path("outputs/lesson_07_jacobian.png"),
    )
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    q1 = math.radians(args.q1_deg)
    q2 = math.radians(args.q2_deg)
    joint_velocity = np.array([args.qdot1, args.qdot2], dtype=np.float64)

    analytical = planar_jacobian(q1, q2, args.link1, args.link2)
    geometric = geometric_jacobian(q1, q2, args.link1, args.link2)
    numerical = finite_difference_jacobian(
        q1,
        q2,
        args.link1,
        args.link2,
    )
    velocity = endpoint_velocity(analytical, joint_velocity)
    contributions = analytical * joint_velocity[None, :]
    path_data = simulate_endpoint_path(
        q1,
        q2,
        joint_velocity,
        args.link1,
        args.link2,
        horizon=args.horizon,
    )

    print(f"q = ({args.q1_deg:.2f}°, {args.q2_deg:.2f}°)")
    print(f"qdot = {joint_velocity} rad/s")
    print()
    print("Analytical Jacobian J =")
    print(format_matrix(analytical))
    print()
    print(f"column 1 (q1 effect) = {analytical[:, 0]} m/rad")
    print(f"column 2 (q2 effect) = {analytical[:, 1]} m/rad")
    print()
    print("velocity contributions:")
    print(f"  J1*qdot1 = {contributions[:, 0]} m/s")
    print(f"  J2*qdot2 = {contributions[:, 1]} m/s")
    print(f"  J*qdot   = {velocity} m/s")
    print()
    print(
        "analytical vs geometric error = "
        f"{np.linalg.norm(analytical - geometric):.3e}"
    )
    print(
        "analytical vs finite-difference error = "
        f"{np.linalg.norm(analytical - numerical):.3e}"
    )
    short_index = 1
    actual_displacement = path_data.actual[short_index] - path_data.actual[0]
    predicted_displacement = (
        path_data.linearized[short_index] - path_data.linearized[0]
    )
    print()
    print(
        f"one-step actual displacement ({path_data.times[short_index]:.4f}s) = "
        f"{actual_displacement}"
    )
    print(f"one-step J prediction                 = {predicted_displacement}")

    plot_jacobian(
        q1=q1,
        q2=q2,
        joint_velocity=joint_velocity,
        link1=args.link1,
        link2=args.link2,
        jacobian=analytical,
        path_data=path_data,
        path=args.plot,
        show=args.show,
    )
    print(f"plot: {args.plot}")


if __name__ == "__main__":
    main()
