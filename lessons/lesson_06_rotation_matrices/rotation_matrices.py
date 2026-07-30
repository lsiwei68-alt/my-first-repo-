"""Visualize active rotation, passive coordinates, and transform composition."""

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
Matrix3 = NDArray[np.float64]
Vector2 = NDArray[np.float64]


@dataclass(frozen=True)
class TransformChain:
    world_from_link1: Matrix3
    world_from_link2: Matrix3
    world_from_end: Matrix3


def rotation_matrix(angle: float) -> Matrix2:
    """Return the active counter-clockwise SO(2) rotation matrix."""

    cosine = math.cos(angle)
    sine = math.sin(angle)
    return np.array(
        [
            [cosine, -sine],
            [sine, cosine],
        ],
        dtype=np.float64,
    )


def rotation_transform(angle: float) -> Matrix3:
    """Embed a planar rotation in a 3x3 homogeneous transform."""

    transform = np.eye(3, dtype=np.float64)
    transform[:2, :2] = rotation_matrix(angle)
    return transform


def translation_transform(x: float, y: float) -> Matrix3:
    """Return a homogeneous translation transform."""

    transform = np.eye(3, dtype=np.float64)
    transform[:2, 2] = [x, y]
    return transform


def transform_point(transform: Matrix3, point: Vector2) -> Vector2:
    """Transform a point; homogeneous coordinate 1 makes translation apply."""

    homogeneous_point = np.array([point[0], point[1], 1.0])
    return (transform @ homogeneous_point)[:2]


def transform_direction(transform: Matrix3, direction: Vector2) -> Vector2:
    """Transform a direction; homogeneous coordinate 0 ignores translation."""

    homogeneous_direction = np.array([direction[0], direction[1], 0.0])
    return (transform @ homogeneous_direction)[:2]


def build_two_link_transform_chain(
    q1: float,
    q2: float,
    link1: float = 1.0,
    link2: float = 0.8,
) -> TransformChain:
    """Build transforms T^W_1, T^W_2, and T^W_E.

    The notation T^A_B means the matrix maps coordinates expressed in frame B
    into frame A: p_A = T^A_B @ p_B.
    """

    if link1 <= 0 or link2 <= 0:
        raise ValueError("link lengths must be positive")

    world_from_link1 = rotation_transform(q1)
    link1_from_link2 = (
        translation_transform(link1, 0.0) @ rotation_transform(q2)
    )
    link2_from_end = translation_transform(link2, 0.0)

    world_from_link2 = world_from_link1 @ link1_from_link2
    world_from_end = world_from_link2 @ link2_from_end
    return TransformChain(
        world_from_link1=world_from_link1,
        world_from_link2=world_from_link2,
        world_from_end=world_from_end,
    )


def draw_arrow(axis, start: Vector2, vector: Vector2, color: str, label: str) -> None:
    axis.quiver(
        start[0],
        start[1],
        vector[0],
        vector[1],
        angles="xy",
        scale_units="xy",
        scale=1,
        color=color,
        width=0.012,
        label=label,
    )


def draw_frame(
    axis,
    transform: Matrix3,
    name: str,
    scale: float = 0.35,
) -> None:
    origin = transform[:2, 2]
    x_axis = transform[:2, 0] * scale
    y_axis = transform[:2, 1] * scale
    draw_arrow(axis, origin, x_axis, "tab:red", f"{name} x")
    draw_arrow(axis, origin, y_axis, "tab:green", f"{name} y")
    axis.text(origin[0] + 0.03, origin[1] + 0.03, name)


def plot_rotation_and_transforms(
    vector: Vector2,
    angle: float,
    q1: float,
    q2: float,
    link1: float,
    link2: float,
    chain: TransformChain,
    path: Path,
    show: bool = False,
) -> None:
    """Save active, passive, and transform-chain visualizations."""

    matplotlib_config = Path("outputs/.matplotlib")
    matplotlib_config.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_config))

    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(18, 6))
    active_axis, passive_axis, chain_axis = axes
    rotation = rotation_matrix(angle)
    rotated_vector = rotation @ vector

    origin = np.zeros(2)
    draw_arrow(active_axis, origin, vector, "black", "original v")
    draw_arrow(active_axis, origin, rotated_vector, "tab:blue", "R v")
    draw_arrow(active_axis, origin, rotation[:, 0], "tab:red", "rotated x axis")
    draw_arrow(active_axis, origin, rotation[:, 1], "tab:green", "rotated y axis")
    active_axis.set_title(
        f"Active rotation: vector turns by {math.degrees(angle):.1f}°"
    )

    draw_arrow(passive_axis, origin, np.array([1.0, 0.0]), "gray", "world x")
    draw_arrow(passive_axis, origin, np.array([0.0, 1.0]), "silver", "world y")
    draw_arrow(passive_axis, origin, rotation[:, 0], "tab:red", "frame B x")
    draw_arrow(passive_axis, origin, rotation[:, 1], "tab:green", "frame B y")
    draw_arrow(passive_axis, origin, vector, "black", "fixed physical vector")
    coordinates_in_b = rotation.T @ vector
    passive_axis.set_title(
        "Passive transform: vector fixed\n"
        f"v_W=({vector[0]:.2f}, {vector[1]:.2f}), "
        f"v_B=({coordinates_in_b[0]:.2f}, {coordinates_in_b[1]:.2f})"
    )

    base = chain.world_from_link1[:2, 2]
    elbow = chain.world_from_link2[:2, 2]
    end = chain.world_from_end[:2, 2]
    chain_axis.plot(
        [base[0], elbow[0], end[0]],
        [base[1], elbow[1], end[1]],
        color="black",
        linewidth=5,
        marker="o",
    )
    draw_frame(chain_axis, chain.world_from_link1, "frame 1")
    draw_frame(chain_axis, chain.world_from_link2, "frame 2")
    draw_frame(chain_axis, chain.world_from_end, "end")
    chain_axis.set_title(
        "Transform chain\n"
        f"q1={math.degrees(q1):.1f}°, q2={math.degrees(q2):.1f}°"
    )

    vector_extent = max(1.5, np.linalg.norm(vector) * 1.35)
    for axis in (active_axis, passive_axis):
        axis.axhline(0.0, color="gray", linewidth=0.7)
        axis.axvline(0.0, color="gray", linewidth=0.7)
        axis.set_xlim(-vector_extent, vector_extent)
        axis.set_ylim(-vector_extent, vector_extent)
        axis.set_aspect("equal")
        axis.set_xlabel("world x")
        axis.set_ylabel("world y")
        axis.grid(True, alpha=0.3)
        axis.legend(loc="best")

    reach = link1 + link2
    chain_axis.axhline(0.0, color="gray", linewidth=0.7)
    chain_axis.axvline(0.0, color="gray", linewidth=0.7)
    chain_axis.set_xlim(-0.3 * reach, 1.2 * reach)
    chain_axis.set_ylim(-0.7 * reach, 1.2 * reach)
    chain_axis.set_aspect("equal")
    chain_axis.set_xlabel("world x (m)")
    chain_axis.set_ylabel("world y (m)")
    chain_axis.grid(True, alpha=0.3)
    chain_axis.legend(loc="best", fontsize=8, ncols=2)

    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    if show:
        plt.show()
    plt.close(figure)


def format_matrix(matrix: NDArray[np.float64]) -> str:
    return np.array2string(matrix, precision=4, suppress_small=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--angle-deg", type=float, default=45.0)
    parser.add_argument("--vector-x", type=float, default=1.0)
    parser.add_argument("--vector-y", type=float, default=0.3)
    parser.add_argument("--q1-deg", type=float, default=45.0)
    parser.add_argument("--q2-deg", type=float, default=-60.0)
    parser.add_argument("--link1", type=float, default=1.0)
    parser.add_argument("--link2", type=float, default=0.8)
    parser.add_argument(
        "--plot",
        type=Path,
        default=Path("outputs/lesson_06_rotation_matrices.png"),
    )
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    angle = math.radians(args.angle_deg)
    q1 = math.radians(args.q1_deg)
    q2 = math.radians(args.q2_deg)
    vector = np.array([args.vector_x, args.vector_y], dtype=np.float64)

    rotation = rotation_matrix(angle)
    rotated_vector = rotation @ vector
    recovered_vector = rotation.T @ rotated_vector
    chain = build_two_link_transform_chain(
        q1,
        q2,
        args.link1,
        args.link2,
    )
    direct_pose = forward_kinematics(q1, q2, args.link1, args.link2)
    matrix_endpoint = transform_point(
        chain.world_from_end,
        np.zeros(2, dtype=np.float64),
    )

    print(f"R({args.angle_deg:.2f}°) =")
    print(format_matrix(rotation))
    print()
    print("columns of R:")
    print(f"  rotated x axis = {rotation[:, 0]}")
    print(f"  rotated y axis = {rotation[:, 1]}")
    print()
    print(f"R^T R =\n{format_matrix(rotation.T @ rotation)}")
    print(f"det(R) = {np.linalg.det(rotation):.6f}")
    print()
    print(f"active rotation: R v = {rotated_vector}")
    print(f"inverse/passive: R^T (R v) = {recovered_vector}")
    print()
    composed = rotation_matrix(q1) @ rotation_matrix(q2)
    expected = rotation_matrix(q1 + q2)
    print(
        "composition error ||R(q1)R(q2)-R(q1+q2)|| = "
        f"{np.linalg.norm(composed - expected):.3e}"
    )
    print()
    print("T^W_E =")
    print(format_matrix(chain.world_from_end))
    print(
        "endpoint from matrices: "
        f"({matrix_endpoint[0]:.4f}, {matrix_endpoint[1]:.4f})"
    )
    print(
        "endpoint from direct FK: "
        f"({direct_pose.end_effector.x:.4f}, "
        f"{direct_pose.end_effector.y:.4f})"
    )

    plot_rotation_and_transforms(
        vector=vector,
        angle=angle,
        q1=q1,
        q2=q2,
        link1=args.link1,
        link2=args.link2,
        chain=chain,
        path=args.plot,
        show=args.show,
    )
    print(f"plot: {args.plot}")


if __name__ == "__main__":
    main()

