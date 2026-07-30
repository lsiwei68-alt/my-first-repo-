"""Visualize forward kinematics and workspace of a planar two-link arm."""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Point:
    x: float
    y: float


@dataclass(frozen=True)
class ArmPose:
    base: Point
    elbow: Point
    end_effector: Point
    link1_world_angle: float
    link2_world_angle: float


def validate_link_lengths(link1: float, link2: float) -> None:
    if link1 <= 0 or link2 <= 0:
        raise ValueError("link lengths must be positive")


def forward_kinematics(
    q1: float,
    q2: float,
    link1: float = 1.0,
    link2: float = 0.8,
) -> ArmPose:
    """Return base, elbow, and end-effector positions.

    q1 is measured in the world frame. q2 is relative to link 1, so the
    second link's world angle is q1 + q2.
    """

    validate_link_lengths(link1, link2)

    base = Point(0.0, 0.0)
    elbow = Point(
        x=link1 * math.cos(q1),
        y=link1 * math.sin(q1),
    )
    link2_world_angle = q1 + q2
    end_effector = Point(
        x=elbow.x + link2 * math.cos(link2_world_angle),
        y=elbow.y + link2 * math.sin(link2_world_angle),
    )
    return ArmPose(
        base=base,
        elbow=elbow,
        end_effector=end_effector,
        link1_world_angle=q1,
        link2_world_angle=link2_world_angle,
    )


def reachable_distance_bounds(link1: float, link2: float) -> tuple[float, float]:
    """Return minimum and maximum base-to-end-effector distances."""

    validate_link_lengths(link1, link2)
    return abs(link1 - link2), link1 + link2


def sample_workspace(
    link1: float,
    link2: float,
    samples_per_joint: int = 81,
) -> tuple[list[float], list[float]]:
    """Sample end-effector positions over both full joint ranges."""

    if samples_per_joint < 2:
        raise ValueError("samples_per_joint must be at least 2")

    x_values: list[float] = []
    y_values: list[float] = []
    for first_index in range(samples_per_joint):
        q1 = -math.pi + 2.0 * math.pi * first_index / (samples_per_joint - 1)
        for second_index in range(samples_per_joint):
            q2 = -math.pi + 2.0 * math.pi * second_index / (
                samples_per_joint - 1
            )
            pose = forward_kinematics(q1, q2, link1, link2)
            x_values.append(pose.end_effector.x)
            y_values.append(pose.end_effector.y)
    return x_values, y_values


def plot_arm_and_workspace(
    pose: ArmPose,
    link1: float,
    link2: float,
    q1: float,
    q2: float,
    path: Path,
    show: bool = False,
) -> None:
    """Save the selected arm pose and sampled reachable workspace."""

    matplotlib_config = Path("outputs/.matplotlib")
    matplotlib_config.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_config))

    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, (arm_axis, workspace_axis) = plt.subplots(1, 2, figsize=(13, 6))
    reach = link1 + link2
    margin = 0.2 * reach

    arm_axis.plot(
        [pose.base.x, pose.elbow.x],
        [pose.base.y, pose.elbow.y],
        linewidth=6,
        color="tab:blue",
        label="link 1",
    )
    arm_axis.plot(
        [pose.elbow.x, pose.end_effector.x],
        [pose.elbow.y, pose.end_effector.y],
        linewidth=6,
        color="tab:orange",
        label="link 2",
    )
    arm_axis.scatter(
        [pose.base.x, pose.elbow.x, pose.end_effector.x],
        [pose.base.y, pose.elbow.y, pose.end_effector.y],
        s=[100, 100, 140],
        color=["black", "black", "tab:red"],
        zorder=3,
    )
    arm_axis.axhline(0.0, color="gray", linewidth=0.8)
    arm_axis.axvline(0.0, color="gray", linewidth=0.8)
    arm_axis.plot(
        [pose.end_effector.x, pose.end_effector.x],
        [0.0, pose.end_effector.y],
        linestyle=":",
        color="tab:red",
        alpha=0.7,
    )
    arm_axis.plot(
        [0.0, pose.end_effector.x],
        [pose.end_effector.y, pose.end_effector.y],
        linestyle=":",
        color="tab:red",
        alpha=0.7,
    )
    arm_axis.annotate(
        f"elbow\n({pose.elbow.x:.2f}, {pose.elbow.y:.2f})",
        (pose.elbow.x, pose.elbow.y),
        xytext=(8, 8),
        textcoords="offset points",
    )
    arm_axis.annotate(
        f"end\n({pose.end_effector.x:.2f}, {pose.end_effector.y:.2f})",
        (pose.end_effector.x, pose.end_effector.y),
        xytext=(8, 8),
        textcoords="offset points",
    )
    arm_axis.set_title(
        f"Arm pose: q1={math.degrees(q1):.1f}°, q2={math.degrees(q2):.1f}°"
    )
    arm_axis.set_xlabel("world x (m)")
    arm_axis.set_ylabel("world y (m)")
    arm_axis.set_xlim(-reach - margin, reach + margin)
    arm_axis.set_ylim(-reach - margin, reach + margin)
    arm_axis.set_aspect("equal")
    arm_axis.grid(True, alpha=0.3)
    arm_axis.legend(loc="upper right")

    workspace_x, workspace_y = sample_workspace(link1, link2)
    workspace_axis.scatter(
        workspace_x,
        workspace_y,
        s=3,
        alpha=0.25,
        color="tab:blue",
        label="reachable samples",
    )
    workspace_axis.scatter(
        [pose.end_effector.x],
        [pose.end_effector.y],
        s=100,
        color="tab:red",
        label="selected pose",
        zorder=3,
    )

    minimum_reach, maximum_reach = reachable_distance_bounds(link1, link2)
    outer_circle = plt.Circle(
        (0.0, 0.0),
        maximum_reach,
        fill=False,
        linestyle="--",
        color="black",
        label=f"max reach = {maximum_reach:.2f} m",
    )
    workspace_axis.add_patch(outer_circle)
    if minimum_reach > 0:
        inner_circle = plt.Circle(
            (0.0, 0.0),
            minimum_reach,
            fill=False,
            linestyle=":",
            color="black",
            label=f"min reach = {minimum_reach:.2f} m",
        )
        workspace_axis.add_patch(inner_circle)

    workspace_axis.set_title("End-effector workspace")
    workspace_axis.set_xlabel("world x (m)")
    workspace_axis.set_ylabel("world y (m)")
    workspace_axis.set_xlim(-reach - margin, reach + margin)
    workspace_axis.set_ylim(-reach - margin, reach + margin)
    workspace_axis.set_aspect("equal")
    workspace_axis.grid(True, alpha=0.3)
    workspace_axis.legend(loc="upper right")

    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    if show:
        plt.show()
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--q1-deg", type=float, default=45.0)
    parser.add_argument("--q2-deg", type=float, default=-60.0)
    parser.add_argument("--link1", type=float, default=1.0)
    parser.add_argument("--link2", type=float, default=0.8)
    parser.add_argument(
        "--plot",
        type=Path,
        default=Path("outputs/lesson_03_forward_kinematics.png"),
    )
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    q1 = math.radians(args.q1_deg)
    q2 = math.radians(args.q2_deg)
    pose = forward_kinematics(q1, q2, args.link1, args.link2)
    minimum_reach, maximum_reach = reachable_distance_bounds(
        args.link1, args.link2
    )

    print("Two-link forward kinematics")
    print(f"  q1:                 {args.q1_deg:.2f} deg")
    print(f"  q2 (relative):      {args.q2_deg:.2f} deg")
    print(
        f"  link 2 world angle: {math.degrees(pose.link2_world_angle):.2f} deg"
    )
    print(f"  elbow:             ({pose.elbow.x:.4f}, {pose.elbow.y:.4f}) m")
    print(
        "  end effector:       "
        f"({pose.end_effector.x:.4f}, {pose.end_effector.y:.4f}) m"
    )
    print(f"  reachable radius:   [{minimum_reach:.4f}, {maximum_reach:.4f}] m")

    plot_arm_and_workspace(
        pose=pose,
        link1=args.link1,
        link2=args.link2,
        q1=q1,
        q2=q2,
        path=args.plot,
        show=args.show,
    )
    print(f"  plot:               {args.plot}")


if __name__ == "__main__":
    main()

