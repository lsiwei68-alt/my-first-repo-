"""Solve planar two-link IK and select the solution nearest to current joints."""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from lessons.lesson_03_forward_kinematics.forward_kinematics import (
    ArmPose,
    Point,
    forward_kinematics,
    reachable_distance_bounds,
    validate_link_lengths,
)


@dataclass(frozen=True)
class JointConfiguration:
    q1: float
    q2: float


@dataclass(frozen=True)
class IKSolution:
    branch: str
    joints: JointConfiguration


@dataclass(frozen=True)
class ScoredSolution:
    solution: IKSolution
    delta: JointConfiguration
    squared_distance: float

    @property
    def distance(self) -> float:
        return math.sqrt(self.squared_distance)


def wrap_to_pi(angle: float) -> float:
    """Map an angle to [-pi, pi)."""

    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def angular_difference(target: float, current: float) -> float:
    """Return the shortest signed rotation from current to target."""

    return wrap_to_pi(target - current)


def inverse_kinematics(
    target: Point,
    link1: float = 1.0,
    link2: float = 0.8,
) -> list[IKSolution]:
    """Return the two analytical IK branches for a reachable target."""

    validate_link_lengths(link1, link2)
    radius = math.hypot(target.x, target.y)
    minimum_reach, maximum_reach = reachable_distance_bounds(link1, link2)
    tolerance = 1e-9
    if radius < minimum_reach - tolerance or radius > maximum_reach + tolerance:
        raise ValueError(
            f"target radius {radius:.4f} m is outside "
            f"[{minimum_reach:.4f}, {maximum_reach:.4f}] m"
        )

    cosine_q2 = (
        target.x**2 + target.y**2 - link1**2 - link2**2
    ) / (2.0 * link1 * link2)
    cosine_q2 = max(-1.0, min(cosine_q2, 1.0))
    q2_magnitude = math.acos(cosine_q2)

    solutions: list[IKSolution] = []
    branches = (("elbow-up", q2_magnitude), ("elbow-down", -q2_magnitude))
    for branch, q2 in branches:
        q1 = math.atan2(target.y, target.x) - math.atan2(
            link2 * math.sin(q2),
            link1 + link2 * math.cos(q2),
        )
        solutions.append(
            IKSolution(
                branch=branch,
                joints=JointConfiguration(q1=wrap_to_pi(q1), q2=wrap_to_pi(q2)),
            )
        )

    if math.isclose(q2_magnitude, 0.0, abs_tol=tolerance) or math.isclose(
        q2_magnitude, math.pi, abs_tol=tolerance
    ):
        return solutions[:1]
    return solutions


def score_solution(
    solution: IKSolution,
    current: JointConfiguration,
    q1_weight: float = 1.0,
    q2_weight: float = 1.0,
) -> ScoredSolution:
    """Measure shortest weighted joint travel from current to one IK solution."""

    if q1_weight <= 0 or q2_weight <= 0:
        raise ValueError("joint weights must be positive")

    delta = JointConfiguration(
        q1=angular_difference(solution.joints.q1, current.q1),
        q2=angular_difference(solution.joints.q2, current.q2),
    )
    squared_distance = q1_weight * delta.q1**2 + q2_weight * delta.q2**2
    return ScoredSolution(
        solution=solution,
        delta=delta,
        squared_distance=squared_distance,
    )


def choose_nearest_solution(
    solutions: Sequence[IKSolution],
    current: JointConfiguration,
    q1_weight: float = 1.0,
    q2_weight: float = 1.0,
) -> tuple[ScoredSolution, list[ScoredSolution]]:
    """Score every candidate and return the one requiring least joint travel."""

    if not solutions:
        raise ValueError("at least one IK solution is required")
    scored = [
        score_solution(solution, current, q1_weight, q2_weight)
        for solution in solutions
    ]
    return min(scored, key=lambda candidate: candidate.squared_distance), scored


def draw_pose(
    axis,
    pose: ArmPose,
    color: str,
    label: str,
    linestyle: str = "-",
    alpha: float = 1.0,
) -> None:
    axis.plot(
        [pose.base.x, pose.elbow.x, pose.end_effector.x],
        [pose.base.y, pose.elbow.y, pose.end_effector.y],
        color=color,
        linestyle=linestyle,
        linewidth=4,
        marker="o",
        alpha=alpha,
        label=label,
    )


def plot_solutions(
    current: JointConfiguration,
    scored: Sequence[ScoredSolution],
    selected: ScoredSolution,
    target: Point,
    link1: float,
    link2: float,
    path: Path,
    show: bool = False,
) -> None:
    """Plot candidate arm poses and their distance in joint space."""

    matplotlib_config = Path("outputs/.matplotlib")
    matplotlib_config.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_config))

    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, (task_axis, joint_axis) = plt.subplots(1, 2, figsize=(14, 6))
    reach = link1 + link2
    current_pose = forward_kinematics(current.q1, current.q2, link1, link2)
    draw_pose(
        task_axis,
        current_pose,
        color="gray",
        label="current pose",
        linestyle="--",
        alpha=0.7,
    )

    branch_colors = {"elbow-up": "tab:blue", "elbow-down": "tab:orange"}
    for candidate in scored:
        solution = candidate.solution
        pose = forward_kinematics(
            solution.joints.q1,
            solution.joints.q2,
            link1,
            link2,
        )
        is_selected = solution.branch == selected.solution.branch
        label = solution.branch + (" (selected)" if is_selected else "")
        draw_pose(
            task_axis,
            pose,
            color="tab:green" if is_selected else branch_colors[solution.branch],
            label=label,
            linestyle="-",
        )

    task_axis.scatter(
        [target.x],
        [target.y],
        color="red",
        marker="*",
        s=180,
        zorder=5,
        label="shared target",
    )
    task_axis.axhline(0.0, color="black", linewidth=0.7)
    task_axis.axvline(0.0, color="black", linewidth=0.7)
    task_axis.set_xlim(-reach * 1.15, reach * 1.15)
    task_axis.set_ylim(-reach * 1.15, reach * 1.15)
    task_axis.set_aspect("equal")
    task_axis.set_xlabel("world x (m)")
    task_axis.set_ylabel("world y (m)")
    task_axis.set_title("Task space: same target, different elbow poses")
    task_axis.grid(True, alpha=0.3)
    task_axis.legend(loc="best")

    current_degrees = (
        math.degrees(current.q1),
        math.degrees(current.q2),
    )
    joint_axis.scatter(
        [current_degrees[0]],
        [current_degrees[1]],
        color="gray",
        marker="s",
        s=100,
        label="current joints",
        zorder=4,
    )
    for candidate in scored:
        solution = candidate.solution
        candidate_degrees = (
            math.degrees(solution.joints.q1),
            math.degrees(solution.joints.q2),
        )
        is_selected = solution.branch == selected.solution.branch
        color = "tab:green" if is_selected else branch_colors[solution.branch]
        joint_axis.plot(
            [current_degrees[0], candidate_degrees[0]],
            [current_degrees[1], candidate_degrees[1]],
            color=color,
            linestyle="--",
            alpha=0.8,
        )
        joint_axis.scatter(
            [candidate_degrees[0]],
            [candidate_degrees[1]],
            color=color,
            s=180 if is_selected else 100,
            marker="*" if is_selected else "o",
            label=(
                f"{solution.branch}: distance="
                f"{math.degrees(candidate.distance):.1f}°"
            ),
            zorder=4,
        )

    joint_axis.set_xlim(-190, 190)
    joint_axis.set_ylim(-190, 190)
    joint_axis.set_aspect("equal")
    joint_axis.set_xlabel("q1 (deg)")
    joint_axis.set_ylabel("q2 (deg)")
    joint_axis.set_title("Joint space: choose the shorter displacement")
    joint_axis.grid(True, alpha=0.3)
    joint_axis.legend(loc="best")

    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    if show:
        plt.show()
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-x", type=float, default=0.8)
    parser.add_argument("--target-y", type=float, default=1.0)
    parser.add_argument("--current-q1-deg", type=float, default=80.0)
    parser.add_argument("--current-q2-deg", type=float, default=-70.0)
    parser.add_argument("--link1", type=float, default=1.0)
    parser.add_argument("--link2", type=float, default=0.8)
    parser.add_argument(
        "--plot",
        type=Path,
        default=Path("outputs/lesson_04_nearest_ik_solution.png"),
    )
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    current = JointConfiguration(
        q1=math.radians(args.current_q1_deg),
        q2=math.radians(args.current_q2_deg),
    )
    target = Point(args.target_x, args.target_y)
    solutions = inverse_kinematics(target, args.link1, args.link2)
    selected, scored = choose_nearest_solution(solutions, current)

    print(
        f"current joints: q1={args.current_q1_deg:.2f}°, "
        f"q2={args.current_q2_deg:.2f}°"
    )
    print(f"target: ({target.x:.3f}, {target.y:.3f}) m")
    print()
    for candidate in scored:
        joints = candidate.solution.joints
        print(
            f"{candidate.solution.branch:>10}: "
            f"q=({math.degrees(joints.q1):7.2f}°, "
            f"{math.degrees(joints.q2):7.2f}°), "
            f"delta=({math.degrees(candidate.delta.q1):7.2f}°, "
            f"{math.degrees(candidate.delta.q2):7.2f}°), "
            f"distance={math.degrees(candidate.distance):7.2f}°"
        )
    print()
    print(f"selected: {selected.solution.branch}")

    plot_solutions(
        current=current,
        scored=scored,
        selected=selected,
        target=target,
        link1=args.link1,
        link2=args.link2,
        path=args.plot,
        show=args.show,
    )
    print(f"plot: {args.plot}")


if __name__ == "__main__":
    main()
