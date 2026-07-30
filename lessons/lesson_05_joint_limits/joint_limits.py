"""Filter analytical IK solutions by joint limits before choosing the nearest."""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from lessons.lesson_03_forward_kinematics.forward_kinematics import (
    Point,
    forward_kinematics,
)
from lessons.lesson_04_inverse_kinematics.inverse_kinematics import (
    IKSolution,
    JointConfiguration,
    ScoredSolution,
    inverse_kinematics,
    score_solution,
)


@dataclass(frozen=True)
class JointLimit:
    minimum: float
    maximum: float

    def __post_init__(self) -> None:
        if self.minimum > self.maximum:
            raise ValueError("joint limit minimum cannot exceed maximum")

    def contains(self, angle: float, tolerance: float = 1e-9) -> bool:
        return self.minimum - tolerance <= angle <= self.maximum + tolerance


@dataclass(frozen=True)
class RobotJointLimits:
    q1: JointLimit
    q2: JointLimit

    def contains(self, joints: JointConfiguration) -> bool:
        return self.q1.contains(joints.q1) and self.q2.contains(joints.q2)


@dataclass(frozen=True)
class FeasibilityResult:
    solution: IKSolution
    feasible: bool
    reasons: tuple[str, ...]


def evaluate_feasibility(
    solution: IKSolution,
    limits: RobotJointLimits,
) -> FeasibilityResult:
    """Check a candidate against hard joint-position constraints."""

    reasons: list[str] = []
    if not limits.q1.contains(solution.joints.q1):
        reasons.append("q1 outside limits")
    if not limits.q2.contains(solution.joints.q2):
        reasons.append("q2 outside limits")
    return FeasibilityResult(
        solution=solution,
        feasible=not reasons,
        reasons=tuple(reasons),
    )


def select_nearest_feasible(
    solutions: Sequence[IKSolution],
    current: JointConfiguration,
    limits: RobotJointLimits,
) -> tuple[ScoredSolution, list[FeasibilityResult], list[ScoredSolution]]:
    """Filter hard constraints, then minimize joint-space distance."""

    if not limits.contains(current):
        raise ValueError("current joint configuration is outside the given limits")

    feasibility = [
        evaluate_feasibility(solution, limits) for solution in solutions
    ]
    feasible_solutions = [
        result.solution for result in feasibility if result.feasible
    ]
    if not feasible_solutions:
        raise ValueError("no IK solution satisfies the joint limits")

    scored = [
        score_solution(solution, current) for solution in feasible_solutions
    ]
    selected = min(scored, key=lambda candidate: candidate.squared_distance)
    return selected, feasibility, scored


def plot_limit_filtering(
    target: Point,
    current: JointConfiguration,
    feasibility: Sequence[FeasibilityResult],
    selected: ScoredSolution,
    limits: RobotJointLimits,
    link1: float,
    link2: float,
    path: Path,
    show: bool = False,
) -> None:
    """Visualize hard limit filtering in task space and joint space."""

    matplotlib_config = Path("outputs/.matplotlib")
    matplotlib_config.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_config))

    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    figure, (task_axis, joint_axis) = plt.subplots(1, 2, figsize=(14, 6))
    reach = link1 + link2

    current_pose = forward_kinematics(current.q1, current.q2, link1, link2)
    task_axis.plot(
        [current_pose.base.x, current_pose.elbow.x, current_pose.end_effector.x],
        [current_pose.base.y, current_pose.elbow.y, current_pose.end_effector.y],
        color="gray",
        linestyle="--",
        linewidth=4,
        marker="o",
        label="current pose",
    )

    for result in feasibility:
        pose = forward_kinematics(
            result.solution.joints.q1,
            result.solution.joints.q2,
            link1,
            link2,
        )
        is_selected = result.solution.branch == selected.solution.branch
        color = "tab:green" if is_selected else "tab:red"
        state = "selected" if is_selected else "invalid"
        task_axis.plot(
            [pose.base.x, pose.elbow.x, pose.end_effector.x],
            [pose.base.y, pose.elbow.y, pose.end_effector.y],
            color=color,
            linestyle="-" if is_selected else ":",
            linewidth=4,
            marker="o",
            label=f"{result.solution.branch} ({state})",
        )

    task_axis.scatter(
        [target.x],
        [target.y],
        color="black",
        marker="*",
        s=180,
        zorder=5,
        label="target",
    )
    task_axis.axhline(0.0, color="black", linewidth=0.7)
    task_axis.axvline(0.0, color="black", linewidth=0.7)
    task_axis.set_xlim(-reach * 1.15, reach * 1.15)
    task_axis.set_ylim(-reach * 1.15, reach * 1.15)
    task_axis.set_aspect("equal")
    task_axis.set_xlabel("world x (m)")
    task_axis.set_ylabel("world y (m)")
    task_axis.set_title("Task space: invalid IK is geometrically correct")
    task_axis.grid(True, alpha=0.3)
    task_axis.legend(loc="best")

    q1_min = math.degrees(limits.q1.minimum)
    q1_max = math.degrees(limits.q1.maximum)
    q2_min = math.degrees(limits.q2.minimum)
    q2_max = math.degrees(limits.q2.maximum)
    feasible_region = Rectangle(
        (q1_min, q2_min),
        q1_max - q1_min,
        q2_max - q2_min,
        facecolor="tab:green",
        edgecolor="tab:green",
        alpha=0.12,
        linewidth=2,
        label="feasible joint region",
    )
    joint_axis.add_patch(feasible_region)

    current_degrees = (
        math.degrees(current.q1),
        math.degrees(current.q2),
    )
    joint_axis.scatter(
        [current_degrees[0]],
        [current_degrees[1]],
        color="gray",
        marker="s",
        s=110,
        label="current joints",
        zorder=4,
    )

    for result in feasibility:
        q1_degrees = math.degrees(result.solution.joints.q1)
        q2_degrees = math.degrees(result.solution.joints.q2)
        is_selected = result.solution.branch == selected.solution.branch
        joint_axis.plot(
            [current_degrees[0], q1_degrees],
            [current_degrees[1], q2_degrees],
            color="tab:green" if is_selected else "tab:red",
            linestyle="--",
            alpha=0.7,
        )
        joint_axis.scatter(
            [q1_degrees],
            [q2_degrees],
            color="tab:green" if is_selected else "tab:red",
            marker="*" if is_selected else "x",
            s=190 if is_selected else 140,
            linewidth=3,
            label=(
                f"{result.solution.branch}: "
                f"{'feasible' if result.feasible else ', '.join(result.reasons)}"
            ),
            zorder=4,
        )

    joint_axis.set_xlim(-190, 190)
    joint_axis.set_ylim(-190, 190)
    joint_axis.set_aspect("equal")
    joint_axis.set_xlabel("q1 (deg)")
    joint_axis.set_ylabel("q2 (deg)")
    joint_axis.set_title("Joint space: filter first, minimize second")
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
    parser.add_argument("--current-q1-deg", type=float, default=10.0)
    parser.add_argument("--current-q2-deg", type=float, default=70.0)
    parser.add_argument("--q1-min-deg", type=float, default=-120.0)
    parser.add_argument("--q1-max-deg", type=float, default=120.0)
    parser.add_argument("--q2-min-deg", type=float, default=-120.0)
    parser.add_argument("--q2-max-deg", type=float, default=80.0)
    parser.add_argument("--link1", type=float, default=1.0)
    parser.add_argument("--link2", type=float, default=0.8)
    parser.add_argument(
        "--plot",
        type=Path,
        default=Path("outputs/lesson_05_joint_limit_filtering.png"),
    )
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    current = JointConfiguration(
        q1=math.radians(args.current_q1_deg),
        q2=math.radians(args.current_q2_deg),
    )
    limits = RobotJointLimits(
        q1=JointLimit(
            math.radians(args.q1_min_deg),
            math.radians(args.q1_max_deg),
        ),
        q2=JointLimit(
            math.radians(args.q2_min_deg),
            math.radians(args.q2_max_deg),
        ),
    )
    target = Point(args.target_x, args.target_y)
    solutions = inverse_kinematics(target, args.link1, args.link2)

    all_scored = [score_solution(solution, current) for solution in solutions]
    unconstrained = min(
        all_scored,
        key=lambda candidate: candidate.squared_distance,
    )
    selected, feasibility, _ = select_nearest_feasible(
        solutions,
        current,
        limits,
    )

    print(
        f"current: ({args.current_q1_deg:.2f}°, "
        f"{args.current_q2_deg:.2f}°)"
    )
    print(
        f"limits: q1=[{args.q1_min_deg:.1f}°, {args.q1_max_deg:.1f}°], "
        f"q2=[{args.q2_min_deg:.1f}°, {args.q2_max_deg:.1f}°]"
    )
    print()
    for scored, result in zip(all_scored, feasibility):
        joints = scored.solution.joints
        status = "feasible" if result.feasible else ", ".join(result.reasons)
        print(
            f"{scored.solution.branch:>10}: "
            f"q=({math.degrees(joints.q1):7.2f}°, "
            f"{math.degrees(joints.q2):7.2f}°), "
            f"distance={math.degrees(scored.distance):7.2f}°, "
            f"status={status}"
        )
    print()
    print(f"nearest without limits: {unconstrained.solution.branch}")
    print(f"selected after limits:  {selected.solution.branch}")

    plot_limit_filtering(
        target=target,
        current=current,
        feasibility=feasibility,
        selected=selected,
        limits=limits,
        link1=args.link1,
        link2=args.link2,
        path=args.plot,
        show=args.show,
    )
    print(f"plot: {args.plot}")


if __name__ == "__main__":
    main()

