"""Analyze planar Jacobian singularities with SVD and velocity ellipses."""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from lessons.lesson_07_jacobian.jacobian import planar_jacobian

Matrix2 = NDArray[np.float64]
Vector2 = NDArray[np.float64]


@dataclass(frozen=True)
class SingularityMetrics:
    q2_degrees: float
    determinant: float
    rank: int
    sigma_max: float
    sigma_min: float
    condition_number: float
    required_joint_speed: float


def analyze_configuration(
    q1: float,
    q2: float,
    desired_velocity: Vector2,
    link1: float = 1.0,
    link2: float = 0.8,
    singular_tolerance: float = 1e-10,
) -> SingularityMetrics:
    """Compute determinant, rank, SVD, conditioning, and inverse speed cost."""

    jacobian = planar_jacobian(q1, q2, link1, link2)
    singular_values = np.linalg.svd(jacobian, compute_uv=False)
    sigma_max = float(singular_values[0])
    sigma_min = float(singular_values[-1])
    rank = int(np.linalg.matrix_rank(jacobian, tol=singular_tolerance))
    condition_number = (
        math.inf if sigma_min < singular_tolerance else sigma_max / sigma_min
    )
    if rank < 2:
        required_joint_speed = math.inf
    else:
        required_joint_speed = float(
            np.linalg.norm(np.linalg.solve(jacobian, desired_velocity))
        )
    return SingularityMetrics(
        q2_degrees=math.degrees(q2),
        determinant=float(np.linalg.det(jacobian)),
        rank=rank,
        sigma_max=sigma_max,
        sigma_min=sigma_min,
        condition_number=condition_number,
        required_joint_speed=required_joint_speed,
    )


def velocity_ellipse(
    jacobian: Matrix2,
    samples: int = 361,
) -> NDArray[np.float64]:
    """Map the unit joint-speed circle through J into endpoint velocity space."""

    if samples < 4:
        raise ValueError("samples must be at least 4")
    angles = np.linspace(0.0, 2.0 * math.pi, samples)
    unit_joint_velocities = np.vstack((np.cos(angles), np.sin(angles)))
    return (jacobian @ unit_joint_velocities).T


def analyze_angle_sweep(
    q2_degrees: Sequence[float],
    desired_velocity: Vector2,
    q1: float = 0.0,
    link1: float = 1.0,
    link2: float = 0.8,
) -> list[SingularityMetrics]:
    return [
        analyze_configuration(
            q1=q1,
            q2=math.radians(angle),
            desired_velocity=desired_velocity,
            link1=link1,
            link2=link2,
        )
        for angle in q2_degrees
    ]


def pseudoinverse_result(
    jacobian: Matrix2,
    desired_velocity: Vector2,
) -> tuple[Vector2, Vector2, Vector2]:
    """Return minimum-norm qdot, achieved xdot, and residual using pinv."""

    joint_velocity = np.linalg.pinv(jacobian) @ desired_velocity
    achieved_velocity = jacobian @ joint_velocity
    residual = desired_velocity - achieved_velocity
    return joint_velocity, achieved_velocity, residual


def plot_singularity_analysis(
    metrics: Sequence[SingularityMetrics],
    desired_velocity: Vector2,
    q1: float,
    link1: float,
    link2: float,
    path: Path,
    show: bool = False,
) -> None:
    """Save velocity ellipses, singular values, and inverse speed blow-up."""

    matplotlib_config = Path("outputs/.matplotlib")
    matplotlib_config.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_config))

    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(18, 6))
    ellipse_axis, singular_axis, speed_axis = axes

    for angle_degrees, color in (
        (60.0, "tab:blue"),
        (10.0, "tab:orange"),
        (0.0, "tab:red"),
    ):
        jacobian = planar_jacobian(
            q1,
            math.radians(angle_degrees),
            link1,
            link2,
        )
        ellipse = velocity_ellipse(jacobian)
        ellipse_axis.plot(
            ellipse[:, 0],
            ellipse[:, 1],
            color=color,
            linewidth=2.5,
            label=f"q2={angle_degrees:g}°",
        )
    ellipse_axis.axhline(0.0, color="gray", linewidth=0.7)
    ellipse_axis.axvline(0.0, color="gray", linewidth=0.7)
    ellipse_axis.set_aspect("equal")
    ellipse_axis.set_xlabel("endpoint vx for ||qdot||=1 (m/s)")
    ellipse_axis.set_ylabel("endpoint vy for ||qdot||=1 (m/s)")
    ellipse_axis.set_title("Velocity ellipse collapses to a line")
    ellipse_axis.grid(True, alpha=0.3)
    ellipse_axis.legend(loc="best")

    positive_metrics = [metric for metric in metrics if metric.q2_degrees > 0]
    angles = np.array([metric.q2_degrees for metric in positive_metrics])
    sigma_maximum = np.array([metric.sigma_max for metric in positive_metrics])
    sigma_minimum = np.array([metric.sigma_min for metric in positive_metrics])
    singular_axis.loglog(
        angles,
        sigma_maximum,
        marker="o",
        linewidth=2,
        label="sigma max",
    )
    singular_axis.loglog(
        angles,
        sigma_minimum,
        marker="o",
        linewidth=2,
        label="sigma min",
    )
    singular_axis.invert_xaxis()
    singular_axis.set_xlabel("|q2| approaching 0 (deg)")
    singular_axis.set_ylabel("singular value")
    singular_axis.set_title("Smallest singular value approaches zero")
    singular_axis.grid(True, which="both", alpha=0.3)
    singular_axis.legend(loc="best")

    required_speeds = np.array(
        [metric.required_joint_speed for metric in positive_metrics]
    )
    condition_numbers = np.array(
        [metric.condition_number for metric in positive_metrics]
    )
    speed_axis.loglog(
        angles,
        required_speeds,
        marker="o",
        linewidth=2.5,
        color="tab:red",
        label=f"||qdot|| for xdot={desired_velocity}",
    )
    speed_axis.loglog(
        angles,
        condition_numbers,
        marker="s",
        linestyle="--",
        linewidth=2,
        color="tab:purple",
        label="condition number",
    )
    speed_axis.invert_xaxis()
    speed_axis.set_xlabel("|q2| approaching 0 (deg)")
    speed_axis.set_ylabel("magnitude (log scale)")
    speed_axis.set_title("Inverse solution grows before exact singularity")
    speed_axis.grid(True, which="both", alpha=0.3)
    speed_axis.legend(loc="best", fontsize=8)

    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    if show:
        plt.show()
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--q1-deg", type=float, default=0.0)
    parser.add_argument("--vx", type=float, default=0.1)
    parser.add_argument("--vy", type=float, default=0.0)
    parser.add_argument("--link1", type=float, default=1.0)
    parser.add_argument("--link2", type=float, default=0.8)
    parser.add_argument(
        "--plot",
        type=Path,
        default=Path("outputs/lesson_09_singularity.png"),
    )
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    q1 = math.radians(args.q1_deg)
    desired_velocity = np.array([args.vx, args.vy], dtype=np.float64)
    sweep_angles = (60.0, 30.0, 20.0, 10.0, 5.0, 2.0, 1.0, 0.5, 0.2, 0.1, 0.0)
    metrics = analyze_angle_sweep(
        sweep_angles,
        desired_velocity,
        q1=q1,
        link1=args.link1,
        link2=args.link2,
    )

    print(f"desired endpoint velocity = {desired_velocity} m/s")
    print()
    print(" q2(deg)    det(J)  rank   sigma_min    condition     ||qdot||")
    for metric in metrics:
        condition = (
            "inf" if math.isinf(metric.condition_number)
            else f"{metric.condition_number:10.3f}"
        )
        speed = (
            "inf" if math.isinf(metric.required_joint_speed)
            else f"{metric.required_joint_speed:11.3f}"
        )
        print(
            f"{metric.q2_degrees:8.1f} "
            f"{metric.determinant:9.5f} "
            f"{metric.rank:5d} "
            f"{metric.sigma_min:11.6f} "
            f"{condition:>12} "
            f"{speed:>13}"
        )

    singular_jacobian = planar_jacobian(
        q1,
        0.0,
        args.link1,
        args.link2,
    )
    pinv_joint_velocity, achieved, residual = pseudoinverse_result(
        singular_jacobian,
        desired_velocity,
    )
    tangent_desired = np.array([0.0, 0.1])
    tangent_joint_velocity, tangent_achieved, tangent_residual = (
        pseudoinverse_result(singular_jacobian, tangent_desired)
    )
    print()
    print("At exact straight-arm singularity q2=0°:")
    print(f"J =\n{singular_jacobian}")
    print(f"rank(J) = {np.linalg.matrix_rank(singular_jacobian)}")
    print()
    print(f"unavailable desired velocity = {desired_velocity}")
    print(f"pinv qdot = {pinv_joint_velocity}")
    print(f"achieved = {achieved}, residual = {residual}")
    print()
    print(f"available tangent velocity = {tangent_desired}")
    print(f"pinv qdot = {tangent_joint_velocity}")
    print(
        f"achieved = {tangent_achieved}, residual = {tangent_residual}"
    )

    plot_singularity_analysis(
        metrics=metrics,
        desired_velocity=desired_velocity,
        q1=q1,
        link1=args.link1,
        link2=args.link2,
        path=args.plot,
        show=args.show,
    )
    print(f"plot: {args.plot}")


if __name__ == "__main__":
    main()

