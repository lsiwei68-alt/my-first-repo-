"""Compare pseudoinverse and damped least-squares velocity IK."""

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

Matrix = NDArray[np.float64]
Vector = NDArray[np.float64]


@dataclass(frozen=True)
class SolverResult:
    joint_velocity: Vector
    achieved_velocity: Vector
    residual: Vector

    @property
    def joint_speed(self) -> float:
        return float(np.linalg.norm(self.joint_velocity))

    @property
    def residual_norm(self) -> float:
        return float(np.linalg.norm(self.residual))


@dataclass(frozen=True)
class AngleComparison:
    q2_degrees: float
    sigma_min: float
    pseudoinverse: SolverResult
    damped: dict[float, SolverResult]


def solve_pseudoinverse(jacobian: Matrix, desired_velocity: Vector) -> SolverResult:
    """Return the minimum-norm least-squares pseudoinverse solution."""

    joint_velocity = np.linalg.pinv(jacobian) @ desired_velocity
    achieved_velocity = jacobian @ joint_velocity
    return SolverResult(
        joint_velocity=joint_velocity,
        achieved_velocity=achieved_velocity,
        residual=desired_velocity - achieved_velocity,
    )


def solve_damped_least_squares(
    jacobian: Matrix,
    desired_velocity: Vector,
    damping: float,
) -> SolverResult:
    """Minimize ||J qdot - xdot||^2 + damping^2 ||qdot||^2."""

    if jacobian.ndim != 2:
        raise ValueError("jacobian must be a matrix")
    if desired_velocity.shape != (jacobian.shape[0],):
        raise ValueError("desired_velocity size must match Jacobian rows")
    if damping <= 0:
        raise ValueError("damping must be positive")

    joint_dimension = jacobian.shape[1]
    normal_matrix = (
        jacobian.T @ jacobian
        + damping**2 * np.eye(joint_dimension, dtype=np.float64)
    )
    joint_velocity = np.linalg.solve(
        normal_matrix,
        jacobian.T @ desired_velocity,
    )
    achieved_velocity = jacobian @ joint_velocity
    return SolverResult(
        joint_velocity=joint_velocity,
        achieved_velocity=achieved_velocity,
        residual=desired_velocity - achieved_velocity,
    )


def inverse_singular_gain(singular_values: Vector) -> Vector:
    """Return 1/sigma, using infinity at sigma=0 for illustration."""

    return np.divide(
        1.0,
        singular_values,
        out=np.full_like(singular_values, np.inf),
        where=singular_values > 0,
    )


def damped_singular_gain(singular_values: Vector, damping: float) -> Vector:
    """Return the DLS SVD filter sigma/(sigma^2+damping^2)."""

    if damping <= 0:
        raise ValueError("damping must be positive")
    return singular_values / (singular_values**2 + damping**2)


def compare_angle_sweep(
    q2_degrees: Sequence[float],
    desired_velocity: Vector,
    dampings: Sequence[float],
    q1: float = 0.0,
    link1: float = 1.0,
    link2: float = 0.8,
) -> list[AngleComparison]:
    comparisons: list[AngleComparison] = []
    for angle in q2_degrees:
        jacobian = planar_jacobian(
            q1,
            math.radians(angle),
            link1,
            link2,
        )
        sigma_min = float(np.linalg.svd(jacobian, compute_uv=False)[-1])
        comparisons.append(
            AngleComparison(
                q2_degrees=float(angle),
                sigma_min=sigma_min,
                pseudoinverse=solve_pseudoinverse(jacobian, desired_velocity),
                damped={
                    damping: solve_damped_least_squares(
                        jacobian,
                        desired_velocity,
                        damping,
                    )
                    for damping in dampings
                },
            )
        )
    return comparisons


def plot_comparison(
    comparisons: Sequence[AngleComparison],
    dampings: Sequence[float],
    path: Path,
    show: bool = False,
) -> None:
    """Plot speed-error tradeoff and the SVD filter behind DLS."""

    matplotlib_config = Path("outputs/.matplotlib")
    matplotlib_config.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_config))

    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    positive = [item for item in comparisons if item.q2_degrees > 0]
    angles = np.array([item.q2_degrees for item in positive])

    figure, axes = plt.subplots(1, 3, figsize=(18, 6))
    speed_axis, error_axis, gain_axis = axes

    pinv_speeds = np.array([item.pseudoinverse.joint_speed for item in positive])
    speed_axis.loglog(
        angles,
        pinv_speeds,
        color="black",
        linewidth=2.5,
        marker="o",
        label="pseudoinverse",
    )
    for damping in dampings:
        speeds = np.array([item.damped[damping].joint_speed for item in positive])
        speed_axis.loglog(
            angles,
            speeds,
            linewidth=2,
            marker="o",
            label=f"DLS lambda={damping:g}",
        )
    speed_axis.invert_xaxis()
    speed_axis.set_xlabel("|q2| approaching 0 (deg)")
    speed_axis.set_ylabel("||qdot|| (rad/s)")
    speed_axis.set_title("Damping prevents joint-speed blow-up")
    speed_axis.grid(True, which="both", alpha=0.3)
    speed_axis.legend(fontsize=8)

    pinv_errors = np.array(
        [max(item.pseudoinverse.residual_norm, 1e-16) for item in positive]
    )
    error_axis.loglog(
        angles,
        pinv_errors,
        color="black",
        linewidth=2.5,
        marker="o",
        label="pseudoinverse",
    )
    for damping in dampings:
        errors = np.array(
            [max(item.damped[damping].residual_norm, 1e-16) for item in positive]
        )
        error_axis.loglog(
            angles,
            errors,
            linewidth=2,
            marker="o",
            label=f"DLS lambda={damping:g}",
        )
    error_axis.invert_xaxis()
    error_axis.set_xlabel("|q2| approaching 0 (deg)")
    error_axis.set_ylabel("||desired - achieved|| (m/s)")
    error_axis.set_title("The price is Cartesian velocity error")
    error_axis.grid(True, which="both", alpha=0.3)
    error_axis.legend(fontsize=8)

    sigma = np.logspace(-4, 1, 500)
    gain_axis.loglog(
        sigma,
        inverse_singular_gain(sigma),
        color="black",
        linewidth=2.5,
        label="pseudoinverse 1/sigma",
    )
    for damping in dampings:
        gain_axis.loglog(
            sigma,
            damped_singular_gain(sigma, damping),
            linewidth=2,
            label=f"DLS lambda={damping:g}",
        )
        gain_axis.axvline(damping, color="gray", linewidth=0.6, alpha=0.4)
    gain_axis.set_xlabel("singular value sigma")
    gain_axis.set_ylabel("inverse gain")
    gain_axis.set_title("DLS suppresses weak singular directions")
    gain_axis.grid(True, which="both", alpha=0.3)
    gain_axis.legend(fontsize=8)

    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    if show:
        plt.show()
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vx", type=float, default=0.1)
    parser.add_argument("--vy", type=float, default=0.0)
    parser.add_argument("--q1-deg", type=float, default=0.0)
    parser.add_argument(
        "--plot",
        type=Path,
        default=Path("outputs/lesson_10_damped_least_squares.png"),
    )
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    desired_velocity = np.array([args.vx, args.vy], dtype=np.float64)
    dampings = (0.01, 0.05, 0.2)
    angles = (60.0, 30.0, 20.0, 10.0, 5.0, 2.0, 1.0, 0.5, 0.2, 0.1, 0.0)
    comparisons = compare_angle_sweep(
        angles,
        desired_velocity,
        dampings,
        q1=math.radians(args.q1_deg),
    )

    print(f"desired endpoint velocity = {desired_velocity} m/s")
    print()
    print(" q2    sigma_min | pinv: speed,error | DLS lambda=0.01 / 0.05 / 0.2")
    for item in comparisons:
        damped_text = " | ".join(
            f"{item.damped[value].joint_speed:7.3f},"
            f"{item.damped[value].residual_norm:7.4f}"
            for value in dampings
        )
        print(
            f"{item.q2_degrees:5.1f}  {item.sigma_min:10.6f} | "
            f"{item.pseudoinverse.joint_speed:7.3f},"
            f"{item.pseudoinverse.residual_norm:7.4f} | {damped_text}"
        )

    example = next(item for item in comparisons if item.q2_degrees == 1.0)
    print("\nConcrete comparison at q2=1 degree:")
    print(f"pseudoinverse qdot = {example.pseudoinverse.joint_velocity}")
    for damping in dampings:
        result = example.damped[damping]
        print(
            f"DLS lambda={damping:g}: qdot={result.joint_velocity}, "
            f"achieved={result.achieved_velocity}, residual={result.residual}"
        )

    plot_comparison(comparisons, dampings, args.plot, show=args.show)
    print(f"\nplot: {args.plot}")


if __name__ == "__main__":
    main()
