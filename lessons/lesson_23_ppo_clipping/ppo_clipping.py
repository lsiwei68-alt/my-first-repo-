"""Visualize PPO clipping with real action samples from lesson 22."""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class PolicySample:
    name: str
    action: float
    old_mean: float
    advantage: float


POSITIVE_SAMPLE = PolicySample(
    name="better-than-expected sample",
    action=0.5393486261,
    old_mean=0.0,
    advantage=0.357855,
)
NEGATIVE_SAMPLE = PolicySample(
    name="worse-than-expected sample",
    action=-0.4425411701,
    old_mean=0.0,
    advantage=-0.849061,
)
ACTION_STANDARD_DEVIATION = 0.35


def normal_density(
    value: float | NDArray[np.float64],
    mean: float | NDArray[np.float64],
    standard_deviation: float,
) -> float | NDArray[np.float64]:
    if standard_deviation <= 0:
        raise ValueError("standard_deviation must be positive")
    difference = (np.asarray(value) - np.asarray(mean)) / standard_deviation
    density = np.exp(-0.5 * difference**2) / (
        standard_deviation * math.sqrt(2.0 * math.pi)
    )
    return float(density) if density.ndim == 0 else density.astype(np.float64)


def probability_ratio(
    action: float,
    old_mean: float,
    new_mean: float | NDArray[np.float64],
    standard_deviation: float = ACTION_STANDARD_DEVIATION,
) -> float | NDArray[np.float64]:
    """Return pi_new(action|obs) / pi_old(action|obs)."""

    old_density = normal_density(action, old_mean, standard_deviation)
    new_density = normal_density(action, new_mean, standard_deviation)
    ratio = np.asarray(new_density) / float(old_density)
    return float(ratio) if ratio.ndim == 0 else ratio.astype(np.float64)


def clipped_surrogate(
    ratio: float | NDArray[np.float64],
    advantage: float,
    clip_epsilon: float = 0.2,
) -> float | NDArray[np.float64]:
    """PPO's per-sample min(r*A, clip(r)*A) objective."""

    if not 0.0 < clip_epsilon < 1.0:
        raise ValueError("clip_epsilon must be in (0, 1)")
    ratio_array = np.asarray(ratio, dtype=np.float64)
    ordinary = ratio_array * advantage
    clipped = np.clip(
        ratio_array,
        1.0 - clip_epsilon,
        1.0 + clip_epsilon,
    ) * advantage
    objective = np.minimum(ordinary, clipped)
    return float(objective) if objective.ndim == 0 else objective


def sample_table(
    samples: tuple[PolicySample, ...],
    candidate_means: tuple[float, ...],
) -> list[tuple[str, float, float, float, float]]:
    rows: list[tuple[str, float, float, float, float]] = []
    for sample in samples:
        for new_mean in candidate_means:
            ratio = float(
                probability_ratio(sample.action, sample.old_mean, new_mean)
            )
            rows.append(
                (
                    sample.name,
                    new_mean,
                    ratio,
                    ratio * sample.advantage,
                    float(clipped_surrogate(ratio, sample.advantage)),
                )
            )
    return rows


def plot_clipping(
    path: Path,
    clip_epsilon: float = 0.2,
    show: bool = False,
) -> None:
    matplotlib_config = Path("outputs/.matplotlib")
    matplotlib_config.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_config))
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(15, 10))
    density_axis, ratio_axis, positive_axis, negative_axis = axes.flat
    action_grid = np.linspace(-1.1, 1.1, 500)
    for mean, color, label in (
        (0.0, "black", "old mean=0.00"),
        (0.05, "tab:green", "small change: new mean=0.05"),
        (0.30, "tab:red", "large reuse: new mean=0.30"),
    ):
        density_axis.plot(
            action_grid,
            normal_density(action_grid, mean, ACTION_STANDARD_DEVIATION),
            color=color,
            linewidth=2.2,
            label=label,
        )
    density_axis.axvline(
        POSITIVE_SAMPLE.action,
        color="tab:blue",
        linestyle="--",
        label=f"saved action={POSITIVE_SAMPLE.action:.3f}",
    )
    density_axis.set_title("The saved action came from the old distribution")
    density_axis.set_xlabel("continuous raw action")
    density_axis.set_ylabel("probability density")
    density_axis.grid(True, alpha=0.3)
    density_axis.legend(fontsize=8)

    new_means = np.linspace(-0.15, 0.65, 500)
    positive_ratios = np.asarray(
        probability_ratio(POSITIVE_SAMPLE.action, 0.0, new_means)
    )
    negative_ratios = np.asarray(
        probability_ratio(NEGATIVE_SAMPLE.action, 0.0, new_means)
    )
    ratio_axis.plot(new_means, positive_ratios, linewidth=2.3, label="action=+0.539")
    ratio_axis.plot(new_means, negative_ratios, linewidth=2.3, label="action=-0.443")
    ratio_axis.axhline(1.0 - clip_epsilon, color="gray", linestyle="--", label="lower=0.8")
    ratio_axis.axhline(1.0 + clip_epsilon, color="black", linestyle="--", label="upper=1.2")
    ratio_axis.set_title("One network change affects saved actions differently")
    ratio_axis.set_xlabel("candidate new mean at this observation")
    ratio_axis.set_ylabel("new density / old density")
    ratio_axis.grid(True, alpha=0.3)
    ratio_axis.legend(fontsize=8)

    positive_axis.plot(
        new_means,
        positive_ratios * POSITIVE_SAMPLE.advantage,
        linewidth=2.2,
        label="unclipped ratio × positive A",
    )
    positive_axis.plot(
        new_means,
        clipped_surrogate(
            positive_ratios,
            POSITIVE_SAMPLE.advantage,
            clip_epsilon,
        ),
        linewidth=2.4,
        label="PPO clipped objective",
    )
    positive_axis.set_title("Positive A: no extra reward above ratio 1.2")
    positive_axis.set_xlabel("candidate new mean")
    positive_axis.set_ylabel("per-sample objective")
    positive_axis.grid(True, alpha=0.3)
    positive_axis.legend(fontsize=8)

    negative_axis.plot(
        new_means,
        negative_ratios * NEGATIVE_SAMPLE.advantage,
        linewidth=2.2,
        label="unclipped ratio × negative A",
    )
    negative_axis.plot(
        new_means,
        clipped_surrogate(
            negative_ratios,
            NEGATIVE_SAMPLE.advantage,
            clip_epsilon,
        ),
        linewidth=2.4,
        label="PPO clipped objective",
    )
    negative_axis.set_title("Negative A: no extra reward below ratio 0.8")
    negative_axis.set_xlabel("candidate new mean")
    negative_axis.set_ylabel("per-sample objective")
    negative_axis.grid(True, alpha=0.3)
    negative_axis.legend(fontsize=8)

    figure.suptitle("PPO clipping limits benefit from overusing one old batch", fontsize=14)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    if show:
        plt.show()
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip-epsilon", type=float, default=0.2)
    parser.add_argument("--plot", type=Path, default=Path("outputs/lesson_23_ppo_clipping.png"))
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = sample_table(
        (POSITIVE_SAMPLE, NEGATIVE_SAMPLE),
        (0.0, 0.05, 0.30),
    )
    print("Saved samples from lesson 22 update 0:")
    print("  positive: action=+0.539, old mean=0.000, normalized A=+0.358")
    print("  negative: action=-0.443, old mean=0.000, normalized A=-0.849")
    print("\nnew/old probability-density ratios and objectives:")
    print(" sample       new mean   ratio   ratio*A   PPO clipped")
    for name, new_mean, ratio, ordinary, clipped in rows:
        short_name = "positive A" if name == POSITIVE_SAMPLE.name else "negative A"
        print(
            f" {short_name:10s}  {new_mean:+8.2f}  {ratio:6.3f}"
            f"  {ordinary:+8.3f}  {clipped:+11.3f}"
        )
    positive_ratio = float(probability_ratio(POSITIVE_SAMPLE.action, 0.0, 0.05))
    print("\nConcrete reading:")
    print(
        f"  moving mean only 0.00 -> 0.05 makes action +0.539"
        f" {positive_ratio:.3f}x as likely"
    )
    print("  with epsilon=0.2, positive-A benefit is capped once ratio exceeds 1.2")
    print("  clipping constrains a probability ratio, not the action value itself")
    plot_clipping(args.plot, args.clip_epsilon, args.show)
    print(f"  plot: {args.plot}")


if __name__ == "__main__":
    main()
