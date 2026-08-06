"""Measure PPO training variability with multiple training seeds."""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from lessons.lesson_25_standard_pendulum.standard_pendulum import (
    StandardPPOResult,
    train_standard_ppo,
)


@dataclass(frozen=True)
class SeedRun:
    training_seed: int
    result: StandardPPOResult


@dataclass(frozen=True)
class MultiSeedResult:
    runs: tuple[SeedRun, ...]
    evaluation_seeds: tuple[int, ...]
    wall_seconds: float

    @property
    def final_means(self) -> NDArray[np.float64]:
        return np.asarray([run.result.after.mean_return for run in self.runs])

    @property
    def final_return_matrix(self) -> NDArray[np.float64]:
        return np.stack([run.result.after.returns for run in self.runs])

    @property
    def mean_across_training_seeds(self) -> float:
        return float(np.mean(self.final_means))

    @property
    def std_across_training_seeds(self) -> float:
        return float(np.std(self.final_means))

    @property
    def best_run(self) -> SeedRun:
        return self.runs[int(np.argmax(self.final_means))]

    @property
    def worst_run(self) -> SeedRun:
        return self.runs[int(np.argmin(self.final_means))]


def validate_training_seeds(training_seeds: Sequence[int]) -> tuple[int, ...]:
    seeds = tuple(int(seed) for seed in training_seeds)
    if len(seeds) < 2:
        raise ValueError("at least two training seeds are needed to measure variability")
    if len(set(seeds)) != len(seeds):
        raise ValueError("training seeds must be unique")
    return seeds


def train_multiple_seeds(
    training_seeds: Sequence[int] = (25, 26, 27),
    total_timesteps: int = 40_960,
    number_of_envs: int = 4,
    n_steps: int = 1024,
    n_epochs: int = 10,
    evaluation_episode_count: int = 5,
) -> MultiSeedResult:
    seeds = validate_training_seeds(training_seeds)
    start = time.perf_counter()
    runs = tuple(
        SeedRun(
            training_seed=seed,
            result=train_standard_ppo(
                total_timesteps=total_timesteps,
                number_of_envs=number_of_envs,
                seed=seed,
                n_steps=n_steps,
                n_epochs=n_epochs,
                evaluation_episode_count=evaluation_episode_count,
            ),
        )
        for seed in seeds
    )
    return MultiSeedResult(
        runs=runs,
        evaluation_seeds=tuple(range(1_000, 1_010)),
        wall_seconds=time.perf_counter() - start,
    )


def plot_result(result: MultiSeedResult, path: Path, show: bool = False) -> None:
    matplotlib_config = Path("outputs/.matplotlib")
    matplotlib_config.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_config))
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(15, 10))
    curve_axis, final_axis, matrix_axis, trace_axis = axes.flat

    for run in result.runs:
        curve_axis.plot(
            run.result.evaluation_timesteps,
            run.result.evaluation_means,
            marker="o",
            linewidth=1.8,
            label=f"training seed {run.training_seed}",
        )
    curve_axis.set_title("Same algorithm, different training randomness")
    curve_axis.set_xlabel("environment transitions")
    curve_axis.set_ylabel("mean return on fixed evaluation seeds")
    curve_axis.grid(True, alpha=0.3)
    curve_axis.legend()

    seed_labels = [str(run.training_seed) for run in result.runs]
    final_axis.bar(seed_labels, result.final_means, color="tab:blue", alpha=0.8)
    final_axis.axhline(
        result.mean_across_training_seeds,
        color="black",
        linestyle="--",
        label=f"mean={result.mean_across_training_seeds:.1f}",
    )
    final_axis.set_title("Report every run, not only the best one")
    final_axis.set_xlabel("training seed")
    final_axis.set_ylabel("final mean return (closer to 0 is better)")
    final_axis.grid(True, axis="y", alpha=0.3)
    final_axis.legend()

    image = matrix_axis.imshow(result.final_return_matrix, aspect="auto", cmap="viridis")
    matrix_axis.set_title("Each cell is one deterministic evaluation episode")
    matrix_axis.set_xlabel("fixed evaluation seed")
    matrix_axis.set_ylabel("training seed")
    matrix_axis.set_xticks(range(len(result.evaluation_seeds)), result.evaluation_seeds, rotation=45)
    matrix_axis.set_yticks(range(len(result.runs)), seed_labels)
    figure.colorbar(image, ax=matrix_axis, label="episode return")

    for run, color, label in (
        (result.best_run, "tab:green", "best training run"),
        (result.worst_run, "tab:red", "worst training run"),
    ):
        trace = run.result.after.trace
        trace_axis.plot(
            trace.times,
            trace.observations[:, 0],
            color=color,
            linewidth=2,
            label=f"{label}: seed {run.training_seed}",
        )
    trace_axis.axhline(1.0, color="black", linestyle="--", label="upright target")
    trace_axis.set_title(f"Same evaluation episode: seed {result.evaluation_seeds[0]}")
    trace_axis.set_xlabel("time (s)")
    trace_axis.set_ylabel("cos(theta)")
    trace_axis.grid(True, alpha=0.3)
    trace_axis.legend()

    figure.suptitle(
        f"PPO reproducibility: {len(result.runs)} training seeds in {result.wall_seconds:.1f} s",
        fontsize=14,
    )
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    if show:
        plt.show()
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[25, 26, 27])
    parser.add_argument("--timesteps", type=int, default=40_960)
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument(
        "--plot",
        type=Path,
        default=Path("outputs/lesson_26_multi_seed_evaluation.png"),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("outputs/lesson_26_best_ppo.zip"),
    )
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = train_multiple_seeds(args.seeds, args.timesteps, args.envs)
    plot_result(result, args.plot, args.show)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    result.best_run.result.model.save(str(args.checkpoint))

    print("Fixed evaluation protocol:")
    print(f"  training seeds: {[run.training_seed for run in result.runs]}")
    print(f"  evaluation seeds for every model: {list(result.evaluation_seeds)}")
    print(f"  evaluation episodes per trained model: {len(result.evaluation_seeds)}")
    print("\nFinal deterministic evaluation (closer to 0 is better):")
    for run in result.runs:
        print(
            f"  training seed {run.training_seed}:"
            f" {run.result.after.mean_return:+.1f} ± {run.result.after.std_return:.1f}"
        )
    print(
        f"  across training seeds: {result.mean_across_training_seeds:+.1f}"
        f" ± {result.std_across_training_seeds:.1f}"
    )
    print(
        f"  best/worst training seed: {result.best_run.training_seed}/"
        f"{result.worst_run.training_seed}"
    )
    print(f"  total CPU wall time: {result.wall_seconds:.2f} s")
    print(f"  plot: {args.plot}")
    print(f"  best checkpoint: {args.checkpoint}")


if __name__ == "__main__":
    main()
