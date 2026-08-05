"""Move a Gaussian policy toward better continuous pendulum actions."""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from lessons.lesson_14_value_advantage.value_advantage import evaluate_first_action


@dataclass(frozen=True)
class ContinuousTrainingHistory:
    means: NDArray[np.float64]
    batch_mean_scores: NDArray[np.float64]
    batch_mean_actions: NDArray[np.float64]
    gradients: NDArray[np.float64]
    action_standard_deviation: float
    action_grid: NDArray[np.float64]
    score_grid: NDArray[np.float64]


def build_score_curve(samples: int = 81) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Measure long-term score for continuous first actions in the real environment."""

    if samples < 3:
        raise ValueError("samples must be at least 3")
    actions = np.linspace(-1.0, 1.0, samples)
    scores = np.array([evaluate_first_action(action).q_value for action in actions])
    return actions, scores


def lookup_scores(
    actions: NDArray[np.float64],
    action_grid: NDArray[np.float64],
    score_grid: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Interpolate scores already measured from the dynamics environment."""

    if action_grid.shape != score_grid.shape or action_grid.ndim != 1:
        raise ValueError("action_grid and score_grid must be matching vectors")
    clipped_actions = np.clip(actions, action_grid[0], action_grid[-1])
    return np.interp(clipped_actions, action_grid, score_grid)


def train_continuous_policy(
    action_grid: NDArray[np.float64],
    score_grid: NDArray[np.float64],
    iterations: int = 30,
    batch_size: int = 128,
    learning_rate: float = 0.18,
    action_standard_deviation: float = 0.35,
    score_noise: float = 0.1,
    seed: int = 7,
) -> ContinuousTrainingHistory:
    """Train the mean of a Gaussian action policy with fixed exploration width."""

    if iterations <= 0 or batch_size <= 0:
        raise ValueError("iterations and batch_size must be positive")
    if learning_rate <= 0 or action_standard_deviation <= 0 or score_noise < 0:
        raise ValueError("learning rate and std must be positive; noise nonnegative")

    generator = np.random.default_rng(seed)
    mean = 0.0
    means = [mean]
    batch_mean_scores: list[float] = []
    batch_mean_actions: list[float] = []
    gradients: list[float] = []

    for _ in range(iterations):
        raw_actions = generator.normal(mean, action_standard_deviation, batch_size)
        applied_actions = np.clip(raw_actions, -1.0, 1.0)
        scores = lookup_scores(applied_actions, action_grid, score_grid)
        if score_noise > 0:
            scores = scores + generator.normal(0.0, score_noise, batch_size)

        ordinary_score = float(np.mean(scores))
        relative_scores = scores - ordinary_score
        direction_from_mean = (
            raw_actions - mean
        ) / action_standard_deviation**2
        gradient = float(np.mean(relative_scores * direction_from_mean))
        mean = float(np.clip(mean + learning_rate * gradient, -1.0, 1.0))

        means.append(mean)
        batch_mean_scores.append(ordinary_score)
        batch_mean_actions.append(float(np.mean(applied_actions)))
        gradients.append(gradient)

    return ContinuousTrainingHistory(
        means=np.asarray(means),
        batch_mean_scores=np.asarray(batch_mean_scores),
        batch_mean_actions=np.asarray(batch_mean_actions),
        gradients=np.asarray(gradients),
        action_standard_deviation=float(action_standard_deviation),
        action_grid=action_grid.copy(),
        score_grid=score_grid.copy(),
    )


def configure_matplotlib(show: bool) -> None:
    matplotlib_config = Path("outputs/.matplotlib")
    matplotlib_config.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_config))
    import matplotlib

    if not show:
        matplotlib.use("Agg")


def normal_density(
    actions: NDArray[np.float64],
    mean: float,
    standard_deviation: float,
) -> NDArray[np.float64]:
    coefficient = 1.0 / (standard_deviation * math.sqrt(2.0 * math.pi))
    return coefficient * np.exp(
        -0.5 * ((actions - mean) / standard_deviation) ** 2
    )


def plot_training(
    history: ContinuousTrainingHistory,
    path: Path,
    show: bool = False,
) -> None:
    configure_matplotlib(show)
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(18, 5.8))
    landscape_axis, distribution_axis, learning_axis = axes

    landscape_axis.plot(
        history.action_grid,
        history.score_grid,
        linewidth=2.5,
        color="tab:blue",
    )
    landscape_axis.scatter(
        [history.means[0], history.means[-1]],
        lookup_scores(
            np.array([history.means[0], history.means[-1]]),
            history.action_grid,
            history.score_grid,
        ),
        color=["black", "tab:green"],
        s=90,
        label="policy mean: before / after",
    )
    landscape_axis.set_xlabel("continuous first action")
    landscape_axis.set_ylabel("discounted episode score")
    landscape_axis.set_title("The environment supplies a score landscape")
    landscape_axis.grid(True, alpha=0.3)
    landscape_axis.legend(fontsize=8)

    density_actions = np.linspace(-1.5, 1.5, 500)
    checkpoints = [0, min(5, len(history.means) - 1), len(history.means) - 1]
    for checkpoint, color in zip(checkpoints, ["black", "tab:orange", "tab:green"]):
        mean = history.means[checkpoint]
        distribution_axis.plot(
            density_actions,
            normal_density(
                density_actions,
                mean,
                history.action_standard_deviation,
            ),
            color=color,
            linewidth=2.5,
            label=f"update {checkpoint}: mean={mean:.2f}",
        )
    distribution_axis.axvline(-1.0, color="gray", linestyle="--", linewidth=1)
    distribution_axis.axvline(1.0, color="gray", linestyle="--", linewidth=1)
    distribution_axis.set_xlabel("sampled action before clipping")
    distribution_axis.set_ylabel("relative sampling density")
    distribution_axis.set_title("Exploration distribution shifts toward good actions")
    distribution_axis.grid(True, alpha=0.3)
    distribution_axis.legend(fontsize=8)

    updates = np.arange(len(history.means))
    learning_axis.plot(
        updates,
        history.means,
        marker="o",
        linewidth=2.5,
        color="tab:green",
        label="policy mean",
    )
    learning_axis.plot(
        np.arange(1, len(history.batch_mean_actions) + 1),
        history.batch_mean_actions,
        linewidth=1.5,
        alpha=0.8,
        label="sampled batch mean action",
    )
    learning_axis.axhline(1.0, color="gray", linestyle="--", linewidth=1)
    learning_axis.set_ylim(-0.1, 1.1)
    learning_axis.set_xlabel("training update")
    learning_axis.set_ylabel("action")
    learning_axis.set_title("Training changes the usual action")
    learning_axis.grid(True, alpha=0.3)
    learning_axis.legend(fontsize=8)

    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    if show:
        plt.show()
    plt.close(figure)


def animate_distribution(
    history: ContinuousTrainingHistory,
    path: Path,
) -> None:
    configure_matplotlib(show=False)
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    figure, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    distribution_axis, mean_axis = axes
    density_actions = np.linspace(-1.5, 1.5, 400)

    def draw(frame: int) -> None:
        distribution_axis.clear()
        mean_axis.clear()
        mean = history.means[frame]
        distribution_axis.plot(
            density_actions,
            normal_density(
                density_actions,
                mean,
                history.action_standard_deviation,
            ),
            color="tab:green",
            linewidth=3,
        )
        distribution_axis.axvline(mean, color="black", linestyle="--")
        distribution_axis.axvline(-1.0, color="gray", linewidth=1)
        distribution_axis.axvline(1.0, color="gray", linewidth=1)
        distribution_axis.set_xlim(-1.5, 1.5)
        distribution_axis.set_ylim(0.0, 1.3)
        distribution_axis.set_xlabel("sampled continuous action")
        distribution_axis.set_title(f"update {frame}: mean={mean:.2f}")

        mean_axis.plot(
            np.arange(frame + 1),
            history.means[: frame + 1],
            color="tab:green",
            marker="o",
            linewidth=2,
        )
        mean_axis.set_xlim(0, len(history.means) - 1)
        mean_axis.set_ylim(-0.1, 1.1)
        mean_axis.set_xlabel("training update")
        mean_axis.set_ylabel("policy mean action")
        mean_axis.grid(True, alpha=0.3)

    animation = FuncAnimation(
        figure,
        draw,
        frames=len(history.means),
        interval=250,
        repeat=True,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    animation.save(path, writer=PillowWriter(fps=4))
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--plot",
        type=Path,
        default=Path("outputs/lesson_16_continuous_action.png"),
    )
    parser.add_argument(
        "--animation",
        type=Path,
        default=Path("outputs/lesson_16_continuous_action.gif"),
    )
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    action_grid, score_grid = build_score_curve()
    history = train_continuous_policy(
        action_grid,
        score_grid,
        iterations=args.iterations,
        seed=args.seed,
    )

    initial_score = float(lookup_scores(np.array([history.means[0]]), action_grid, score_grid)[0])
    final_score = float(lookup_scores(np.array([history.means[-1]]), action_grid, score_grid)[0])
    print("Policy: sample action ~ Normal(mean, 0.35), then clip to [-1, 1]")
    print(f"initial mean action = {history.means[0]:.3f}, score at mean = {initial_score:.3f}")
    for update in (1, 5, 10, 20, args.iterations):
        if update <= args.iterations:
            print(f"after update {update:2d}: mean action = {history.means[update]:.3f}")
    print(f"final score at mean = {final_score:.3f}")

    plot_training(history, args.plot, show=args.show)
    animate_distribution(history, args.animation)
    print(f"plot: {args.plot}")
    print(f"animation: {args.animation}")


if __name__ == "__main__":
    main()
