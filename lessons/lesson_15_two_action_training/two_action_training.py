"""Train one probability to choose the better of two pendulum actions."""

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
class TrainingHistory:
    probabilities: NDArray[np.float64]
    mean_scores: NDArray[np.float64]
    good_action_fractions: NDArray[np.float64]
    gradients: NDArray[np.float64]
    bad_action_score: float
    good_action_score: float


def sigmoid(value: float) -> float:
    """Convert an unrestricted parameter into a probability in (0, 1)."""

    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1.0 + exponential)


def train_two_action_policy(
    bad_action_score: float,
    good_action_score: float,
    iterations: int = 30,
    batch_size: int = 64,
    learning_rate: float = 0.5,
    score_noise: float = 0.2,
    seed: int = 7,
) -> TrainingHistory:
    """Train P(good action) with a one-parameter policy-gradient update."""

    if iterations <= 0 or batch_size <= 0:
        raise ValueError("iterations and batch_size must be positive")
    if learning_rate <= 0 or score_noise < 0:
        raise ValueError("learning_rate must be positive and score_noise nonnegative")

    generator = np.random.default_rng(seed)
    policy_parameter = 0.0  # sigmoid(0) = 0.5
    probabilities = [sigmoid(policy_parameter)]
    mean_scores: list[float] = []
    good_action_fractions: list[float] = []
    gradients: list[float] = []

    for _ in range(iterations):
        probability_good = sigmoid(policy_parameter)
        chose_good = generator.random(batch_size) < probability_good
        scores = np.where(chose_good, good_action_score, bad_action_score)
        if score_noise > 0:
            scores = scores + generator.normal(0.0, score_noise, batch_size)

        # Compare each trial with this batch's ordinary score.
        ordinary_score = float(np.mean(scores))
        relative_scores = scores - ordinary_score

        # For a Bernoulli policy, this tells the probability knob which way to turn.
        gradient = float(
            np.mean(relative_scores * (chose_good.astype(float) - probability_good))
        )
        policy_parameter += learning_rate * gradient

        mean_scores.append(ordinary_score)
        good_action_fractions.append(float(np.mean(chose_good)))
        gradients.append(gradient)
        probabilities.append(sigmoid(policy_parameter))

    return TrainingHistory(
        probabilities=np.asarray(probabilities),
        mean_scores=np.asarray(mean_scores),
        good_action_fractions=np.asarray(good_action_fractions),
        gradients=np.asarray(gradients),
        bad_action_score=float(bad_action_score),
        good_action_score=float(good_action_score),
    )


def configure_matplotlib(show: bool) -> None:
    matplotlib_config = Path("outputs/.matplotlib")
    matplotlib_config.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_config))
    import matplotlib

    if not show:
        matplotlib.use("Agg")


def plot_training(
    history: TrainingHistory,
    path: Path,
    show: bool = False,
) -> None:
    configure_matplotlib(show)
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(18, 5.8))
    score_axis, probability_axis, batch_axis = axes

    score_axis.bar(
        ["reverse first\naction=-1", "toward target\naction=+1"],
        [history.bad_action_score, history.good_action_score],
        color=["tab:red", "tab:green"],
    )
    score_axis.set_ylabel("discounted episode score")
    score_axis.set_title("First measure which action works better")
    score_axis.grid(True, axis="y", alpha=0.3)

    updates = np.arange(len(history.probabilities))
    probability_axis.plot(
        updates,
        history.probabilities,
        marker="o",
        linewidth=2.5,
        color="tab:green",
    )
    probability_axis.axhline(0.5, color="black", linestyle="--", linewidth=1)
    probability_axis.set_ylim(0.0, 1.02)
    probability_axis.set_xlabel("training update")
    probability_axis.set_ylabel("P(action=+1)")
    probability_axis.set_title("The policy learns to prefer the better action")
    probability_axis.grid(True, alpha=0.3)

    batch_updates = np.arange(1, len(history.mean_scores) + 1)
    batch_axis.plot(
        batch_updates,
        history.mean_scores,
        linewidth=2.2,
        label="mean score in sampled batch",
    )
    batch_axis.plot(
        batch_updates,
        history.good_action_fractions * history.good_action_score
        + (1.0 - history.good_action_fractions) * history.bad_action_score,
        linewidth=1.5,
        linestyle="--",
        label="score explained by sampled actions",
    )
    batch_axis.set_xlabel("training update")
    batch_axis.set_ylabel("batch score")
    batch_axis.set_title("More good actions raise average performance")
    batch_axis.grid(True, alpha=0.3)
    batch_axis.legend(fontsize=8)

    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    if show:
        plt.show()
    plt.close(figure)


def animate_training(history: TrainingHistory, path: Path) -> None:
    """Create a small GIF showing the policy probability changing."""

    configure_matplotlib(show=False)
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    figure, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    bar_axis, curve_axis = axes

    def draw(frame: int) -> None:
        bar_axis.clear()
        curve_axis.clear()
        probability_good = history.probabilities[frame]
        bar_axis.bar(
            ["reverse -1", "toward +1"],
            [1.0 - probability_good, probability_good],
            color=["tab:red", "tab:green"],
        )
        bar_axis.set_ylim(0.0, 1.0)
        bar_axis.set_ylabel("action probability")
        bar_axis.set_title(f"update {frame}: choose toward={probability_good:.1%}")

        updates = np.arange(frame + 1)
        curve_axis.plot(
            updates,
            history.probabilities[: frame + 1],
            color="tab:green",
            marker="o",
            linewidth=2,
        )
        curve_axis.axhline(0.5, color="black", linestyle="--", linewidth=1)
        curve_axis.set_xlim(0, len(history.probabilities) - 1)
        curve_axis.set_ylim(0.0, 1.0)
        curve_axis.set_xlabel("training update")
        curve_axis.set_ylabel("P(toward action)")
        curve_axis.grid(True, alpha=0.3)

    animation = FuncAnimation(
        figure,
        draw,
        frames=len(history.probabilities),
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
        default=Path("outputs/lesson_15_two_action_training.png"),
    )
    parser.add_argument(
        "--animation",
        type=Path,
        default=Path("outputs/lesson_15_two_action_training.gif"),
    )
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    reverse_score = evaluate_first_action(-1.0).q_value
    toward_score = evaluate_first_action(1.0).q_value
    history = train_two_action_policy(
        bad_action_score=reverse_score,
        good_action_score=toward_score,
        iterations=args.iterations,
        seed=args.seed,
    )

    print("Robot trial definition:")
    print("  action -1: first push away from the 60 degree target, then use expert")
    print("  action +1: first push toward the target, then use expert")
    print(f"reverse-action episode score = {reverse_score:.3f}")
    print(f"toward-action episode score  = {toward_score:.3f}")
    print()
    print(f"before training: P(toward action) = {history.probabilities[0]:.1%}")
    for update in (1, 5, 10, 20, args.iterations):
        if update <= args.iterations:
            print(
                f"after update {update:2d}: P(toward action) = "
                f"{history.probabilities[update]:.1%}"
            )
    print(
        f"expected score rose from "
        f"{0.5 * (reverse_score + toward_score):.3f} to "
        f"{(1-history.probabilities[-1])*reverse_score + history.probabilities[-1]*toward_score:.3f}"
    )

    plot_training(history, args.plot, show=args.show)
    animate_training(history, args.animation)
    print(f"plot: {args.plot}")
    print(f"animation: {args.animation}")


if __name__ == "__main__":
    main()
