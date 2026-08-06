"""Parse the remote RSL-RL console log and plot G1 learning progress."""

from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


@dataclass(frozen=True)
class TrainingPoint:
    iteration: int
    total_timesteps: int
    computation_steps_per_second: float
    mean_reward: float
    mean_episode_length: float
    base_contact_rate: float
    velocity_xy_error: float
    velocity_yaw_error: float


def _metric(block: str, label: str) -> float:
    match = re.search(rf"{re.escape(label)}:\s*([-+0-9.eE]+)", block)
    if match is None:
        return float("nan")
    return float(match.group(1))


def parse_training_log(text: str) -> tuple[TrainingPoint, ...]:
    clean = ANSI_ESCAPE.sub("", text.replace("\r", ""))
    matches = list(re.finditer(r"Learning iteration\s+(\d+)/\d+", clean))
    points = []
    for index, match in enumerate(matches):
        block_end = matches[index + 1].start() if index + 1 < len(matches) else len(clean)
        block = clean[match.start() : block_end]
        total_timesteps = int(_metric(block, "Total timesteps"))
        point = TrainingPoint(
            iteration=int(match.group(1)),
            total_timesteps=total_timesteps,
            computation_steps_per_second=_metric(block, "Computation"),
            mean_reward=_metric(block, "Mean reward"),
            mean_episode_length=_metric(block, "Mean episode length"),
            base_contact_rate=_metric(block, "Episode_Termination/base_contact"),
            velocity_xy_error=_metric(block, "Metrics/base_velocity/error_vel_xy"),
            velocity_yaw_error=_metric(block, "Metrics/base_velocity/error_vel_yaw"),
        )
        points.append(point)
    if not points:
        raise ValueError("no RSL-RL learning iterations found in log")
    return tuple(points)


def save_csv(points: Sequence[TrainingPoint], path: Path) -> None:
    if not points:
        raise ValueError("training points must not be empty")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(TrainingPoint.__dataclass_fields__))
        writer.writeheader()
        writer.writerows(point.__dict__ for point in points)


def plot_training(points: Sequence[TrainingPoint], path: Path) -> None:
    if not points:
        raise ValueError("training points must not be empty")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    iterations = np.asarray([point.iteration for point in points])
    figure, axes = plt.subplots(2, 2, figsize=(13, 9))
    reward_axis, length_axis, error_axis, speed_axis = axes.flat
    reward_axis.plot(iterations, [point.mean_reward for point in points])
    reward_axis.set_title("Mean episode reward")
    reward_axis.set_ylabel("reward")

    length_axis.plot(iterations, [point.mean_episode_length for point in points], label="episode length")
    length_axis.plot(
        iterations,
        np.asarray([point.base_contact_rate for point in points]) * 1000,
        label="base-contact rate × 1000",
    )
    length_axis.axhline(1000, color="black", linestyle="--", label="20 s time limit")
    length_axis.set_title("Learning to avoid torso-ground termination")
    length_axis.legend(fontsize=8)

    error_axis.plot(iterations, [point.velocity_xy_error for point in points], label="linear velocity error")
    error_axis.plot(iterations, [point.velocity_yaw_error for point in points], label="yaw velocity error")
    error_axis.set_title("Command tracking errors")
    error_axis.legend(fontsize=8)

    speed_axis.plot(iterations, [point.computation_steps_per_second for point in points])
    speed_axis.set_title("Training throughput")
    speed_axis.set_ylabel("transitions / second")

    for axis in axes.flat:
        axis.set_xlabel("PPO iteration")
        axis.grid(True, alpha=0.3)
    figure.suptitle("Isaac Lab G1 Flat — 4096 parallel environments")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--csv", type=Path, default=Path("outputs/lesson_28_g1_training.csv"))
    parser.add_argument("--plot", type=Path, default=Path("outputs/lesson_28_g1_training.png"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    points = parse_training_log(args.log.read_text(encoding="utf-8", errors="replace"))
    save_csv(points, args.csv)
    plot_training(points, args.plot)
    first, last = points[0], points[-1]
    print(f"iterations: {first.iteration} .. {last.iteration} ({len(points)} points)")
    print(f"timesteps: {last.total_timesteps:,}")
    print(f"mean reward: {first.mean_reward:+.2f} -> {last.mean_reward:+.2f}")
    print(f"mean episode length: {first.mean_episode_length:.1f} -> {last.mean_episode_length:.1f}")
    print(f"plot: {args.plot}")
    print(f"csv: {args.csv}")


if __name__ == "__main__":
    main()
