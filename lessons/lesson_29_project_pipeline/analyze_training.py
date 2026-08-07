"""Parse an Isaac Lab RSL-RL console log into a CSV and overview plot."""

from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path


ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
ITERATION = re.compile(r"Learning iteration\s+(\d+)/(\d+)")
NUMBERED_METRIC = re.compile(r"^\s*([^:\n]+(?:/[^:\n]+)?):\s*([-+0-9.eE]+)\s*$", re.MULTILINE)
COMPUTATION = re.compile(r"Computation:\s*([-+0-9.eE]+)\s+steps/s")


def parse_log(text: str) -> list[dict[str, float]]:
    clean = ANSI_ESCAPE.sub("", text.replace("\r", ""))
    matches = list(ITERATION.finditer(clean))
    rows: list[dict[str, float]] = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(clean)
        block = clean[match.start() : end]
        row = {"iteration": float(match.group(1)), "max_iterations": float(match.group(2))}
        computation = COMPUTATION.search(block)
        if computation:
            row["Computation"] = float(computation.group(1))
        for metric in NUMBERED_METRIC.finditer(block):
            name = metric.group(1).strip()
            if "|" not in name:
                row[name] = float(metric.group(2))
        rows.append(row)
    if not rows:
        raise ValueError("no RSL-RL learning iterations found")
    return rows


def save_csv(rows: list[dict[str, float]], path: Path) -> None:
    fields = sorted({key for row in rows for key in row}, key=lambda key: (key != "iteration", key))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _series(rows: list[dict[str, float]], name: str) -> list[float]:
    return [row.get(name, math.nan) for row in rows]


def plot(rows: list[dict[str, float]], path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    iterations = _series(rows, "iteration")
    figure, axes = plt.subplots(2, 2, figsize=(13, 9))

    axes[0, 0].plot(iterations, _series(rows, "Mean reward"))
    axes[0, 0].set_title("Mean episode reward")

    axes[0, 1].plot(iterations, _series(rows, "Mean episode length"))
    axes[0, 1].set_title("Mean episode length")

    optional = (
        "Curriculum/terrain_levels",
        "Metrics/base_velocity/error_vel_xy",
        "Metrics/base_velocity/error_vel_yaw",
        "Episode_Termination/base_contact",
        "Episode_Reward/reaching_object",
        "Episode_Reward/lifting_object",
        "Episode_Reward/object_goal_tracking",
        "Episode_Reward/object_goal_tracking_fine_grained",
        "Episode_Reward/approach_ee_handle",
        "Episode_Reward/approach_gripper_handle",
        "Episode_Reward/grasp_handle",
        "Episode_Reward/open_drawer_bonus",
        "Episode_Reward/multi_stage_open_drawer",
    )
    plotted = False
    for name in optional:
        values = _series(rows, name)
        if any(math.isfinite(value) for value in values):
            axes[1, 0].plot(iterations, values, label=name.split("/")[-1])
            plotted = True
    axes[1, 0].set_title("Task metrics")
    if plotted:
        axes[1, 0].legend(fontsize=8)

    axes[1, 1].plot(iterations, _series(rows, "Computation"))
    axes[1, 1].set_title("Training throughput")
    axes[1, 1].set_ylabel("transitions / second")

    for axis in axes.flat:
        axis.set_xlabel("PPO iteration")
        axis.grid(True, alpha=0.3)
    figure.suptitle(title)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--plot", type=Path, required=True)
    parser.add_argument("--title", default="Isaac Lab RSL-RL training")
    args = parser.parse_args()

    rows = parse_log(args.log.read_text(encoding="utf-8", errors="replace"))
    save_csv(rows, args.csv)
    plot(rows, args.plot, args.title)
    first, last = rows[0], rows[-1]
    print(f"iterations: {int(first['iteration'])} .. {int(last['iteration'])}")
    print(f"mean reward: {first.get('Mean reward', math.nan):+.2f} -> {last.get('Mean reward', math.nan):+.2f}")
    print(f"mean episode length: {first.get('Mean episode length', math.nan):.1f} -> {last.get('Mean episode length', math.nan):.1f}")


if __name__ == "__main__":
    main()
