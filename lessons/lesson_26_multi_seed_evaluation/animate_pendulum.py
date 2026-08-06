"""Render a trained Pendulum-v1 policy as a GIF without retraining."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from stable_baselines3 import PPO

from lessons.lesson_25_standard_pendulum.standard_pendulum import (
    EpisodeTrace,
    run_episode,
)


def pendulum_endpoint(angle: float, length: float = 1.0) -> tuple[float, float]:
    """Return the rod endpoint when angle zero means upright."""

    if length <= 0:
        raise ValueError("pendulum length must be positive")
    return length * math.sin(angle), length * math.cos(angle)


def animate_trace(
    trace: EpisodeTrace,
    path: Path,
    fps: int = 20,
    show: bool = False,
) -> None:
    if fps <= 0:
        raise ValueError("fps must be positive")
    if len(trace.actions) + 1 != len(trace.observations):
        raise ValueError("a trace needs one more observation than action")

    matplotlib_config = Path("outputs/.matplotlib")
    matplotlib_config.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_config))
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.patches import Arc, Circle

    figure, (pendulum_axis, history_axis) = plt.subplots(
        1,
        2,
        figsize=(10, 5),
        gridspec_kw={"width_ratios": [1.0, 1.35]},
    )
    pendulum_axis.set_aspect("equal")
    pendulum_axis.set_xlim(-1.35, 1.35)
    pendulum_axis.set_ylim(-1.35, 1.35)
    pendulum_axis.set_xticks([])
    pendulum_axis.set_yticks([])
    pendulum_axis.axhline(0, color="0.85", linewidth=1)
    pendulum_axis.axvline(0, color="0.85", linewidth=1)
    pendulum_axis.plot([0], [1], marker="x", color="tab:green", markersize=10)
    pendulum_axis.text(0.05, 1.06, "upright target", color="tab:green")
    pendulum_axis.add_patch(Circle((0, 0), 0.07, color="black", zorder=4))
    rod, = pendulum_axis.plot([], [], color="tab:blue", linewidth=8, solid_capstyle="round")
    bob = Circle((0, 1), 0.13, color="tab:orange", zorder=3)
    pendulum_axis.add_patch(bob)
    torque_arc = Arc((0, 0), 0.55, 0.55, theta1=20, theta2=300, color="tab:red", linewidth=3)
    pendulum_axis.add_patch(torque_arc)
    state_text = pendulum_axis.text(-1.28, -1.25, "", family="monospace", fontsize=10)

    times = trace.times
    angles_deg = np.degrees(trace.angles)
    history_axis.set_xlim(0, times[-1])
    history_axis.set_ylim(-190, 190)
    history_axis.axhline(0, color="tab:green", linestyle="--", label="upright: 0°")
    history_axis.set_xlabel("time (s)")
    history_axis.set_ylabel("angle (deg)")
    history_axis.set_title("Closed-loop trajectory")
    history_axis.grid(True, alpha=0.3)
    history_axis.legend(loc="lower right")
    angle_line, = history_axis.plot([], [], color="tab:blue", linewidth=2)
    time_cursor = history_axis.axvline(0, color="black", linewidth=1)

    cumulative_rewards: NDArray[np.float64] = np.concatenate(
        ([0.0], np.cumsum(trace.rewards))
    )

    def update(frame: int):
        angle = float(trace.angles[frame])
        endpoint_x, endpoint_y = pendulum_endpoint(angle)
        rod.set_data([0, endpoint_x], [0, endpoint_y])
        bob.center = (endpoint_x, endpoint_y)
        angle_line.set_data(times[: frame + 1], angles_deg[: frame + 1])
        time_cursor.set_xdata([times[frame], times[frame]])
        action_index = min(frame, len(trace.actions) - 1)
        torque = float(trace.actions[action_index])
        torque_arc.set_edgecolor("tab:red" if torque >= 0 else "tab:purple")
        torque_arc.set_linewidth(1.5 + 2.0 * abs(torque) / 2.0)
        state_text.set_text(
            f"t={times[frame]:4.2f} s\n"
            f"theta={angles_deg[frame]:+6.1f} deg\n"
            f"torque={torque:+5.2f} N m\n"
            f"return={cumulative_rewards[frame]:+7.1f}"
        )
        return rod, bob, angle_line, time_cursor, torque_arc, state_text

    animation = FuncAnimation(
        figure,
        update,
        frames=len(trace.observations),
        interval=1000 / fps,
        blit=False,
    )
    figure.suptitle(f"Trained PPO on Pendulum-v1 — evaluation seed {trace.seed}")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    animation.save(path, writer=PillowWriter(fps=fps))
    if show:
        plt.show()
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("outputs/lesson_26_best_ppo.zip"),
    )
    parser.add_argument("--seed", type=int, default=1004)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/lesson_26_trained_pendulum.gif"),
    )
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.checkpoint.exists():
        raise FileNotFoundError(
            f"checkpoint not found: {args.checkpoint}; run lesson 26 training first"
        )
    model = PPO.load(str(args.checkpoint), device="cpu")
    trace = run_episode(model, args.seed)
    animate_trace(trace, args.output, args.fps, args.show)
    print(f"checkpoint: {args.checkpoint}")
    print(f"evaluation seed: {args.seed}")
    print(f"initial angle: {math.degrees(trace.angles[0]):+.1f} deg")
    print(f"episode return: {trace.episode_return:+.1f}")
    print(f"frames: {len(trace.observations)}, fps: {args.fps}")
    print(f"animation: {args.output}")


if __name__ == "__main__":
    main()
