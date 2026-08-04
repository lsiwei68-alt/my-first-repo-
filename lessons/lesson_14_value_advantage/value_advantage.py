"""Compute concrete V, Q, and advantage values in the pendulum task."""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from lessons.lesson_12_gymnasium_env.pendulum_env import (
    TorquePendulumEnv,
    pd_expert_policy,
)
from lessons.lesson_13_mdp_return.mdp_return import discounted_reward_to_go


@dataclass(frozen=True)
class ActionEvaluation:
    action: float
    immediate_reward: float
    rewards: NDArray[np.float64]
    q_value: float
    final_position: float


def evaluate_first_action(
    first_action: float,
    gamma: float = 0.99,
) -> ActionEvaluation:
    """Take one chosen action, then follow the expert until truncation."""

    if not -1.0 <= first_action <= 1.0:
        raise ValueError("first_action must be in [-1, 1]")
    env = TorquePendulumEnv()
    observation, _ = env.reset(
        seed=0,
        options={"initial_position": 0.0, "initial_velocity": 0.0},
    )
    observation, reward, terminated, truncated, _ = env.step(
        np.array([first_action], dtype=np.float32)
    )
    rewards = [reward]
    while not (terminated or truncated):
        action = pd_expert_policy(observation, env.maximum_torque)
        observation, reward, terminated, truncated, _ = env.step(action)
        rewards.append(reward)

    reward_array = np.asarray(rewards, dtype=np.float64)
    q_value = float(discounted_reward_to_go(reward_array, gamma)[0])
    result = ActionEvaluation(
        action=first_action,
        immediate_reward=float(reward_array[0]),
        rewards=reward_array,
        q_value=q_value,
        final_position=env.position,
    )
    env.close()
    return result


def validate_probabilities(probabilities: NDArray[np.float64]) -> None:
    if probabilities.ndim != 1 or len(probabilities) == 0:
        raise ValueError("probabilities must be a non-empty vector")
    if np.any(probabilities < 0):
        raise ValueError("probabilities cannot be negative")
    if not np.isclose(np.sum(probabilities), 1.0):
        raise ValueError("probabilities must sum to one")


def state_value(
    q_values: NDArray[np.float64],
    probabilities: NDArray[np.float64],
) -> float:
    """V(s) = sum_a pi(a|s) Q(s,a) for a discrete policy."""

    if q_values.shape != probabilities.shape:
        raise ValueError("q_values and probabilities must have the same shape")
    validate_probabilities(probabilities)
    return float(np.dot(probabilities, q_values))


def advantages(
    q_values: NDArray[np.float64],
    value: float,
) -> NDArray[np.float64]:
    """A(s,a) = Q(s,a) - V(s)."""

    return q_values - value


def bootstrap_target(
    reward: float,
    next_state_value: float,
    gamma: float,
    terminated: bool = False,
) -> float:
    """Estimate a target from one real reward plus predicted future value."""

    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1]")
    return float(reward) if terminated else float(reward + gamma * next_state_value)


def plot_value_advantage(
    dense_evaluations: Sequence[ActionEvaluation],
    selected_evaluations: Sequence[ActionEvaluation],
    probabilities: NDArray[np.float64],
    value: float,
    path: Path,
    show: bool = False,
) -> None:
    matplotlib_config = Path("outputs/.matplotlib")
    matplotlib_config.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_config))

    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(18, 5.8))
    compare_axis, value_axis, advantage_axis = axes

    dense_actions = np.array([item.action for item in dense_evaluations])
    immediate = np.array([item.immediate_reward for item in dense_evaluations])
    q_values_dense = np.array([item.q_value for item in dense_evaluations])
    immediate_scaled = immediate / np.max(immediate)
    q_scaled = q_values_dense / np.max(q_values_dense)
    compare_axis.plot(
        dense_actions,
        immediate_scaled,
        linewidth=2.5,
        label="immediate reward (normalized)",
    )
    compare_axis.plot(
        dense_actions,
        q_scaled,
        linewidth=2.5,
        label="Q: long-term return (normalized)",
    )
    compare_axis.set_xlabel("chosen first action")
    compare_axis.set_ylabel("normalized score")
    compare_axis.set_title("Immediate reward and Q rank actions differently")
    compare_axis.grid(True, alpha=0.3)
    compare_axis.legend(fontsize=8)

    actions = np.array([item.action for item in selected_evaluations])
    q_values = np.array([item.q_value for item in selected_evaluations])
    labels = [f"a={action:+.0f}\np={probability:.1f}" for action, probability in zip(actions, probabilities)]
    bars = value_axis.bar(labels, q_values, color="tab:blue", alpha=0.8)
    value_axis.axhline(
        value,
        color="black",
        linestyle="--",
        linewidth=2,
        label=f"V(s)={value:.3f}",
    )
    value_axis.bar_label(bars, fmt="%.3f", padding=3)
    value_axis.set_ylabel("discounted return")
    value_axis.set_title("V is the policy-weighted average of Q")
    value_axis.grid(True, axis="y", alpha=0.3)
    value_axis.legend(fontsize=9)

    advantage_values = advantages(q_values, value)
    colors = ["tab:green" if item > 0 else "tab:red" for item in advantage_values]
    bars = advantage_axis.bar(labels, advantage_values, color=colors, alpha=0.85)
    advantage_axis.axhline(0.0, color="black", linewidth=1)
    advantage_axis.bar_label(bars, fmt="%+.3f", padding=3)
    advantage_axis.set_ylabel("A(s,a) = Q(s,a) - V(s)")
    advantage_axis.set_title("Advantage says better or worse than usual")
    advantage_axis.grid(True, axis="y", alpha=0.3)

    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    if show:
        plt.show()
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument(
        "--plot",
        type=Path,
        default=Path("outputs/lesson_14_value_advantage.png"),
    )
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selected_actions = np.array([-1.0, 0.0, 1.0])
    probabilities = np.array([0.2, 0.3, 0.5])
    selected = [evaluate_first_action(action, args.gamma) for action in selected_actions]
    q_values = np.array([item.q_value for item in selected])
    value = state_value(q_values, probabilities)
    advantage_values = advantages(q_values, value)

    print("State s: q=0 deg, qdot=0, target=60 deg")
    print("After the chosen first action, all trials follow the same expert policy.")
    print(f"gamma = {args.gamma:g}")
    print()
    print(" action  probability  immediate r       Q(s,a)      A(s,a)")
    for item, probability, advantage in zip(selected, probabilities, advantage_values):
        print(
            f" {item.action:+5.1f}      {probability:5.2f}       "
            f"{item.immediate_reward:10.6f}   {item.q_value:10.6f}   "
            f"{advantage:+10.6f}"
        )
    print(f"\nV(s) = sum pi(a|s) Q(s,a) = {value:.6f}")
    print(
        "probability-weighted mean advantage = "
        f"{np.dot(probabilities, advantage_values):.12f}"
    )

    dense_actions = np.linspace(-1.0, 1.0, 41)
    dense = [evaluate_first_action(action, args.gamma) for action in dense_actions]
    plot_value_advantage(
        dense,
        selected,
        probabilities,
        value,
        args.plot,
        show=args.show,
    )
    print(f"\nplot: {args.plot}")


if __name__ == "__main__":
    main()
