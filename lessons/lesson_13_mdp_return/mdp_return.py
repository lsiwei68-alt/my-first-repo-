"""Show why reinforcement learning optimizes return instead of immediate reward."""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from numpy.typing import NDArray

from lessons.lesson_12_gymnasium_env.pendulum_env import (
    Array,
    TorquePendulumEnv,
    pd_expert_policy,
)

Policy = Callable[[Array], Array]


@dataclass(frozen=True)
class Episode:
    name: str
    positions: NDArray[np.float64]
    velocities: NDArray[np.float64]
    actions: NDArray[np.float64]
    rewards: NDArray[np.float64]
    policy_dt: float

    @property
    def times(self) -> NDArray[np.float64]:
        return np.arange(len(self.positions), dtype=np.float64) * self.policy_dt


def discounted_reward_to_go(
    rewards: Sequence[float] | NDArray[np.float64],
    gamma: float,
) -> NDArray[np.float64]:
    """Compute G_t = r_t + gamma*r_(t+1) + ... for every timestep."""

    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1]")
    reward_array = np.asarray(rewards, dtype=np.float64)
    returns = np.empty_like(reward_array)
    future_return = 0.0
    for index in range(len(reward_array) - 1, -1, -1):
        future_return = float(reward_array[index]) + gamma * future_return
        returns[index] = future_return
    return returns


def episode_return(episode: Episode, gamma: float) -> float:
    returns = discounted_reward_to_go(episode.rewards, gamma)
    return float(returns[0]) if len(returns) else 0.0


def run_episode(
    env: TorquePendulumEnv,
    name: str,
    policy: Policy,
    initial_position: float = 0.0,
    initial_velocity: float = 0.0,
) -> Episode:
    observation, _ = env.reset(
        seed=0,
        options={
            "initial_position": initial_position,
            "initial_velocity": initial_velocity,
        },
    )
    positions = [env.position]
    velocities = [env.velocity]
    actions: list[float] = []
    rewards: list[float] = []
    terminated = truncated = False
    while not (terminated or truncated):
        action = policy(observation)
        observation, reward, terminated, truncated, _ = env.step(action)
        positions.append(env.position)
        velocities.append(env.velocity)
        actions.append(float(action[0]))
        rewards.append(reward)
    return Episode(
        name=name,
        positions=np.asarray(positions),
        velocities=np.asarray(velocities),
        actions=np.asarray(actions),
        rewards=np.asarray(rewards),
        policy_dt=env.policy_dt,
    )


def scan_first_step_rewards(
    actions: NDArray[np.float64],
    initial_position: float = 0.0,
    initial_velocity: float = 0.0,
) -> NDArray[np.float64]:
    """Evaluate each candidate action from exactly the same initial state."""

    rewards = np.empty_like(actions)
    for index, action in enumerate(actions):
        env = TorquePendulumEnv()
        env.reset(
            seed=0,
            options={
                "initial_position": initial_position,
                "initial_velocity": initial_velocity,
            },
        )
        _, reward, _, _, _ = env.step(np.array([action], dtype=np.float32))
        rewards[index] = reward
        env.close()
    return rewards


def plot_mdp_return(
    episodes: Sequence[Episode],
    gammas: Sequence[float],
    target_position: float,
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
    immediate_axis, trajectory_axis, return_axis = axes

    candidate_actions = np.linspace(-1.0, 1.0, 101)
    immediate_rewards = scan_first_step_rewards(candidate_actions)
    best_index = int(np.argmax(immediate_rewards))
    immediate_axis.plot(candidate_actions, immediate_rewards, linewidth=2.5)
    immediate_axis.scatter(
        [candidate_actions[best_index]],
        [immediate_rewards[best_index]],
        color="tab:blue",
        s=80,
        label=f"best one-step action={candidate_actions[best_index]:.2f}",
    )
    immediate_axis.scatter(
        [1.0],
        [immediate_rewards[-1]],
        color="tab:green",
        s=80,
        label="expert first action=1.00",
    )
    immediate_axis.set_xlabel("normalized first action")
    immediate_axis.set_ylabel("immediate reward r0")
    immediate_axis.set_title("Myopic reward prefers doing nothing")
    immediate_axis.grid(True, alpha=0.3)
    immediate_axis.legend(fontsize=8)

    for episode in episodes:
        trajectory_axis.plot(
            episode.times,
            np.degrees(episode.positions),
            linewidth=2.5,
            label=episode.name,
        )
    trajectory_axis.axhline(
        math.degrees(target_position),
        color="black",
        linestyle="--",
        label="target",
    )
    trajectory_axis.set_xlabel("time (s)")
    trajectory_axis.set_ylabel("joint angle (deg)")
    trajectory_axis.set_title("Long-term action reaches future rewards")
    trajectory_axis.grid(True, alpha=0.3)
    trajectory_axis.legend(fontsize=8)

    x = np.arange(len(gammas), dtype=np.float64)
    width = 0.34
    for episode_index, episode in enumerate(episodes):
        values = [episode_return(episode, gamma) for gamma in gammas]
        offset = (episode_index - (len(episodes) - 1) / 2.0) * width
        return_axis.bar(
            x + offset,
            values,
            width=width,
            label=episode.name,
        )
    return_axis.set_xticks(x, [f"{gamma:g}" for gamma in gammas])
    return_axis.set_xlabel("discount factor gamma")
    return_axis.set_ylabel("discounted return G0")
    return_axis.set_title("Gamma decides how much the future matters")
    return_axis.grid(True, axis="y", alpha=0.3)
    return_axis.legend(fontsize=8)

    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    if show:
        plt.show()
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plot",
        type=Path,
        default=Path("outputs/lesson_13_mdp_return.png"),
    )
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    env = TorquePendulumEnv()
    episodes = [
        run_episode(
            env,
            "zero action",
            lambda observation: np.zeros(1, dtype=np.float32),
        ),
        run_episode(
            env,
            "PD + gravity expert",
            lambda observation: pd_expert_policy(
                observation,
                maximum_torque=env.maximum_torque,
            ),
        ),
    ]
    gammas = (0.0, 0.9, 0.99, 1.0)

    candidate_actions = np.linspace(-1.0, 1.0, 101)
    immediate_rewards = scan_first_step_rewards(candidate_actions)
    best_index = int(np.argmax(immediate_rewards))
    print("MDP mapping:")
    print("  state/observation: [sin(q), cos(q), qdot, sin(target), cos(target)]")
    print("  action: normalized torque command in [-1, 1]")
    print("  transition: rigid-link dynamics over 10 physics steps")
    print("  reward: tracking - velocity penalty - action penalty")
    print()
    print(
        f"best immediate action = {candidate_actions[best_index]:.2f}, "
        f"reward = {immediate_rewards[best_index]:.6f}"
    )
    print(f"expert first action = 1.00, reward = {immediate_rewards[-1]:.6f}")
    print()
    print("gamma | zero-action G0 | expert G0")
    for gamma in gammas:
        print(
            f"{gamma:5.2f} | {episode_return(episodes[0], gamma):14.6f} | "
            f"{episode_return(episodes[1], gamma):9.6f}"
        )

    plot_mdp_return(
        episodes,
        gammas,
        env.target_position,
        args.plot,
        show=args.show,
    )
    env.close()
    print(f"\nplot: {args.plot}")


if __name__ == "__main__":
    main()
