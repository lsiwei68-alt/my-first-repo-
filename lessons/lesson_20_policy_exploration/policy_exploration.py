"""Let an untrained continuous policy explore and save a complete rollout."""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
import torch
from torch import nn

from lessons.lesson_12_gymnasium_env.pendulum_env import Array, TorquePendulumEnv


@dataclass(frozen=True)
class ActionChoice:
    """The three action values visible during one policy decision."""

    mean: float
    raw_action: float
    applied_action: float
    log_probability: float


@dataclass(frozen=True)
class ExplorationRollout:
    """One episode of real interaction data, before any learning update."""

    name: str
    observations: NDArray[np.float32]
    means: NDArray[np.float64]
    raw_actions: NDArray[np.float64]
    applied_actions: NDArray[np.float64]
    rewards: NDArray[np.float64]
    log_probabilities: NDArray[np.float64]
    positions: NDArray[np.float64]
    velocities: NDArray[np.float64]
    policy_dt: float

    @property
    def total_reward(self) -> float:
        return float(np.sum(self.rewards))

    @property
    def times(self) -> NDArray[np.float64]:
        return np.arange(len(self.positions), dtype=np.float64) * self.policy_dt


class GaussianPolicy(nn.Module):
    """Map a five-number observation to the mean of a continuous action."""

    def __init__(self, standard_deviation: float = 0.35) -> None:
        super().__init__()
        if standard_deviation <= 0:
            raise ValueError("standard_deviation must be positive")
        self.network = nn.Sequential(
            nn.Linear(5, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
            nn.Tanh(),
        )
        # Start from mean action zero. Exploration, rather than a lucky random
        # final layer, is responsible for the first batch of actions.
        nn.init.zeros_(self.network[2].weight)
        nn.init.zeros_(self.network[2].bias)
        self.standard_deviation = float(standard_deviation)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.network(observations)


def normal_log_probability(value: float, mean: float, std: float) -> float:
    """Log density of a sampled raw action under N(mean, std)."""

    if std <= 0:
        raise ValueError("std must be positive")
    difference = (value - mean) / std
    return -0.5 * difference**2 - math.log(std) - 0.5 * math.log(2.0 * math.pi)


def choose_action(
    policy: GaussianPolicy,
    observation: Array,
    generator: torch.Generator,
    explore: bool,
) -> ActionChoice:
    """Sample during training, or use the distribution mean during evaluation."""

    observation_tensor = torch.from_numpy(observation).unsqueeze(0)
    with torch.inference_mode():
        mean = float(policy(observation_tensor).squeeze().item())
    noise = float(torch.randn((), generator=generator).item()) if explore else 0.0
    raw_action = mean + policy.standard_deviation * noise
    applied_action = float(np.clip(raw_action, -1.0, 1.0))
    return ActionChoice(
        mean=mean,
        raw_action=raw_action,
        applied_action=applied_action,
        log_probability=normal_log_probability(
            raw_action,
            mean,
            policy.standard_deviation,
        ),
    )


def collect_rollout(
    policy: GaussianPolicy,
    *,
    name: str,
    explore: bool,
    seed: int,
    maximum_steps: int = 200,
    target_degrees: float = 60.0,
) -> ExplorationRollout:
    """Run the policy in the environment without changing its parameters."""

    if maximum_steps <= 0:
        raise ValueError("maximum_steps must be positive")
    env = TorquePendulumEnv(
        target_position=math.radians(target_degrees),
        maximum_steps=maximum_steps,
    )
    observation, _ = env.reset(
        seed=seed,
        options={"initial_position": 0.0, "initial_velocity": 0.0},
    )
    generator = torch.Generator().manual_seed(seed)
    observations = [observation.copy()]
    means: list[float] = []
    raw_actions: list[float] = []
    applied_actions: list[float] = []
    rewards: list[float] = []
    log_probabilities: list[float] = []
    positions = [env.position]
    velocities = [env.velocity]
    terminated = truncated = False

    while not (terminated or truncated):
        choice = choose_action(policy, observation, generator, explore)
        observation, reward, terminated, truncated, _ = env.step(
            np.array([choice.applied_action], dtype=np.float32)
        )
        observations.append(observation.copy())
        means.append(choice.mean)
        raw_actions.append(choice.raw_action)
        applied_actions.append(choice.applied_action)
        rewards.append(reward)
        log_probabilities.append(choice.log_probability)
        positions.append(env.position)
        velocities.append(env.velocity)

    env.close()
    return ExplorationRollout(
        name=name,
        observations=np.asarray(observations, dtype=np.float32),
        means=np.asarray(means),
        raw_actions=np.asarray(raw_actions),
        applied_actions=np.asarray(applied_actions),
        rewards=np.asarray(rewards),
        log_probabilities=np.asarray(log_probabilities),
        positions=np.asarray(positions),
        velocities=np.asarray(velocities),
        policy_dt=env.policy_dt,
    )


def sample_same_observation(
    policy: GaussianPolicy,
    observation: Array,
    count: int,
    seed: int,
) -> list[ActionChoice]:
    if count <= 0:
        raise ValueError("count must be positive")
    generator = torch.Generator().manual_seed(seed)
    return [choose_action(policy, observation, generator, explore=True) for _ in range(count)]


def save_rollout_csv(rollout: ExplorationRollout, path: Path) -> None:
    """Save one row per transition: s_t, a_t, r_t."""

    rows = np.column_stack(
        (
            np.arange(len(rollout.rewards)),
            rollout.observations[:-1],
            rollout.means,
            rollout.raw_actions,
            rollout.applied_actions,
            rollout.log_probabilities,
            rollout.rewards,
        )
    )
    header = (
        "step,sin_q,cos_q,qdot,sin_target,cos_target,"
        "action_mean,raw_action,applied_action,log_probability,reward"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, rows, delimiter=",", header=header, comments="", fmt="%.7f")


def plot_exploration(
    stochastic: ExplorationRollout,
    deterministic: ExplorationRollout,
    same_state_choices: list[ActionChoice],
    target_degrees: float,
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

    figure, axes = plt.subplots(2, 2, figsize=(15, 10))
    position_axis, action_axis, reward_axis, samples_axis = axes.flat

    for rollout, color in (
        (stochastic, "tab:orange"),
        (deterministic, "tab:blue"),
    ):
        position_axis.plot(
            rollout.times,
            np.degrees(rollout.positions),
            color=color,
            linewidth=2,
            label=f"{rollout.name}: return={rollout.total_reward:.1f}",
        )
    position_axis.axhline(target_degrees, color="black", linestyle="--", label="target")
    position_axis.set_title("An untrained policy does not reach the target")
    position_axis.set_xlabel("time (s)")
    position_axis.set_ylabel("joint angle (deg)")
    position_axis.grid(True, alpha=0.3)
    position_axis.legend(fontsize=8)

    action_times = stochastic.times[1:]
    action_axis.plot(action_times, stochastic.raw_actions, alpha=0.55, label="sampled raw action")
    action_axis.plot(action_times, stochastic.applied_actions, linewidth=1.5, label="applied after clipping")
    action_axis.plot(action_times, stochastic.means, color="black", linewidth=2, label="policy mean")
    action_axis.axhline(1.0, color="gray", linestyle="--")
    action_axis.axhline(-1.0, color="gray", linestyle="--")
    action_axis.set_title("Training rollout: mean + random exploration")
    action_axis.set_xlabel("time (s)")
    action_axis.set_ylabel("normalized action")
    action_axis.grid(True, alpha=0.3)
    action_axis.legend(fontsize=8)

    reward_axis.plot(action_times, stochastic.rewards, color="tab:orange", label="exploration reward")
    reward_axis.plot(deterministic.times[1:], deterministic.rewards, color="tab:blue", label="mean-action reward")
    reward_axis.set_title("The environment scores every executed transition")
    reward_axis.set_xlabel("time (s)")
    reward_axis.set_ylabel("reward at this step")
    reward_axis.grid(True, alpha=0.3)
    reward_axis.legend(fontsize=8)

    sample_values = np.asarray([choice.raw_action for choice in same_state_choices])
    samples_axis.scatter(np.arange(1, len(sample_values) + 1), sample_values, s=55, color="tab:orange")
    samples_axis.axhline(same_state_choices[0].mean, color="black", linewidth=2, label="same mean")
    samples_axis.set_title("Same observation, ten different training actions")
    samples_axis.set_xlabel("sample number")
    samples_axis.set_ylabel("raw action")
    samples_axis.grid(True, alpha=0.3)
    samples_axis.legend(fontsize=8)

    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    if show:
        plt.show()
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--plot", type=Path, default=Path("outputs/lesson_20_policy_exploration.png"))
    parser.add_argument("--csv", type=Path, default=Path("outputs/lesson_20_rollout.csv"))
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    policy = GaussianPolicy(standard_deviation=0.35)
    initial_observation = np.array(
        [0.0, 1.0, 0.0, math.sin(math.radians(60.0)), math.cos(math.radians(60.0))],
        dtype=np.float32,
    )
    choices = sample_same_observation(policy, initial_observation, count=10, seed=args.seed)
    stochastic = collect_rollout(
        policy,
        name="training: sampled actions",
        explore=True,
        seed=args.seed,
        maximum_steps=args.steps,
    )
    deterministic = collect_rollout(
        policy,
        name="evaluation: mean action",
        explore=False,
        seed=args.seed,
        maximum_steps=args.steps,
    )
    save_rollout_csv(stochastic, args.csv)
    plot_exploration(stochastic, deterministic, choices, 60.0, args.plot, args.show)

    print("Untrained policy at the initial observation:")
    print(f"  mean action = {choices[0].mean:+.3f}")
    print(f"  fixed standard deviation = {policy.standard_deviation:.2f}")
    print("  ten sampled raw actions:")
    print("   ", " ".join(f"{choice.raw_action:+.3f}" for choice in choices))
    print("\nFirst five saved transitions:")
    print(" step    q(deg)   qdot     mean     raw  applied   reward")
    for step in range(min(5, len(stochastic.rewards))):
        print(
            f" {step:4d}  {math.degrees(stochastic.positions[step]):+8.2f}"
            f" {stochastic.velocities[step]:+7.3f} {stochastic.means[step]:+8.3f}"
            f" {stochastic.raw_actions[step]:+7.3f}"
            f" {stochastic.applied_actions[step]:+8.3f}"
            f" {stochastic.rewards[step]:+8.3f}"
        )
    print("\nEpisode summary (no network update happened):")
    print(f"  sampled training rollout return: {stochastic.total_reward:+.2f}")
    print(f"  mean-action evaluation return:   {deterministic.total_reward:+.2f}")
    print(f"  rollout rows: {len(stochastic.rewards)} at {1.0 / stochastic.policy_dt:.0f} Hz")
    print(f"  csv:  {args.csv}")
    print(f"  plot: {args.plot}")


if __name__ == "__main__":
    main()
