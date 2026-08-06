"""Train the pendulum policy with a small, visible actor-critic loop."""

from __future__ import annotations

import argparse
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
import torch

from lessons.lesson_12_gymnasium_env.pendulum_env import (
    Array,
    pd_expert_policy,
    wrapped_angle_error,
)
from lessons.lesson_20_policy_exploration.policy_exploration import (
    ExplorationRollout,
    GaussianPolicy,
    collect_rollout,
)
from lessons.lesson_21_rollout_value_advantage.rollout_value_advantage import (
    ValueNetwork,
    critic_inputs,
    discounted_returns,
)


@dataclass(frozen=True)
class TrainingBatch:
    observations: NDArray[np.float32]
    critic_inputs: NDArray[np.float32]
    raw_actions: NDArray[np.float32]
    returns: NDArray[np.float32]
    mean_rollout_return: float


@dataclass(frozen=True)
class ActorCriticResult:
    actor: GaussianPolicy
    critic: ValueNetwork
    evaluation_returns: NDArray[np.float64]
    evaluation_final_errors_degrees: NDArray[np.float64]
    initial_action_means: NDArray[np.float64]
    actor_losses: NDArray[np.float64]
    critic_losses: NDArray[np.float64]
    sampled_mean_returns: NDArray[np.float64]
    before: ExplorationRollout
    after: ExplorationRollout
    training_seconds: float


def initial_observation() -> Array:
    return np.array(
        [0.0, 1.0, 0.0, math.sin(math.pi / 3.0), math.cos(math.pi / 3.0)],
        dtype=np.float32,
    )


def collect_training_batch(
    actor: GaussianPolicy,
    update: int,
    rollouts_per_update: int,
    gamma: float,
    maximum_steps: int = 200,
) -> TrainingBatch:
    if rollouts_per_update <= 0:
        raise ValueError("rollouts_per_update must be positive")
    observations: list[NDArray[np.float32]] = []
    value_inputs: list[NDArray[np.float32]] = []
    raw_actions: list[NDArray[np.float64]] = []
    returns: list[NDArray[np.float64]] = []
    episode_returns: list[float] = []
    for rollout_index in range(rollouts_per_update):
        rollout = collect_rollout(
            actor,
            name="training exploration",
            explore=True,
            seed=update * rollouts_per_update + rollout_index,
            maximum_steps=maximum_steps,
        )
        rollout_observations = rollout.observations[:-1]
        observations.append(rollout_observations)
        value_inputs.append(critic_inputs(rollout_observations))
        raw_actions.append(rollout.raw_actions)
        returns.append(discounted_returns(rollout.rewards, gamma))
        episode_returns.append(rollout.total_reward)
    return TrainingBatch(
        observations=np.concatenate(observations).astype(np.float32),
        critic_inputs=np.concatenate(value_inputs).astype(np.float32),
        raw_actions=np.concatenate(raw_actions).astype(np.float32),
        returns=np.concatenate(returns).astype(np.float32),
        mean_rollout_return=float(np.mean(episode_returns)),
    )


def normal_log_probabilities(
    raw_actions: torch.Tensor,
    means: torch.Tensor,
    standard_deviation: float,
) -> torch.Tensor:
    if standard_deviation <= 0:
        raise ValueError("standard_deviation must be positive")
    distribution = torch.distributions.Normal(means, standard_deviation)
    return distribution.log_prob(raw_actions)


def evaluate_actor(actor: GaussianPolicy, seed: int = 10_000) -> ExplorationRollout:
    return collect_rollout(
        actor,
        name="actor mean action",
        explore=False,
        seed=seed,
        maximum_steps=200,
    )


def final_error_degrees(rollout: ExplorationRollout) -> float:
    error = wrapped_angle_error(math.pi / 3.0, float(rollout.positions[-1]))
    return math.degrees(error)


def actor_mean(actor: GaussianPolicy, observations: NDArray[np.float32]) -> NDArray[np.float64]:
    actor.eval()
    with torch.inference_mode():
        return (
            actor(torch.from_numpy(observations))
            .squeeze(1)
            .numpy()
            .astype(np.float64)
        )


def train_actor_critic(
    updates: int = 30,
    rollouts_per_update: int = 16,
    critic_epochs: int = 10,
    gamma: float = 0.99,
    actor_learning_rate: float = 3e-3,
    critic_learning_rate: float = 3e-3,
    seed: int = 22,
) -> ActorCriticResult:
    if updates <= 0 or critic_epochs <= 0:
        raise ValueError("updates and critic_epochs must be positive")
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1]")
    if actor_learning_rate <= 0 or critic_learning_rate <= 0:
        raise ValueError("learning rates must be positive")
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    actor = GaussianPolicy(standard_deviation=0.35)
    critic = ValueNetwork()
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=actor_learning_rate)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=critic_learning_rate)

    before = evaluate_actor(actor)
    evaluation_returns = [before.total_reward]
    evaluation_errors = [final_error_degrees(before)]
    fixed_observation = initial_observation().reshape(1, -1)
    initial_means = [float(actor_mean(actor, fixed_observation)[0])]
    actor_losses: list[float] = []
    critic_losses: list[float] = []
    sampled_mean_returns: list[float] = []
    start = time.perf_counter()

    for update in range(updates):
        # 1. Use the current Actor to collect fresh on-policy experience.
        batch = collect_training_batch(
            actor,
            update,
            rollouts_per_update,
            gamma,
        )
        observations = torch.from_numpy(batch.observations)
        value_inputs = torch.from_numpy(batch.critic_inputs)
        raw_actions = torch.from_numpy(batch.raw_actions).unsqueeze(1)
        return_targets = torch.from_numpy(batch.returns).unsqueeze(1)

        # 2. Teach the Critic to predict completed-rollout returns.
        critic_loss = torch.tensor(0.0)
        for _ in range(critic_epochs):
            critic_loss = torch.mean((critic(value_inputs) - return_targets) ** 2)
            critic_optimizer.zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), max_norm=1.0)
            critic_optimizer.step()

        # 3. Compare actual return with the Critic's expected return.
        with torch.no_grad():
            advantages = return_targets - critic(value_inputs)
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # 4. Raise likelihood for positive-Advantage samples and lower it for negative ones.
        means = actor(observations)
        log_probabilities = normal_log_probabilities(
            raw_actions,
            means,
            actor.standard_deviation,
        )
        actor_loss = -torch.mean(log_probabilities * advantages)
        actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), max_norm=1.0)
        actor_optimizer.step()

        evaluation = evaluate_actor(actor)
        evaluation_returns.append(evaluation.total_reward)
        evaluation_errors.append(final_error_degrees(evaluation))
        initial_means.append(float(actor_mean(actor, fixed_observation)[0]))
        actor_losses.append(float(actor_loss.item()))
        critic_losses.append(float(critic_loss.item()))
        sampled_mean_returns.append(batch.mean_rollout_return)

    after = evaluate_actor(actor)
    return ActorCriticResult(
        actor=actor,
        critic=critic,
        evaluation_returns=np.asarray(evaluation_returns),
        evaluation_final_errors_degrees=np.asarray(evaluation_errors),
        initial_action_means=np.asarray(initial_means),
        actor_losses=np.asarray(actor_losses),
        critic_losses=np.asarray(critic_losses),
        sampled_mean_returns=np.asarray(sampled_mean_returns),
        before=before,
        after=after,
        training_seconds=time.perf_counter() - start,
    )


def expert_curve(observations: NDArray[np.float32]) -> NDArray[np.float64]:
    return np.asarray([float(pd_expert_policy(item)[0]) for item in observations])


def plot_training(result: ActorCriticResult, path: Path, show: bool = False) -> None:
    matplotlib_config = Path("outputs/.matplotlib")
    matplotlib_config.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_config))
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(15, 10))
    return_axis, mean_axis, trajectory_axis, mapping_axis = axes.flat
    evaluation_updates = np.arange(len(result.evaluation_returns))
    training_updates = np.arange(1, len(result.sampled_mean_returns) + 1)

    return_axis.plot(
        evaluation_updates,
        result.evaluation_returns,
        linewidth=2.4,
        marker="o",
        markersize=3,
        label="deterministic mean-action evaluation",
    )
    return_axis.plot(
        training_updates,
        result.sampled_mean_returns,
        linewidth=1.5,
        alpha=0.8,
        label="sampled training rollouts mean",
    )
    return_axis.set_title("Performance improves, but not monotonically")
    return_axis.set_xlabel("actor update")
    return_axis.set_ylabel("undiscounted episode return")
    return_axis.grid(True, alpha=0.3)
    return_axis.legend(fontsize=8)

    mean_axis.plot(
        evaluation_updates,
        result.initial_action_means,
        color="tab:green",
        linewidth=2.4,
    )
    mean_axis.axhline(0.0, color="black", linewidth=1)
    mean_axis.set_title("Actor changes its usual action at the initial state")
    mean_axis.set_xlabel("actor update")
    mean_axis.set_ylabel("action mean")
    mean_axis.grid(True, alpha=0.3)

    for rollout, color, label in (
        (result.before, "tab:gray", "before training"),
        (result.after, "tab:green", "after training"),
    ):
        trajectory_axis.plot(
            rollout.times,
            np.degrees(rollout.positions),
            color=color,
            linewidth=2.4,
            label=f"{label}: return={rollout.total_reward:.1f}",
        )
    trajectory_axis.axhline(60.0, color="black", linestyle="--", label="target")
    trajectory_axis.set_title("The deterministic Actor becomes a controller")
    trajectory_axis.set_xlabel("time (s)")
    trajectory_axis.set_ylabel("joint angle (deg)")
    trajectory_axis.grid(True, alpha=0.3)
    trajectory_axis.legend(fontsize=8)

    positions = np.linspace(math.radians(-20.0), math.radians(100.0), 250)
    observations = np.asarray(
        [
            [math.sin(q), math.cos(q), 0.0, math.sin(math.pi / 3), math.cos(math.pi / 3)]
            for q in positions
        ],
        dtype=np.float32,
    )
    mapping_axis.plot(
        np.degrees(positions),
        actor_mean(result.actor, observations),
        linewidth=2.4,
        label="learned Actor mean",
    )
    mapping_axis.plot(
        np.degrees(positions),
        expert_curve(observations),
        linestyle="--",
        linewidth=1.8,
        label="PD expert (comparison only)",
    )
    mapping_axis.axvline(60.0, color="black", linestyle=":")
    mapping_axis.set_title("RL learned without expert action labels")
    mapping_axis.set_xlabel("joint angle at zero velocity (deg)")
    mapping_axis.set_ylabel("normalized action")
    mapping_axis.grid(True, alpha=0.3)
    mapping_axis.legend(fontsize=8)

    figure.suptitle(f"Minimal Actor-Critic: {result.training_seconds:.1f} s on CPU", fontsize=14)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    if show:
        plt.show()
    plt.close(figure)


def save_checkpoint(result: ActorCriticResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "actor_state_dict": result.actor.state_dict(),
            "critic_state_dict": result.critic.state_dict(),
            "action_standard_deviation": result.actor.standard_deviation,
        },
        path,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--updates", type=int, default=30)
    parser.add_argument("--rollouts-per-update", type=int, default=16)
    parser.add_argument("--seed", type=int, default=22)
    parser.add_argument("--plot", type=Path, default=Path("outputs/lesson_22_actor_critic.png"))
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/lesson_22_actor_critic.pt"))
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = train_actor_critic(
        updates=args.updates,
        rollouts_per_update=args.rollouts_per_update,
        seed=args.seed,
    )
    plot_training(result, args.plot, args.show)
    save_checkpoint(result, args.checkpoint)
    print("Four operations repeated in every update:")
    print("  1. collect fresh rollouts with the current Actor")
    print("  2. fit Critic(observation, time_remaining) to actual Return")
    print("  3. compute Advantage = Return - Value")
    print("  4. update Actor from log_probability * Advantage")
    print("\nDeterministic evaluation (no exploration noise):")
    print(" update    return   final error   initial action mean")
    checkpoints = sorted(set([0, 5, 10, 15, 20, 25, args.updates]))
    for update in checkpoints:
        if update < len(result.evaluation_returns):
            print(
                f" {update:6d}  {result.evaluation_returns[update]:8.2f}"
                f" {result.evaluation_final_errors_degrees[update]:+11.2f} deg"
                f" {result.initial_action_means[update]:+19.3f}"
            )
    transitions = args.updates * args.rollouts_per_update * 200
    print("\nSummary:")
    print(f"  sampled transitions: {transitions}")
    print(f"  training time: {result.training_seconds:.2f} s")
    print(f"  actor return: {result.before.total_reward:.2f} -> {result.after.total_reward:.2f}")
    print(
        f"  final angle: {math.degrees(result.before.positions[-1]):.2f} deg"
        f" -> {math.degrees(result.after.positions[-1]):.2f} deg"
    )
    print(f"  plot: {args.plot}")
    print(f"  checkpoint: {args.checkpoint}")


if __name__ == "__main__":
    main()
