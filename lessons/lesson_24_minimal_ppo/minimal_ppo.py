"""Train the single-link policy with a compact, inspectable PPO loop."""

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

from lessons.lesson_12_gymnasium_env.pendulum_env import Array, pd_expert_policy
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
from lessons.lesson_22_actor_critic.actor_critic import (
    actor_mean,
    evaluate_actor,
    final_error_degrees,
    initial_observation,
)


@dataclass(frozen=True)
class PPORolloutBatch:
    observations: NDArray[np.float32]
    critic_inputs: NDArray[np.float32]
    raw_actions: NDArray[np.float32]
    returns: NDArray[np.float32]
    old_log_probabilities: NDArray[np.float32]
    mean_sampled_return: float


@dataclass(frozen=True)
class PPOTrainingResult:
    actor: GaussianPolicy
    critic: ValueNetwork
    evaluation_returns: NDArray[np.float64]
    evaluation_errors_degrees: NDArray[np.float64]
    initial_action_means: NDArray[np.float64]
    sampled_mean_returns: NDArray[np.float64]
    actor_losses: NDArray[np.float64]
    critic_losses: NDArray[np.float64]
    clip_fractions: NDArray[np.float64]
    approximate_kls: NDArray[np.float64]
    first_batch_example_advantage: float
    first_batch_example_ratios: NDArray[np.float64]
    first_batch_clip_fractions: NDArray[np.float64]
    before: ExplorationRollout
    after: ExplorationRollout
    training_seconds: float
    transitions: int


def collect_ppo_batch(
    actor: GaussianPolicy,
    update: int,
    rollouts_per_update: int,
    gamma: float,
    maximum_steps: int = 200,
) -> PPORolloutBatch:
    """Collect data once and freeze every field needed by PPO epochs."""

    if rollouts_per_update <= 0 or maximum_steps <= 0:
        raise ValueError("rollout counts and steps must be positive")
    observations: list[NDArray[np.float32]] = []
    value_inputs: list[NDArray[np.float32]] = []
    raw_actions: list[NDArray[np.float64]] = []
    returns: list[NDArray[np.float64]] = []
    old_log_probabilities: list[NDArray[np.float64]] = []
    episode_returns: list[float] = []
    for rollout_index in range(rollouts_per_update):
        rollout = collect_rollout(
            actor,
            name="PPO old-policy rollout",
            explore=True,
            seed=update * rollouts_per_update + rollout_index,
            maximum_steps=maximum_steps,
        )
        rollout_observations = rollout.observations[:-1]
        observations.append(rollout_observations)
        value_inputs.append(critic_inputs(rollout_observations))
        raw_actions.append(rollout.raw_actions)
        returns.append(discounted_returns(rollout.rewards, gamma))
        old_log_probabilities.append(rollout.log_probabilities)
        episode_returns.append(rollout.total_reward)
    return PPORolloutBatch(
        observations=np.concatenate(observations).astype(np.float32),
        critic_inputs=np.concatenate(value_inputs).astype(np.float32),
        raw_actions=np.concatenate(raw_actions).astype(np.float32),
        returns=np.concatenate(returns).astype(np.float32),
        old_log_probabilities=np.concatenate(old_log_probabilities).astype(np.float32),
        mean_sampled_return=float(np.mean(episode_returns)),
    )


def normalized_advantages(
    critic: ValueNetwork,
    value_inputs: torch.Tensor,
    return_targets: torch.Tensor,
) -> torch.Tensor:
    """Freeze one advantage target per transition before PPO epochs start."""

    with torch.no_grad():
        advantages = return_targets - critic(value_inputs)
        return (advantages - advantages.mean()) / (advantages.std() + 1e-8)


def ppo_actor_objective(
    new_log_probabilities: torch.Tensor,
    old_log_probabilities: torch.Tensor,
    advantages: torch.Tensor,
    clip_epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not 0.0 < clip_epsilon < 1.0:
        raise ValueError("clip_epsilon must be in (0, 1)")
    ratios = torch.exp(new_log_probabilities - old_log_probabilities)
    ordinary = ratios * advantages
    clipped = torch.clamp(
        ratios,
        1.0 - clip_epsilon,
        1.0 + clip_epsilon,
    ) * advantages
    return torch.minimum(ordinary, clipped), ratios


def active_clip_mask(
    ratios: torch.Tensor,
    advantages: torch.Tensor,
    clip_epsilon: float,
) -> torch.Tensor:
    """Samples whose favorable direction is currently on PPO's plateau."""

    return ((advantages >= 0) & (ratios > 1.0 + clip_epsilon)) | (
        (advantages < 0) & (ratios < 1.0 - clip_epsilon)
    )


def full_batch_diagnostics(
    actor: GaussianPolicy,
    observations: torch.Tensor,
    raw_actions: torch.Tensor,
    old_log_probabilities: torch.Tensor,
    advantages: torch.Tensor,
    clip_epsilon: float,
) -> tuple[float, float, float]:
    """Return first-sample ratio, active clip fraction, and nonnegative approx KL."""

    with torch.no_grad():
        means = actor(observations)
        new_log_probabilities = torch.distributions.Normal(
            means,
            actor.standard_deviation,
        ).log_prob(raw_actions)
        log_ratios = new_log_probabilities - old_log_probabilities
        ratios = torch.exp(log_ratios)
        clip_fraction = active_clip_mask(ratios, advantages, clip_epsilon).float().mean()
        approximate_kl = torch.mean((ratios - 1.0) - log_ratios)
    return (
        float(ratios[0].item()),
        float(clip_fraction.item()),
        float(approximate_kl.item()),
    )


def train_minimal_ppo(
    updates: int = 20,
    rollouts_per_update: int = 16,
    ppo_epochs: int = 4,
    mini_batch_size: int = 400,
    gamma: float = 0.99,
    clip_epsilon: float = 0.2,
    actor_learning_rate: float = 3e-4,
    critic_learning_rate: float = 1e-3,
    seed: int = 24,
) -> PPOTrainingResult:
    if updates <= 0 or ppo_epochs <= 0 or mini_batch_size <= 0:
        raise ValueError("updates, epochs, and mini_batch_size must be positive")
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1]")
    if actor_learning_rate <= 0 or critic_learning_rate <= 0:
        raise ValueError("learning rates must be positive")
    if not 0.0 < clip_epsilon < 1.0:
        raise ValueError("clip_epsilon must be in (0, 1)")

    torch.manual_seed(seed)
    torch.set_num_threads(1)
    actor = GaussianPolicy(standard_deviation=0.35)
    critic = ValueNetwork()
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=actor_learning_rate)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=critic_learning_rate)
    shuffle_generator = torch.Generator().manual_seed(seed)

    before = evaluate_actor(actor)
    evaluation_returns = [before.total_reward]
    evaluation_errors = [final_error_degrees(before)]
    fixed_observation = initial_observation().reshape(1, -1)
    initial_means = [float(actor_mean(actor, fixed_observation)[0])]
    sampled_mean_returns: list[float] = []
    actor_losses: list[float] = []
    critic_losses: list[float] = []
    clip_fractions: list[float] = []
    approximate_kls: list[float] = []
    first_batch_example_advantage = math.nan
    first_batch_example_ratios: list[float] = []
    first_batch_clip_fractions: list[float] = []
    start = time.perf_counter()

    for update in range(updates):
        # The following arrays remain fixed throughout all epochs of this update.
        batch = collect_ppo_batch(actor, update, rollouts_per_update, gamma)
        observations = torch.from_numpy(batch.observations)
        value_inputs = torch.from_numpy(batch.critic_inputs)
        raw_actions = torch.from_numpy(batch.raw_actions).unsqueeze(1)
        return_targets = torch.from_numpy(batch.returns).unsqueeze(1)
        old_log_probabilities = torch.from_numpy(
            batch.old_log_probabilities
        ).unsqueeze(1)
        advantages = normalized_advantages(critic, value_inputs, return_targets)
        if update == 0:
            first_batch_example_advantage = float(advantages[0].item())
            ratio, fraction, _ = full_batch_diagnostics(
                actor,
                observations,
                raw_actions,
                old_log_probabilities,
                advantages,
                clip_epsilon,
            )
            first_batch_example_ratios.append(ratio)
            first_batch_clip_fractions.append(fraction)

        last_actor_losses: list[float] = []
        last_critic_losses: list[float] = []
        sample_count = len(observations)
        for epoch in range(ppo_epochs):
            indices = torch.randperm(sample_count, generator=shuffle_generator)
            epoch_actor_losses: list[float] = []
            epoch_critic_losses: list[float] = []
            for start_index in range(0, sample_count, mini_batch_size):
                mini_indices = indices[start_index : start_index + mini_batch_size]
                means = actor(observations[mini_indices])
                new_log_probabilities = torch.distributions.Normal(
                    means,
                    actor.standard_deviation,
                ).log_prob(raw_actions[mini_indices])
                objective, _ = ppo_actor_objective(
                    new_log_probabilities,
                    old_log_probabilities[mini_indices],
                    advantages[mini_indices],
                    clip_epsilon,
                )
                actor_loss = -objective.mean()
                actor_optimizer.zero_grad()
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), max_norm=0.5)
                actor_optimizer.step()

                critic_loss = torch.mean(
                    (critic(value_inputs[mini_indices]) - return_targets[mini_indices]) ** 2
                )
                critic_optimizer.zero_grad()
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), max_norm=1.0)
                critic_optimizer.step()
                epoch_actor_losses.append(float(actor_loss.item()))
                epoch_critic_losses.append(float(critic_loss.item()))
            last_actor_losses = epoch_actor_losses
            last_critic_losses = epoch_critic_losses
            if update == 0:
                ratio, fraction, _ = full_batch_diagnostics(
                    actor,
                    observations,
                    raw_actions,
                    old_log_probabilities,
                    advantages,
                    clip_epsilon,
                )
                first_batch_example_ratios.append(ratio)
                first_batch_clip_fractions.append(fraction)

        _, clip_fraction, approximate_kl = full_batch_diagnostics(
            actor,
            observations,
            raw_actions,
            old_log_probabilities,
            advantages,
            clip_epsilon,
        )
        evaluation = evaluate_actor(actor)
        evaluation_returns.append(evaluation.total_reward)
        evaluation_errors.append(final_error_degrees(evaluation))
        initial_means.append(float(actor_mean(actor, fixed_observation)[0]))
        sampled_mean_returns.append(batch.mean_sampled_return)
        actor_losses.append(float(np.mean(last_actor_losses)))
        critic_losses.append(float(np.mean(last_critic_losses)))
        clip_fractions.append(clip_fraction)
        approximate_kls.append(approximate_kl)

    after = evaluate_actor(actor)
    transitions = updates * rollouts_per_update * 200
    return PPOTrainingResult(
        actor=actor,
        critic=critic,
        evaluation_returns=np.asarray(evaluation_returns),
        evaluation_errors_degrees=np.asarray(evaluation_errors),
        initial_action_means=np.asarray(initial_means),
        sampled_mean_returns=np.asarray(sampled_mean_returns),
        actor_losses=np.asarray(actor_losses),
        critic_losses=np.asarray(critic_losses),
        clip_fractions=np.asarray(clip_fractions),
        approximate_kls=np.asarray(approximate_kls),
        first_batch_example_advantage=first_batch_example_advantage,
        first_batch_example_ratios=np.asarray(first_batch_example_ratios),
        first_batch_clip_fractions=np.asarray(first_batch_clip_fractions),
        before=before,
        after=after,
        training_seconds=time.perf_counter() - start,
        transitions=transitions,
    )


def expert_actions(observations: NDArray[np.float32]) -> NDArray[np.float64]:
    return np.asarray([float(pd_expert_policy(item)[0]) for item in observations])


def plot_training(result: PPOTrainingResult, path: Path, show: bool = False) -> None:
    matplotlib_config = Path("outputs/.matplotlib")
    matplotlib_config.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_config))
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(15, 10))
    return_axis, reuse_axis, trajectory_axis, mapping_axis = axes.flat
    evaluation_updates = np.arange(len(result.evaluation_returns))
    training_updates = np.arange(1, len(result.sampled_mean_returns) + 1)

    return_axis.plot(
        evaluation_updates,
        result.evaluation_returns,
        marker="o",
        linewidth=2.4,
        label="PPO deterministic evaluation",
    )
    return_axis.plot(
        training_updates,
        result.sampled_mean_returns,
        linewidth=1.5,
        label="sampled rollout mean",
    )
    return_axis.scatter(
        [30],
        [171.01],
        marker="*",
        s=140,
        color="tab:purple",
        label="lesson 22: 96k transitions",
    )
    return_axis.set_title("PPO reuses each rollout batch for four epochs")
    return_axis.set_xlabel("policy update")
    return_axis.set_ylabel("undiscounted episode return")
    return_axis.grid(True, alpha=0.3)
    return_axis.legend(fontsize=8)

    epochs = np.arange(len(result.first_batch_example_ratios))
    reuse_axis.plot(
        epochs,
        result.first_batch_example_ratios,
        marker="o",
        linewidth=2.3,
        label="transition 0 ratio",
    )
    reuse_axis.plot(
        epochs,
        result.first_batch_clip_fractions,
        marker="o",
        linewidth=2.3,
        label="active clip fraction",
    )
    reuse_axis.axhline(1.2, color="black", linestyle="--", linewidth=1)
    reuse_axis.axhline(0.8, color="gray", linestyle="--", linewidth=1)
    reuse_axis.set_title("Same fixed batch, changing current Actor")
    reuse_axis.set_xlabel("epoch within first rollout batch (0 = before training)")
    reuse_axis.set_ylabel("ratio / fraction")
    reuse_axis.grid(True, alpha=0.3)
    reuse_axis.legend(fontsize=8)

    for rollout, color, label in (
        (result.before, "tab:gray", "before PPO"),
        (result.after, "tab:green", "after PPO"),
    ):
        trajectory_axis.plot(
            rollout.times,
            np.degrees(rollout.positions),
            color=color,
            linewidth=2.4,
            label=f"{label}: return={rollout.total_reward:.1f}",
        )
    trajectory_axis.axhline(60.0, color="black", linestyle="--", label="target")
    trajectory_axis.set_title("Independent evaluation uses Actor mean only")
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
        label="PPO Actor mean",
    )
    mapping_axis.plot(
        np.degrees(positions),
        expert_actions(observations),
        linestyle="--",
        linewidth=1.8,
        label="PD expert (comparison only)",
    )
    mapping_axis.axvline(60.0, color="black", linestyle=":")
    mapping_axis.set_title("The deployed artifact is still only the Actor")
    mapping_axis.set_xlabel("joint angle at zero velocity (deg)")
    mapping_axis.set_ylabel("normalized action")
    mapping_axis.grid(True, alpha=0.3)
    mapping_axis.legend(fontsize=8)

    figure.suptitle(f"Minimal PPO: {result.training_seconds:.1f} s on CPU", fontsize=14)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    if show:
        plt.show()
    plt.close(figure)


def save_checkpoint(result: PPOTrainingResult, path: Path) -> None:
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
    parser.add_argument("--updates", type=int, default=20)
    parser.add_argument("--rollouts-per-update", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--mini-batch-size", type=int, default=400)
    parser.add_argument("--seed", type=int, default=24)
    parser.add_argument("--plot", type=Path, default=Path("outputs/lesson_24_minimal_ppo.png"))
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/lesson_24_minimal_ppo.pt"))
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = train_minimal_ppo(
        updates=args.updates,
        rollouts_per_update=args.rollouts_per_update,
        ppo_epochs=args.epochs,
        mini_batch_size=args.mini_batch_size,
        seed=args.seed,
    )
    plot_training(result, args.plot, args.show)
    save_checkpoint(result, args.checkpoint)

    print("One PPO batch has two kinds of fields:")
    print("  fixed: obs, raw action, old log probability, Return, Advantage")
    print("  recomputed: current mean, new log probability, ratio, Actor loss")
    print("\nFirst rollout batch reused across epochs:")
    print(
        f"  transition 0 fixed normalized Advantage:"
        f" {result.first_batch_example_advantage:+.3f}"
    )
    print(" epoch   example ratio   active clip fraction")
    for epoch, (ratio, fraction) in enumerate(
        zip(result.first_batch_example_ratios, result.first_batch_clip_fractions)
    ):
        print(f" {epoch:5d}      {ratio:8.3f}          {fraction:8.1%}")

    print("\nDeterministic evaluation:")
    print(" update    return   final error   initial action mean")
    checkpoints = sorted(set([0, 4, 8, 12, 16, args.updates]))
    for update in checkpoints:
        if update < len(result.evaluation_returns):
            print(
                f" {update:6d}  {result.evaluation_returns[update]:8.2f}"
                f" {result.evaluation_errors_degrees[update]:+11.2f} deg"
                f" {result.initial_action_means[update]:+19.3f}"
            )
    print("\nSummary:")
    print(f"  sampled transitions: {result.transitions}")
    print(f"  PPO epochs per batch: {args.epochs}")
    print(f"  mini-batch size: {args.mini_batch_size}")
    print(f"  training time: {result.training_seconds:.2f} s")
    print(f"  return: {result.before.total_reward:.2f} -> {result.after.total_reward:.2f}")
    print(
        f"  final angle: {math.degrees(result.before.positions[-1]):.2f} deg"
        f" -> {math.degrees(result.after.positions[-1]):.2f} deg"
    )
    print("  lesson 22 reference: 171.01 return from 96,000 transitions")
    print(f"  plot: {args.plot}")
    print(f"  checkpoint: {args.checkpoint}")


if __name__ == "__main__":
    main()
