"""Compute returns from a real rollout and fit a small value predictor."""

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
from torch import nn

from lessons.lesson_20_policy_exploration.policy_exploration import (
    GaussianPolicy,
    collect_rollout,
    save_rollout_csv,
)


@dataclass(frozen=True)
class LoggedRollout:
    observations: NDArray[np.float32]
    actions: NDArray[np.float32]
    rewards: NDArray[np.float32]
    policy_dt: float = 0.02


@dataclass(frozen=True)
class ValueDataset:
    critic_inputs: NDArray[np.float32]
    returns: NDArray[np.float32]


@dataclass(frozen=True)
class ValueTrainingResult:
    model: "ValueNetwork"
    target_mean: float
    target_std: float
    rmse_history: NDArray[np.float64]
    training_seconds: float


class ValueNetwork(nn.Module):
    """Predict future score from observation plus remaining episode fraction."""

    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(6, 32),
            nn.Tanh(),
            nn.Linear(32, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.network(observations)


def discounted_returns(
    rewards: NDArray[np.floating],
    gamma: float = 0.99,
) -> NDArray[np.float64]:
    """Compute G_t = r_t + gamma*G_(t+1) after a rollout has finished."""

    if rewards.ndim != 1:
        raise ValueError("rewards must be one-dimensional")
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1]")
    returns = np.empty(len(rewards), dtype=np.float64)
    future_score = 0.0
    for step in range(len(rewards) - 1, -1, -1):
        future_score = float(rewards[step]) + gamma * future_score
        returns[step] = future_score
    return returns


def load_rollout_csv(path: Path) -> LoggedRollout:
    if not path.exists():
        raise FileNotFoundError(f"rollout CSV does not exist: {path}")
    table = np.genfromtxt(path, delimiter=",", names=True, dtype=np.float64)
    table = np.atleast_1d(table)
    observations = np.column_stack(
        [table[name] for name in ("sin_q", "cos_q", "qdot", "sin_target", "cos_target")]
    ).astype(np.float32)
    return LoggedRollout(
        observations=observations,
        actions=np.asarray(table["applied_action"], dtype=np.float32),
        rewards=np.asarray(table["reward"], dtype=np.float32),
    )


def critic_inputs(observations: NDArray[np.float32]) -> NDArray[np.float32]:
    """Add time remaining because this lesson defines a finite four-second task."""

    if observations.ndim != 2 or observations.shape[1] != 5 or len(observations) == 0:
        raise ValueError("observations must have shape (N, 5)")
    remaining_fraction = np.linspace(
        1.0,
        1.0 / len(observations),
        len(observations),
        dtype=np.float32,
    ).reshape(-1, 1)
    return np.column_stack((observations, remaining_fraction)).astype(np.float32)


def ensure_rollout_csv(path: Path, policy: GaussianPolicy, seed: int = 7) -> None:
    """Recreate lesson 20's public simulation data when it is absent."""

    if path.exists():
        return
    rollout = collect_rollout(
        policy,
        name="training: sampled actions",
        explore=True,
        seed=seed,
    )
    save_rollout_csv(rollout, path)


def build_value_dataset(
    policy: GaussianPolicy,
    rollout_count: int = 64,
    gamma: float = 0.99,
    first_seed: int = 100,
    maximum_steps: int = 200,
) -> ValueDataset:
    """Generate experience only; no expert actions are requested."""

    if rollout_count <= 0:
        raise ValueError("rollout_count must be positive")
    inputs: list[NDArray[np.float32]] = []
    return_targets: list[NDArray[np.float64]] = []
    for seed in range(first_seed, first_seed + rollout_count):
        rollout = collect_rollout(
            policy,
            name=f"experience-{seed}",
            explore=True,
            seed=seed,
            maximum_steps=maximum_steps,
        )
        inputs.append(critic_inputs(rollout.observations[:-1]))
        return_targets.append(discounted_returns(rollout.rewards, gamma))
    return ValueDataset(
        critic_inputs=np.concatenate(inputs).astype(np.float32),
        returns=np.concatenate(return_targets).astype(np.float32),
    )


def train_value_network(
    dataset: ValueDataset,
    epochs: int = 240,
    learning_rate: float = 3e-3,
    seed: int = 21,
) -> ValueTrainingResult:
    """Fit V(s) to completed-rollout returns with ordinary regression."""

    if epochs <= 0 or learning_rate <= 0:
        raise ValueError("epochs and learning_rate must be positive")
    if len(dataset.critic_inputs) == 0 or len(dataset.critic_inputs) != len(dataset.returns):
        raise ValueError("dataset must contain aligned observations and returns")
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    model = ValueNetwork()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    inputs = torch.from_numpy(dataset.critic_inputs)
    target_mean = float(np.mean(dataset.returns))
    target_std = max(float(np.std(dataset.returns)), 1e-6)
    normalized_targets = torch.from_numpy(
        ((dataset.returns - target_mean) / target_std).astype(np.float32)
    ).unsqueeze(1)
    rmse_history = np.empty(epochs, dtype=np.float64)
    start = time.perf_counter()
    for epoch in range(epochs):
        predictions = model(inputs)
        loss = torch.mean((predictions - normalized_targets) ** 2)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        rmse_history[epoch] = math.sqrt(float(loss.item())) * target_std
    return ValueTrainingResult(
        model=model,
        target_mean=target_mean,
        target_std=target_std,
        rmse_history=rmse_history,
        training_seconds=time.perf_counter() - start,
    )


def predict_values(
    training: ValueTrainingResult,
    observations: NDArray[np.float32],
) -> NDArray[np.float64]:
    training.model.eval()
    with torch.inference_mode():
        inputs = torch.from_numpy(critic_inputs(observations))
        normalized = training.model(inputs).squeeze(1).numpy()
    return normalized.astype(np.float64) * training.target_std + training.target_mean


def selected_steps(length: int, policy_dt: float) -> list[int]:
    requested_seconds = (0.0, 1.0, 2.0, 3.0)
    return [
        min(int(round(seconds / policy_dt)), length - 1)
        for seconds in requested_seconds
    ]


def plot_results(
    rollout: LoggedRollout,
    returns: NDArray[np.float64],
    values: NDArray[np.float64],
    training: ValueTrainingResult,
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

    times = np.arange(len(rollout.rewards)) * rollout.policy_dt
    advantages = returns - values
    figure, axes = plt.subplots(2, 2, figsize=(15, 10))
    score_axis, prediction_axis, advantage_axis, learning_axis = axes.flat

    score_axis.plot(times, rollout.rewards, label="one-step reward", linewidth=1.8)
    score_axis.plot(times, returns, label="actual future return", linewidth=2.2)
    score_axis.set_title("Reward is local; Return contains the later rewards")
    score_axis.set_xlabel("time (s)")
    score_axis.set_ylabel("score")
    score_axis.grid(True, alpha=0.3)
    score_axis.legend(fontsize=8)

    prediction_axis.plot(times, returns, label="actual G after rollout", linewidth=2.2)
    prediction_axis.plot(times, values, label="Value prediction before future", linewidth=2.2)
    prediction_axis.set_title("Value predicts the ordinary future score")
    prediction_axis.set_xlabel("time (s)")
    prediction_axis.set_ylabel("discounted future score")
    prediction_axis.grid(True, alpha=0.3)
    prediction_axis.legend(fontsize=8)

    advantage_axis.axhline(0.0, color="black", linewidth=1)
    advantage_axis.fill_between(
        times,
        advantages,
        0.0,
        where=advantages >= 0,
        color="tab:green",
        alpha=0.45,
        label="better than expected",
    )
    advantage_axis.fill_between(
        times,
        advantages,
        0.0,
        where=advantages < 0,
        color="tab:red",
        alpha=0.4,
        label="worse than expected",
    )
    advantage_axis.set_title("Advantage = actual Return - predicted Value")
    advantage_axis.set_xlabel("time (s)")
    advantage_axis.set_ylabel("advantage")
    advantage_axis.grid(True, alpha=0.3)
    advantage_axis.legend(fontsize=8)

    learning_axis.plot(training.rmse_history, color="tab:purple", linewidth=2.2)
    learning_axis.set_title(f"Value regression took {training.training_seconds:.2f} s")
    learning_axis.set_xlabel("training epoch")
    learning_axis.set_ylabel("training return RMSE")
    learning_axis.grid(True, alpha=0.3)

    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    if show:
        plt.show()
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--rollouts", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=240)
    parser.add_argument("--csv", type=Path, default=Path("outputs/lesson_20_rollout.csv"))
    parser.add_argument("--plot", type=Path, default=Path("outputs/lesson_21_rollout_value_advantage.png"))
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(7)
    policy = GaussianPolicy(standard_deviation=0.35)
    ensure_rollout_csv(args.csv, policy)
    logged = load_rollout_csv(args.csv)
    returns = discounted_returns(logged.rewards, args.gamma)

    dataset = build_value_dataset(
        policy,
        rollout_count=args.rollouts,
        gamma=args.gamma,
    )
    training = train_value_network(dataset, epochs=args.epochs)
    values = predict_values(training, logged.observations)
    advantages = returns - values
    plot_results(logged, returns, values, training, args.plot, args.show)

    print("The last three rows show the backward calculation:")
    print(" step   reward   next return   return = reward + gamma * next")
    for step in range(len(logged.rewards) - 1, len(logged.rewards) - 4, -1):
        next_return = returns[step + 1] if step + 1 < len(returns) else 0.0
        print(
            f" {step:4d}  {logged.rewards[step]:+7.4f}"
            f"   {next_return:+10.4f}   {returns[step]:+10.4f}"
        )

    print("\nFour moments from the held-out CSV rollout:")
    print(" time   q(deg)  action  reward   actual G  predicted V  advantage")
    for step in selected_steps(len(logged.rewards), logged.policy_dt):
        position = math.degrees(
            math.atan2(
                float(logged.observations[step, 0]),
                float(logged.observations[step, 1]),
            )
        )
        print(
            f" {step * logged.policy_dt:4.1f}s {position:+7.2f}"
            f" {logged.actions[step]:+7.3f} {logged.rewards[step]:+7.3f}"
            f" {returns[step]:+10.3f} {values[step]:+12.3f}"
            f" {advantages[step]:+10.3f}"
        )

    held_out_rmse = math.sqrt(float(np.mean((returns - values) ** 2)))
    print("\nValue learning summary (actor was not updated):")
    print(f"  experience: {args.rollouts} rollouts, {len(dataset.returns)} transitions")
    print(f"  gamma: {args.gamma:.2f}; one policy step: {logged.policy_dt * 1000:.0f} ms")
    print(
        f"  training RMSE: {training.rmse_history[0]:.3f}"
        f" -> {training.rmse_history[-1]:.3f}"
    )
    print(f"  held-out rollout RMSE: {held_out_rmse:.3f}")
    print(f"  value training time: {training.training_seconds:.2f} s")
    print(f"  plot: {args.plot}")


if __name__ == "__main__":
    main()
