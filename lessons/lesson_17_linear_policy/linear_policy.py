"""Train a three-parameter linear policy to imitate a pendulum expert."""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from numpy.typing import NDArray

from lessons.lesson_12_gymnasium_env.pendulum_env import (
    Array,
    TorquePendulumEnv,
    pd_expert_policy,
    wrapped_angle_error,
)


@dataclass(frozen=True)
class ExpertDataset:
    features: NDArray[np.float64]
    actions: NDArray[np.float64]
    positions: NDArray[np.float64]
    velocities: NDArray[np.float64]


@dataclass(frozen=True)
class LinearTrainingResult:
    weights: NDArray[np.float64]
    losses: NDArray[np.float64]
    validation_loss: float


@dataclass(frozen=True)
class ClosedLoopRun:
    name: str
    times: NDArray[np.float64]
    positions: NDArray[np.float64]
    velocities: NDArray[np.float64]
    actions: NDArray[np.float64]
    rewards: NDArray[np.float64]

    @property
    def total_reward(self) -> float:
        return float(np.sum(self.rewards))


def make_observation(
    position: float,
    velocity: float,
    target: float,
) -> Array:
    return np.array(
        [
            math.sin(position),
            math.cos(position),
            velocity,
            math.sin(target),
            math.cos(target),
        ],
        dtype=np.float32,
    )


def expert_action(
    position: float,
    velocity: float,
    target: float = math.radians(60.0),
) -> float:
    observation = make_observation(position, velocity, target)
    return float(pd_expert_policy(observation)[0])


def build_expert_dataset(
    position_samples: int = 41,
    velocity_samples: int = 31,
    target: float = math.radians(60.0),
) -> ExpertDataset:
    if position_samples < 2 or velocity_samples < 2:
        raise ValueError("sample counts must be at least two")
    positions_axis = np.linspace(math.radians(-20.0), math.radians(100.0), position_samples)
    velocities_axis = np.linspace(-2.0, 2.0, velocity_samples)
    position_grid, velocity_grid = np.meshgrid(positions_axis, velocities_axis)
    positions = position_grid.ravel()
    velocities = velocity_grid.ravel()
    errors = np.array(
        [wrapped_angle_error(target, position) for position in positions]
    )
    actions = np.array(
        [
            expert_action(position, velocity, target)
            for position, velocity in zip(positions, velocities)
        ]
    )
    return ExpertDataset(
        features=np.column_stack((errors, velocities)),
        actions=actions,
        positions=positions,
        velocities=velocities,
    )


def linear_action(
    error: float | NDArray[np.float64],
    velocity: float | NDArray[np.float64],
    weights: NDArray[np.float64],
    clip: bool = True,
) -> float | NDArray[np.float64]:
    if weights.shape != (3,):
        raise ValueError("weights must have shape (3,)")
    action = weights[0] * error + weights[1] * velocity + weights[2]
    return np.clip(action, -1.0, 1.0) if clip else action


def train_linear_policy(
    train_features: NDArray[np.float64],
    train_actions: NDArray[np.float64],
    validation_features: NDArray[np.float64],
    validation_actions: NDArray[np.float64],
    epochs: int = 500,
    learning_rate: float = 0.05,
) -> LinearTrainingResult:
    """Fit action = w_error*error + w_velocity*velocity + bias by gradient descent."""

    if train_features.ndim != 2 or train_features.shape[1] != 2:
        raise ValueError("features must have shape (samples, 2)")
    if len(train_features) != len(train_actions):
        raise ValueError("training features and actions must have matching rows")
    if epochs <= 0 or learning_rate <= 0:
        raise ValueError("epochs and learning_rate must be positive")

    train_matrix = np.column_stack((train_features, np.ones(len(train_features))))
    validation_matrix = np.column_stack(
        (validation_features, np.ones(len(validation_features)))
    )
    weights = np.zeros(3, dtype=np.float64)
    losses = np.empty(epochs, dtype=np.float64)

    for epoch in range(epochs):
        predictions = train_matrix @ weights
        residuals = predictions - train_actions
        losses[epoch] = float(np.mean(residuals**2))
        gradient = 2.0 * (train_matrix.T @ residuals) / len(train_matrix)
        weights -= learning_rate * gradient

    validation_predictions = np.clip(validation_matrix @ weights, -1.0, 1.0)
    validation_loss = float(np.mean((validation_predictions - validation_actions) ** 2))
    return LinearTrainingResult(
        weights=weights,
        losses=losses,
        validation_loss=validation_loss,
    )


def split_dataset(
    dataset: ExpertDataset,
    validation_fraction: float = 0.2,
    seed: int = 7,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in (0, 1)")
    generator = np.random.default_rng(seed)
    indices = generator.permutation(len(dataset.actions))
    validation_count = int(round(len(indices) * validation_fraction))
    validation_indices = indices[:validation_count]
    train_indices = indices[validation_count:]
    return (
        dataset.features[train_indices],
        dataset.actions[train_indices],
        dataset.features[validation_indices],
        dataset.actions[validation_indices],
    )


def run_closed_loop(
    name: str,
    policy: Callable[[Array], Array],
    initial_position: float = math.radians(-10.0),
) -> ClosedLoopRun:
    env = TorquePendulumEnv()
    observation, _ = env.reset(
        seed=0,
        options={"initial_position": initial_position, "initial_velocity": 0.0},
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
    result = ClosedLoopRun(
        name=name,
        times=np.arange(len(positions), dtype=np.float64) * env.policy_dt,
        positions=np.asarray(positions),
        velocities=np.asarray(velocities),
        actions=np.asarray(actions),
        rewards=np.asarray(rewards),
    )
    env.close()
    return result


def linear_policy_from_weights(weights: NDArray[np.float64]) -> Callable[[Array], Array]:
    def policy(observation: Array) -> Array:
        position = math.atan2(float(observation[0]), float(observation[1]))
        velocity = float(observation[2])
        target = math.atan2(float(observation[3]), float(observation[4]))
        error = wrapped_angle_error(target, position)
        action = linear_action(error, velocity, weights)
        return np.array([action], dtype=np.float32)

    return policy


def plot_results(
    dataset: ExpertDataset,
    training: LinearTrainingResult,
    runs: list[ClosedLoopRun],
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
    mapping_axis, loss_axis, closed_loop_axis = axes
    target = math.radians(60.0)
    positions = np.linspace(math.radians(-20.0), math.radians(100.0), 300)

    for velocity, color in ((-1.0, "tab:blue"), (0.0, "tab:green"), (1.0, "tab:orange")):
        expert = np.array([expert_action(position, velocity, target) for position in positions])
        errors = np.array([wrapped_angle_error(target, position) for position in positions])
        learned = linear_action(errors, np.full_like(errors, velocity), training.weights)
        mapping_axis.plot(
            np.degrees(positions),
            expert,
            color=color,
            linewidth=2.3,
            label=f"expert, qdot={velocity:+.0f}",
        )
        mapping_axis.plot(
            np.degrees(positions),
            learned,
            color=color,
            linestyle="--",
            linewidth=1.8,
            label=f"linear, qdot={velocity:+.0f}",
        )
    mapping_axis.axvline(60.0, color="black", linestyle=":", linewidth=1)
    mapping_axis.set_xlabel("joint angle (deg)")
    mapping_axis.set_ylabel("normalized action")
    mapping_axis.set_title("One model maps many states to actions")
    mapping_axis.grid(True, alpha=0.3)
    mapping_axis.legend(fontsize=7, ncol=2)

    loss_axis.semilogy(training.losses, linewidth=2.5)
    loss_axis.set_xlabel("training epoch")
    loss_axis.set_ylabel("mean squared action error")
    loss_axis.set_title("Three parameters are adjusted from data")
    loss_axis.grid(True, which="both", alpha=0.3)

    for run in runs:
        closed_loop_axis.plot(
            run.times,
            np.degrees(run.positions),
            linewidth=2.3,
            label=f"{run.name}: return={run.total_reward:.1f}",
        )
    closed_loop_axis.axhline(60.0, color="black", linestyle="--", label="target")
    closed_loop_axis.set_xlabel("time (s)")
    closed_loop_axis.set_ylabel("joint angle (deg)")
    closed_loop_axis.set_title("The learned mapping runs every control step")
    closed_loop_axis.grid(True, alpha=0.3)
    closed_loop_axis.legend(fontsize=8)

    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    if show:
        plt.show()
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--plot",
        type=Path,
        default=Path("outputs/lesson_17_linear_policy.png"),
    )
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    target = math.radians(60.0)
    examples = [
        (0.0, 0.0),
        (50.0, 0.0),
        (60.0, 0.0),
        (60.0, 1.0),
        (70.0, 0.0),
    ]
    print("Concrete expert examples:")
    print(" angle  velocity  position error  expert action  torque")
    for angle_degrees, velocity in examples:
        position = math.radians(angle_degrees)
        error = wrapped_angle_error(target, position)
        action = expert_action(position, velocity, target)
        print(
            f" {angle_degrees:5.1f}   {velocity:+7.2f}   "
            f"{math.degrees(error):+10.1f} deg   {action:+10.3f}   "
            f"{8.0*action:+7.3f} Nm"
        )

    dataset = build_expert_dataset()
    train_features, train_actions, validation_features, validation_actions = split_dataset(
        dataset,
        seed=args.seed,
    )
    training = train_linear_policy(
        train_features,
        train_actions,
        validation_features,
        validation_actions,
    )
    print("\nLearned action = w_error*error + w_velocity*velocity + bias")
    print(f"w_error    = {training.weights[0]:+.4f}")
    print(f"w_velocity = {training.weights[1]:+.4f}")
    print(f"bias       = {training.weights[2]:+.4f}")
    print(f"validation MSE = {training.validation_loss:.6f}")

    runs = [
        run_closed_loop(
            "fixed action=0",
            lambda observation: np.array([0.0], dtype=np.float32),
        ),
        run_closed_loop("learned linear", linear_policy_from_weights(training.weights)),
        run_closed_loop(
            "expert",
            lambda observation: pd_expert_policy(observation),
        ),
    ]
    print("\nClosed-loop results from q=-10 deg:")
    for run in runs:
        print(
            f"{run.name:18s} final angle={math.degrees(run.positions[-1]):7.2f} deg, "
            f"return={run.total_reward:8.2f}"
        )

    plot_results(dataset, training, runs, args.plot, show=args.show)
    print(f"\nplot: {args.plot}")


if __name__ == "__main__":
    main()
