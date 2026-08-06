"""Train a small PyTorch policy to imitate the pendulum expert."""

from __future__ import annotations

import argparse
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from numpy.typing import NDArray
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from lessons.lesson_12_gymnasium_env.pendulum_env import (
    Array,
    pd_expert_policy,
)
from lessons.lesson_17_linear_policy.linear_policy import (
    ClosedLoopRun,
    build_expert_dataset,
    linear_policy_from_weights,
    make_observation,
    run_closed_loop,
    split_dataset,
    train_linear_policy,
)


@dataclass(frozen=True)
class NeuralDataset:
    observations: NDArray[np.float32]
    actions: NDArray[np.float32]


@dataclass(frozen=True)
class NeuralTrainingResult:
    model: "PolicyNetwork"
    train_losses: NDArray[np.float64]
    validation_losses: NDArray[np.float64]
    training_seconds: float


class PolicyNetwork(nn.Module):
    """A 5 -> 32 -> 32 -> 1 multilayer perceptron."""

    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(5, 32),
            nn.Tanh(),
            nn.Linear(32, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
            nn.Tanh(),
        )

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        return self.network(observation)


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def build_neural_dataset(
    position_samples: int = 41,
    velocity_samples: int = 25,
    target_degrees: tuple[float, ...] = (30.0, 60.0, 90.0),
) -> NeuralDataset:
    """Generate observations and expert actions for several target angles."""

    if position_samples < 2 or velocity_samples < 2 or not target_degrees:
        raise ValueError("dataset sample counts and targets must be non-empty")
    positions = np.linspace(math.radians(-30.0), math.radians(120.0), position_samples)
    velocities = np.linspace(-4.0, 4.0, velocity_samples)
    observations: list[Array] = []
    actions: list[float] = []
    for target_degrees_value in target_degrees:
        target = math.radians(target_degrees_value)
        for position in positions:
            for velocity in velocities:
                observation = make_observation(position, velocity, target)
                observations.append(observation)
                actions.append(float(pd_expert_policy(observation)[0]))
    return NeuralDataset(
        observations=np.asarray(observations, dtype=np.float32),
        actions=np.asarray(actions, dtype=np.float32).reshape(-1, 1),
    )


def split_neural_dataset(
    dataset: NeuralDataset,
    validation_fraction: float = 0.2,
    seed: int = 7,
) -> tuple[TensorDataset, TensorDataset]:
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in (0, 1)")
    generator = np.random.default_rng(seed)
    indices = generator.permutation(len(dataset.actions))
    validation_count = int(round(len(indices) * validation_fraction))
    validation_indices = indices[:validation_count]
    train_indices = indices[validation_count:]

    observations = torch.from_numpy(dataset.observations)
    actions = torch.from_numpy(dataset.actions)
    train = TensorDataset(observations[train_indices], actions[train_indices])
    validation = TensorDataset(
        observations[validation_indices],
        actions[validation_indices],
    )
    return train, validation


def dataset_loss(
    model: nn.Module,
    dataset: TensorDataset,
    loss_function: nn.Module,
) -> float:
    model.eval()
    observations, actions = dataset.tensors
    with torch.inference_mode():
        predictions = model(observations)
        return float(loss_function(predictions, actions).item())


def train_neural_policy(
    train_dataset: TensorDataset,
    validation_dataset: TensorDataset,
    epochs: int = 200,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    seed: int = 7,
) -> NeuralTrainingResult:
    """Train the MLP with mini-batch supervised learning on CPU."""

    if epochs <= 0 or batch_size <= 0 or learning_rate <= 0:
        raise ValueError("epochs, batch_size, and learning_rate must be positive")
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    model = PolicyNetwork()
    loss_function = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    data_generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=data_generator,
    )
    train_losses = np.empty(epochs, dtype=np.float64)
    validation_losses = np.empty(epochs, dtype=np.float64)
    start = time.perf_counter()

    for epoch in range(epochs):
        model.train()
        total_squared_error = 0.0
        total_samples = 0
        for observations, expert_actions in loader:
            predicted_actions = model(observations)
            loss = loss_function(predicted_actions, expert_actions)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_squared_error += float(loss.item()) * len(observations)
            total_samples += len(observations)
        train_losses[epoch] = total_squared_error / total_samples
        validation_losses[epoch] = dataset_loss(
            model,
            validation_dataset,
            loss_function,
        )

    return NeuralTrainingResult(
        model=model,
        train_losses=train_losses,
        validation_losses=validation_losses,
        training_seconds=time.perf_counter() - start,
    )


def neural_policy(model: PolicyNetwork) -> Callable[[Array], Array]:
    model.eval()

    def policy(observation: Array) -> Array:
        observation_tensor = torch.from_numpy(observation).unsqueeze(0)
        with torch.inference_mode():
            action = model(observation_tensor).squeeze().item()
        return np.array([action], dtype=np.float32)

    return policy


def save_checkpoint(model: PolicyNetwork, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict()}, path)


def load_checkpoint(path: Path) -> PolicyNetwork:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = PolicyNetwork()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def predict_actions(
    model: PolicyNetwork,
    observations: NDArray[np.float32],
) -> NDArray[np.float64]:
    model.eval()
    with torch.inference_mode():
        return model(torch.from_numpy(observations)).squeeze(1).numpy().astype(float)


def plot_results(
    training: NeuralTrainingResult,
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
    loss_axis, mapping_axis, closed_loop_axis = axes

    loss_axis.semilogy(training.train_losses, linewidth=2.3, label="train loss")
    loss_axis.semilogy(
        training.validation_losses,
        linewidth=2.3,
        label="validation loss",
    )
    loss_axis.set_xlabel("epoch")
    loss_axis.set_ylabel("action MSE")
    loss_axis.set_title(f"CPU training took {training.training_seconds:.2f} s")
    loss_axis.grid(True, which="both", alpha=0.3)
    loss_axis.legend(fontsize=8)

    target = math.radians(60.0)
    position_axis = np.linspace(math.radians(-20.0), math.radians(100.0), 300)
    for velocity, color in ((-1.0, "tab:blue"), (0.0, "tab:green"), (1.0, "tab:orange")):
        observations = np.asarray(
            [make_observation(position, velocity, target) for position in position_axis],
            dtype=np.float32,
        )
        expert = np.array([float(pd_expert_policy(item)[0]) for item in observations])
        network = predict_actions(training.model, observations)
        mapping_axis.plot(
            np.degrees(position_axis),
            expert,
            color=color,
            linewidth=2.2,
            label=f"expert qdot={velocity:+.0f}",
        )
        mapping_axis.plot(
            np.degrees(position_axis),
            network,
            color=color,
            linestyle="--",
            linewidth=1.8,
            label=f"network qdot={velocity:+.0f}",
        )
    mapping_axis.axvline(60.0, color="black", linestyle=":", linewidth=1)
    mapping_axis.set_xlabel("joint angle (deg)")
    mapping_axis.set_ylabel("normalized action")
    mapping_axis.set_title("Hidden layers learn the nonlinear mapping")
    mapping_axis.grid(True, alpha=0.3)
    mapping_axis.legend(fontsize=7, ncol=2)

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
    closed_loop_axis.set_title("Supervised action accuracy must survive closed loop")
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
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--plot",
        type=Path,
        default=Path("outputs/lesson_18_neural_imitation.png"),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("outputs/lesson_18_policy.pt"),
    )
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = build_neural_dataset()
    train_dataset, validation_dataset = split_neural_dataset(dataset, seed=args.seed)
    training = train_neural_policy(
        train_dataset,
        validation_dataset,
        epochs=args.epochs,
        seed=args.seed,
    )
    save_checkpoint(training.model, args.checkpoint)
    restored_model = load_checkpoint(args.checkpoint)

    print("Network:")
    print("  observation batch: [batch, 5]")
    print("  Linear 1:          [batch, 5]  -> [batch, 32]")
    print("  Linear 2:          [batch, 32] -> [batch, 32]")
    print("  Linear 3:          [batch, 32] -> [batch, 1]")
    print(f"  trainable parameters: {count_parameters(training.model)}")
    print(f"dataset: {len(train_dataset)} train, {len(validation_dataset)} validation")
    print(f"CPU training time: {training.training_seconds:.3f} s")
    print(
        f"loss: train {training.train_losses[0]:.6f} -> "
        f"{training.train_losses[-1]:.6f}, "
        f"validation -> {training.validation_losses[-1]:.6f}"
    )

    linear_dataset = build_expert_dataset()
    linear_train_x, linear_train_y, linear_val_x, linear_val_y = split_dataset(
        linear_dataset,
        seed=args.seed,
    )
    linear_training = train_linear_policy(
        linear_train_x,
        linear_train_y,
        linear_val_x,
        linear_val_y,
    )
    runs = [
        run_closed_loop("linear", linear_policy_from_weights(linear_training.weights)),
        run_closed_loop("neural", neural_policy(restored_model)),
        run_closed_loop("expert", lambda observation: pd_expert_policy(observation)),
    ]
    print("\nClosed-loop results from q=-10 deg:")
    for run in runs:
        print(
            f"{run.name:8s} final angle={math.degrees(run.positions[-1]):7.2f} deg, "
            f"return={run.total_reward:8.2f}"
        )

    plot_results(training, runs, args.plot, show=args.show)
    print(f"plot: {args.plot}")
    print(f"checkpoint: {args.checkpoint}")


if __name__ == "__main__":
    main()
