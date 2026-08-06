"""Load a trained policy and evaluate inference, settling, and distribution shift."""

from __future__ import annotations

import argparse
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from numpy.typing import NDArray
import torch

from lessons.lesson_12_gymnasium_env.pendulum_env import (
    Array,
    TorquePendulumEnv,
    pd_expert_policy,
    wrapped_angle_error,
)
from lessons.lesson_18_neural_imitation.neural_imitation import (
    PolicyNetwork,
    load_checkpoint,
)


@dataclass(frozen=True)
class EvaluationRun:
    name: str
    target_degrees: float
    initial_degrees: float
    times: NDArray[np.float64]
    positions: NDArray[np.float64]
    velocities: NDArray[np.float64]
    actions: NDArray[np.float64]
    rewards: NDArray[np.float64]
    inference_microseconds: NDArray[np.float64]
    policy_dt: float

    @property
    def errors(self) -> NDArray[np.float64]:
        target = math.radians(self.target_degrees)
        return np.array(
            [wrapped_angle_error(target, position) for position in self.positions]
        )

    @property
    def final_error_degrees(self) -> float:
        return math.degrees(float(self.errors[-1]))

    @property
    def total_reward(self) -> float:
        return float(np.sum(self.rewards))


@dataclass(frozen=True)
class RunMetrics:
    whole_rms_degrees: float
    steady_window_rms_degrees: float
    final_error_degrees: float
    settling_time: float | None
    steady_time: float | None
    mean_inference_microseconds: float


def timed_neural_policy(model: PolicyNetwork) -> Callable[[Array], tuple[Array, float]]:
    model.eval()
    torch.set_num_threads(1)

    def policy(observation: Array) -> tuple[Array, float]:
        start = time.perf_counter_ns()
        with torch.inference_mode():
            action = model(torch.from_numpy(observation).unsqueeze(0)).squeeze().item()
        elapsed_microseconds = (time.perf_counter_ns() - start) / 1_000.0
        return np.array([action], dtype=np.float32), elapsed_microseconds

    return policy


def timed_function_policy(
    function: Callable[[Array], Array],
) -> Callable[[Array], tuple[Array, float]]:
    def policy(observation: Array) -> tuple[Array, float]:
        start = time.perf_counter_ns()
        action = function(observation)
        return action, (time.perf_counter_ns() - start) / 1_000.0

    return policy


def run_evaluation(
    name: str,
    policy: Callable[[Array], tuple[Array, float]],
    target_degrees: float,
    initial_degrees: float,
    initial_velocity: float = 0.0,
) -> EvaluationRun:
    env = TorquePendulumEnv(target_position=math.radians(target_degrees))
    observation, _ = env.reset(
        seed=0,
        options={
            "initial_position": math.radians(initial_degrees),
            "initial_velocity": initial_velocity,
        },
    )
    positions = [env.position]
    velocities = [env.velocity]
    actions: list[float] = []
    rewards: list[float] = []
    inference_microseconds: list[float] = []
    terminated = truncated = False
    while not (terminated or truncated):
        action, elapsed = policy(observation)
        observation, reward, terminated, truncated, _ = env.step(action)
        positions.append(env.position)
        velocities.append(env.velocity)
        actions.append(float(action[0]))
        rewards.append(reward)
        inference_microseconds.append(elapsed)
    result = EvaluationRun(
        name=name,
        target_degrees=target_degrees,
        initial_degrees=initial_degrees,
        times=np.arange(len(positions), dtype=np.float64) * env.policy_dt,
        positions=np.asarray(positions),
        velocities=np.asarray(velocities),
        actions=np.asarray(actions),
        rewards=np.asarray(rewards),
        inference_microseconds=np.asarray(inference_microseconds),
        policy_dt=env.policy_dt,
    )
    env.close()
    return result


def rms(values: NDArray[np.float64]) -> float:
    if values.size == 0:
        raise ValueError("cannot compute RMS of an empty vector")
    return float(np.sqrt(np.mean(values**2)))


def first_sustained_time(
    condition: NDArray[np.bool_],
    policy_dt: float,
    hold_seconds: float = 0.5,
) -> float | None:
    """Return the start of the first continuously true hold window."""

    if policy_dt <= 0 or hold_seconds <= 0:
        raise ValueError("time values must be positive")
    window = max(1, int(math.ceil(hold_seconds / policy_dt)))
    for start in range(0, len(condition) - window + 1):
        if bool(np.all(condition[start : start + window])):
            return start * policy_dt
    return None


def analyze_run(
    run: EvaluationRun,
    steady_window_seconds: float = 0.5,
    success_error_degrees: float = 1.0,
    velocity_threshold: float = 0.05,
) -> RunMetrics:
    errors = run.errors
    window = max(1, int(math.ceil(steady_window_seconds / run.policy_dt)))
    final_errors = errors[-window:]
    quiet = np.abs(run.velocities) < velocity_threshold
    accurate = np.abs(errors) < math.radians(success_error_degrees)
    return RunMetrics(
        whole_rms_degrees=math.degrees(rms(errors)),
        steady_window_rms_degrees=math.degrees(rms(final_errors)),
        final_error_degrees=run.final_error_degrees,
        settling_time=first_sustained_time(
            quiet & accurate,
            run.policy_dt,
            steady_window_seconds,
        ),
        steady_time=first_sustained_time(
            quiet,
            run.policy_dt,
            steady_window_seconds,
        ),
        mean_inference_microseconds=float(np.mean(run.inference_microseconds)),
    )


def inspect_checkpoint(path: Path) -> list[tuple[str, tuple[int, ...]]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    return [
        (name, tuple(tensor.shape))
        for name, tensor in checkpoint["model_state_dict"].items()
    ]


def benchmark_inference(
    model: PolicyNetwork,
    observation: Array,
    repetitions: int = 1000,
) -> float:
    if repetitions <= 0:
        raise ValueError("repetitions must be positive")
    model.eval()
    tensor = torch.from_numpy(observation).unsqueeze(0)
    with torch.inference_mode():
        for _ in range(20):
            model(tensor)
        start = time.perf_counter_ns()
        for _ in range(repetitions):
            model(tensor)
    return (time.perf_counter_ns() - start) / repetitions / 1_000.0


def plot_evaluations(
    scenario_runs: Sequence[tuple[EvaluationRun, EvaluationRun]],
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

    figure, axes = plt.subplots(1, len(scenario_runs), figsize=(18, 5.8))
    titles = (
        "Training target: 60 deg",
        "Interpolation target: 45 deg",
        "Out-of-distribution target: 150 deg",
    )
    for axis, (network_run, expert_run), title in zip(axes, scenario_runs, titles):
        for run, color in ((network_run, "tab:orange"), (expert_run, "tab:green")):
            metrics = analyze_run(run)
            axis.plot(
                run.times,
                np.degrees(run.positions),
                color=color,
                linewidth=2.3,
                label=f"{run.name}: final error={metrics.final_error_degrees:+.1f}°",
            )
        axis.axhline(
            network_run.target_degrees,
            color="black",
            linestyle="--",
            label="target",
        )
        axis.set_xlabel("time (s)")
        axis.set_ylabel("joint angle (deg)")
        axis.set_title(title)
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=8)

    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    if show:
        plt.show()
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("outputs/lesson_18_policy.pt"),
    )
    parser.add_argument(
        "--plot",
        type=Path,
        default=Path("outputs/lesson_19_inference_evaluation.png"),
    )
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.checkpoint.exists():
        raise FileNotFoundError(
            f"{args.checkpoint} does not exist; run lesson 18 first to train it"
        )
    model = load_checkpoint(args.checkpoint)
    neural = timed_neural_policy(model)
    expert = timed_function_policy(pd_expert_policy)

    print(f"checkpoint: {args.checkpoint} ({args.checkpoint.stat().st_size / 1024:.1f} KiB)")
    print("state_dict tensors:")
    for name, shape in inspect_checkpoint(args.checkpoint):
        print(f"  {name:28s} {shape}")

    scenarios = (
        (60.0, -10.0),
        (45.0, 0.0),
        (150.0, 0.0),
    )
    scenario_runs: list[tuple[EvaluationRun, EvaluationRun]] = []
    print("\nscenario       policy   whole RMS  last-0.5s RMS  final error  settle")
    for target, initial in scenarios:
        network_run = run_evaluation("network", neural, target, initial)
        expert_run = run_evaluation("expert", expert, target, initial)
        scenario_runs.append((network_run, expert_run))
        for run in (network_run, expert_run):
            metrics = analyze_run(run)
            settling = "not reached" if metrics.settling_time is None else f"{metrics.settling_time:.2f}s"
            print(
                f"target={target:5.0f}°  {run.name:7s} "
                f"{metrics.whole_rms_degrees:9.2f}° "
                f"{metrics.steady_window_rms_degrees:13.2f}° "
                f"{metrics.final_error_degrees:+10.2f}°  {settling}"
            )

    sample_observation = np.array(
        [0.0, 1.0, 0.0, math.sin(math.radians(60.0)), math.cos(math.radians(60.0))],
        dtype=np.float32,
    )
    sample_action, sample_time = neural(sample_observation)
    benchmark = benchmark_inference(model, sample_observation)
    print("\nOne inference:")
    print(f"  input shape: {sample_observation.shape}, values={sample_observation}")
    print(f"  output shape: {sample_action.shape}, action={sample_action[0]:.4f}")
    print(f"  torque: {8.0 * sample_action[0]:.4f} N m")
    print(f"  first measured call: {sample_time:.2f} us")
    print(f"  warmed average over 1000 calls: {benchmark:.2f} us")
    print("  command is held for 20 ms while physics advances ten 2-ms steps")

    plot_evaluations(scenario_runs, args.plot, show=args.show)
    print(f"\nplot: {args.plot}")


if __name__ == "__main__":
    main()
