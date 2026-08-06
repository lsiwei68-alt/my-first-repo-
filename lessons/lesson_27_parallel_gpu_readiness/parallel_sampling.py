"""Benchmark batched Pendulum sampling before moving to GPU simulation."""

from __future__ import annotations

import argparse
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import gymnasium as gym
import numpy as np


@dataclass(frozen=True)
class SamplingBenchmark:
    environment_count: int
    vector_steps: int
    transition_count: int
    completed_episode_count: int
    elapsed_seconds: float
    observation_shape: tuple[int, ...]
    action_shape: tuple[int, ...]

    @property
    def transitions_per_second(self) -> float:
        return self.transition_count / self.elapsed_seconds


def make_pendulum_vector_env(environment_count: int) -> gym.vector.VectorEnv:
    if environment_count <= 0:
        raise ValueError("environment count must be positive")
    factories = [lambda: gym.make("Pendulum-v1") for _ in range(environment_count)]
    return gym.vector.SyncVectorEnv(
        factories,
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )


def benchmark_sampling(
    environment_count: int,
    target_transitions: int = 65_536,
    seed: int = 27,
) -> SamplingBenchmark:
    if target_transitions <= 0:
        raise ValueError("target transitions must be positive")
    env = make_pendulum_vector_env(environment_count)
    observations, _ = env.reset(seed=seed)
    actions = np.zeros((environment_count, 1), dtype=np.float32)
    vector_steps = math.ceil(target_transitions / environment_count)
    completed_episodes = 0

    start = time.perf_counter()
    for _ in range(vector_steps):
        observations, _, terminated, truncated, _ = env.step(actions)
        completed_episodes += int(np.count_nonzero(terminated | truncated))
    elapsed = time.perf_counter() - start
    env.close()
    return SamplingBenchmark(
        environment_count=environment_count,
        vector_steps=vector_steps,
        transition_count=vector_steps * environment_count,
        completed_episode_count=completed_episodes,
        elapsed_seconds=elapsed,
        observation_shape=tuple(observations.shape),
        action_shape=tuple(actions.shape),
    )


def run_benchmarks(
    environment_counts: Sequence[int] = (1, 4, 16, 64),
    target_transitions: int = 65_536,
) -> tuple[SamplingBenchmark, ...]:
    counts = tuple(int(count) for count in environment_counts)
    if not counts or len(set(counts)) != len(counts):
        raise ValueError("environment counts must be non-empty and unique")
    return tuple(
        benchmark_sampling(count, target_transitions, seed=27 + index)
        for index, count in enumerate(counts)
    )


def plot_benchmarks(
    benchmarks: Sequence[SamplingBenchmark],
    path: Path,
    show: bool = False,
) -> None:
    if not benchmarks:
        raise ValueError("benchmarks must not be empty")
    matplotlib_config = Path("outputs/.matplotlib")
    matplotlib_config.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_config))
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    counts = [item.environment_count for item in benchmarks]
    throughputs = [item.transitions_per_second for item in benchmarks]
    elapsed = [item.elapsed_seconds for item in benchmarks]
    figure, (throughput_axis, time_axis) = plt.subplots(1, 2, figsize=(12, 5))
    throughput_axis.plot(counts, throughputs, marker="o", linewidth=2)
    throughput_axis.set_xscale("log", base=2)
    throughput_axis.set_xticks(counts, counts)
    throughput_axis.set_xlabel("CPU vector environment count")
    throughput_axis.set_ylabel("aggregate transitions / second")
    throughput_axis.set_title("SyncVectorEnv batches data but steps physics on CPU")
    throughput_axis.grid(True, alpha=0.3)

    time_axis.bar([str(count) for count in counts], elapsed, color="tab:orange")
    time_axis.set_xlabel("CPU vector environment count")
    time_axis.set_ylabel("seconds for the same transition target")
    time_axis.set_title("More environments do not guarantee linear CPU speedup")
    time_axis.grid(True, axis="y", alpha=0.3)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    if show:
        plt.show()
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--envs", type=int, nargs="+", default=[1, 4, 16, 64])
    parser.add_argument("--transitions", type=int, default=65_536)
    parser.add_argument(
        "--plot",
        type=Path,
        default=Path("outputs/lesson_27_parallel_sampling.png"),
    )
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    benchmarks = run_benchmarks(args.envs, args.transitions)
    plot_benchmarks(benchmarks, args.plot, args.show)
    print("CPU SyncVectorEnv sampling benchmark:")
    for item in benchmarks:
        print(
            f"  envs={item.environment_count:>2}: obs={item.observation_shape},"
            f" action={item.action_shape}, vector_steps={item.vector_steps},"
            f" transitions={item.transition_count}, episodes={item.completed_episode_count},"
            f" {item.transitions_per_second:,.0f} transitions/s"
        )
    print("\nOne vector step always produces environment_count transitions:")
    print("  observation batch: (num_envs, 3)")
    print("  action batch:      (num_envs, 1)")
    print("  rollout size:      num_envs × n_steps")
    print(f"  plot: {args.plot}")


if __name__ == "__main__":
    main()
