"""Inspect Pendulum-v1 and train it with Stable-Baselines3 PPO."""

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
from numpy.typing import NDArray
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
import torch


@dataclass(frozen=True)
class EnvironmentDescription:
    observation_low: NDArray[np.float32]
    observation_high: NDArray[np.float32]
    action_low: NDArray[np.float32]
    action_high: NDArray[np.float32]
    maximum_episode_steps: int
    physics_dt: float


@dataclass(frozen=True)
class EpisodeTrace:
    seed: int
    observations: NDArray[np.float32]
    actions: NDArray[np.float64]
    rewards: NDArray[np.float64]
    terminated: bool
    truncated: bool

    @property
    def episode_return(self) -> float:
        return float(np.sum(self.rewards))

    @property
    def times(self) -> NDArray[np.float64]:
        return np.arange(len(self.observations), dtype=np.float64) * 0.05

    @property
    def angles(self) -> NDArray[np.float64]:
        return np.arctan2(self.observations[:, 1], self.observations[:, 0])


@dataclass(frozen=True)
class EvaluationSummary:
    returns: NDArray[np.float64]
    trace: EpisodeTrace

    @property
    def mean_return(self) -> float:
        return float(np.mean(self.returns))

    @property
    def std_return(self) -> float:
        return float(np.std(self.returns))


@dataclass(frozen=True)
class StandardPPOResult:
    model: PPO
    evaluation_timesteps: NDArray[np.int64]
    evaluation_means: NDArray[np.float64]
    evaluation_stds: NDArray[np.float64]
    before: EvaluationSummary
    after: EvaluationSummary
    training_seconds: float
    requested_timesteps: int
    actual_timesteps: int


def describe_environment() -> EnvironmentDescription:
    env = gym.make("Pendulum-v1")
    description = EnvironmentDescription(
        observation_low=np.asarray(env.observation_space.low, dtype=np.float32),
        observation_high=np.asarray(env.observation_space.high, dtype=np.float32),
        action_low=np.asarray(env.action_space.low, dtype=np.float32),
        action_high=np.asarray(env.action_space.high, dtype=np.float32),
        maximum_episode_steps=int(env.spec.max_episode_steps),
        physics_dt=float(env.unwrapped.dt),
    )
    env.close()
    return description


def decode_observation(observation: NDArray[np.floating]) -> tuple[float, float]:
    """Decode [cos(theta), sin(theta), theta_dot]."""

    observation_array = np.asarray(observation)
    if observation_array.shape != (3,):
        raise ValueError("Pendulum-v1 observation must have shape (3,)")
    angle = math.atan2(float(observation_array[1]), float(observation_array[0]))
    return angle, float(observation_array[2])


def manual_reward(observation: NDArray[np.floating], action: float) -> float:
    """Compute -(theta^2 + 0.1*theta_dot^2 + 0.001*torque^2)."""

    angle, angular_velocity = decode_observation(observation)
    clipped_torque = float(np.clip(action, -2.0, 2.0))
    cost = angle**2 + 0.1 * angular_velocity**2 + 0.001 * clipped_torque**2
    return -cost


def run_episode(model: PPO, seed: int) -> EpisodeTrace:
    env = gym.make("Pendulum-v1")
    observation, _ = env.reset(seed=seed)
    observations = [observation.copy()]
    actions: list[float] = []
    rewards: list[float] = []
    terminated = truncated = False
    while not (terminated or truncated):
        action, _ = model.predict(observation, deterministic=True)
        observation, reward, terminated, truncated, _ = env.step(action)
        observations.append(observation.copy())
        actions.append(float(action[0]))
        rewards.append(float(reward))
    env.close()
    return EpisodeTrace(
        seed=seed,
        observations=np.asarray(observations, dtype=np.float32),
        actions=np.asarray(actions),
        rewards=np.asarray(rewards),
        terminated=terminated,
        truncated=truncated,
    )


def evaluate_model(model: PPO, seeds: Sequence[int]) -> EvaluationSummary:
    if not seeds:
        raise ValueError("evaluation seeds must not be empty")
    episodes = [run_episode(model, int(seed)) for seed in seeds]
    return EvaluationSummary(
        returns=np.asarray([episode.episode_return for episode in episodes]),
        trace=episodes[0],
    )


class FixedSeedEvaluationCallback(BaseCallback):
    """Evaluate at the start of each rollout, after the previous PPO update."""

    def __init__(self, seeds: Sequence[int]) -> None:
        super().__init__(verbose=0)
        self.seeds = tuple(int(seed) for seed in seeds)
        self.timesteps: list[int] = []
        self.means: list[float] = []
        self.stds: list[float] = []

    def _on_step(self) -> bool:
        return True

    def _on_rollout_start(self) -> None:
        if self.timesteps and self.timesteps[-1] == self.num_timesteps:
            return
        summary = evaluate_model(self.model, self.seeds)
        self.timesteps.append(int(self.num_timesteps))
        self.means.append(summary.mean_return)
        self.stds.append(summary.std_return)


def build_model(
    training_env: gym.vector.VectorEnv,
    seed: int,
    n_steps: int = 1024,
    n_epochs: int = 10,
) -> PPO:
    """Use the official RL Zoo Pendulum settings, shortened only in duration."""

    return PPO(
        "MlpPolicy",
        training_env,
        seed=seed,
        n_steps=n_steps,
        batch_size=64,
        n_epochs=n_epochs,
        learning_rate=1e-3,
        gamma=0.9,
        gae_lambda=0.95,
        clip_range=0.2,
        use_sde=True,
        sde_sample_freq=4,
        device="cpu",
        verbose=0,
    )


def train_standard_ppo(
    total_timesteps: int = 40_960,
    number_of_envs: int = 4,
    seed: int = 25,
    n_steps: int = 1024,
    n_epochs: int = 10,
    evaluation_episode_count: int = 5,
) -> StandardPPOResult:
    if total_timesteps <= 0 or number_of_envs <= 0 or evaluation_episode_count <= 0:
        raise ValueError("timesteps, environments, and evaluations must be positive")
    torch.set_num_threads(1)
    training_env = make_vec_env("Pendulum-v1", n_envs=number_of_envs, seed=seed)
    model = build_model(training_env, seed, n_steps=n_steps, n_epochs=n_epochs)
    comparison_seeds = tuple(range(1_000, 1_010))
    curve_seeds = tuple(range(2_000, 2_000 + evaluation_episode_count))
    before = evaluate_model(model, comparison_seeds)
    callback = FixedSeedEvaluationCallback(curve_seeds)
    start = time.perf_counter()
    model.learn(total_timesteps=total_timesteps, callback=callback)
    training_seconds = time.perf_counter() - start
    after = evaluate_model(model, comparison_seeds)

    # _on_rollout_start sees the policy before each update. Add the final policy.
    final_curve_evaluation = evaluate_model(model, curve_seeds)
    if not callback.timesteps or callback.timesteps[-1] != model.num_timesteps:
        callback.timesteps.append(int(model.num_timesteps))
        callback.means.append(final_curve_evaluation.mean_return)
        callback.stds.append(final_curve_evaluation.std_return)
    training_env.close()
    return StandardPPOResult(
        model=model,
        evaluation_timesteps=np.asarray(callback.timesteps, dtype=np.int64),
        evaluation_means=np.asarray(callback.means),
        evaluation_stds=np.asarray(callback.stds),
        before=before,
        after=after,
        training_seconds=training_seconds,
        requested_timesteps=total_timesteps,
        actual_timesteps=int(model.num_timesteps),
    )


def policy_parameter_count(model: PPO) -> int:
    return sum(parameter.numel() for parameter in model.policy.parameters())


def plot_result(result: StandardPPOResult, path: Path, show: bool = False) -> None:
    matplotlib_config = Path("outputs/.matplotlib")
    matplotlib_config.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_config))
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(15, 10))
    learning_axis, upright_axis, action_axis, reward_axis = axes.flat
    learning_axis.plot(
        result.evaluation_timesteps,
        result.evaluation_means,
        marker="o",
        linewidth=2.3,
        label="fixed-seed deterministic evaluation",
    )
    learning_axis.fill_between(
        result.evaluation_timesteps,
        result.evaluation_means - result.evaluation_stds,
        result.evaluation_means + result.evaluation_stds,
        alpha=0.2,
        label="± one episode std",
    )
    learning_axis.axhline(0.0, color="black", linestyle="--", linewidth=1)
    learning_axis.set_title("Pendulum reward is a negative cost: closer to 0 is better")
    learning_axis.set_xlabel("environment transitions")
    learning_axis.set_ylabel("mean episode return")
    learning_axis.grid(True, alpha=0.3)
    learning_axis.legend(fontsize=8)

    for summary, color, label in (
        (result.before, "tab:gray", "before training"),
        (result.after, "tab:green", "after training"),
    ):
        trace = summary.trace
        upright_axis.plot(
            trace.times,
            trace.observations[:, 0],
            color=color,
            linewidth=2.2,
            label=f"{label}: return={trace.episode_return:.1f}",
        )
        action_axis.plot(
            trace.times[1:],
            trace.actions,
            color=color,
            linewidth=1.8,
            label=label,
        )
        reward_axis.plot(
            trace.times[1:],
            trace.rewards,
            color=color,
            linewidth=1.8,
            label=label,
        )
    upright_axis.axhline(1.0, color="black", linestyle="--", label="upright target")
    upright_axis.set_title("cos(theta)=1 means the rod is upright")
    upright_axis.set_xlabel("time (s)")
    upright_axis.set_ylabel("cos(theta)")
    upright_axis.grid(True, alpha=0.3)
    upright_axis.legend(fontsize=8)

    action_axis.axhline(2.0, color="black", linestyle="--", linewidth=1)
    action_axis.axhline(-2.0, color="black", linestyle="--", linewidth=1)
    action_axis.set_title("Action is physical torque, not a normalized command")
    action_axis.set_xlabel("time (s)")
    action_axis.set_ylabel("torque (N m)")
    action_axis.grid(True, alpha=0.3)
    action_axis.legend(fontsize=8)

    reward_axis.axhline(0.0, color="black", linestyle="--", linewidth=1)
    reward_axis.set_title("Each step penalizes angle, speed, and torque")
    reward_axis.set_xlabel("time (s)")
    reward_axis.set_ylabel("reward")
    reward_axis.grid(True, alpha=0.3)
    reward_axis.legend(fontsize=8)

    figure.suptitle(
        f"SB3 PPO on Gymnasium Pendulum-v1: {result.training_seconds:.1f} s on CPU",
        fontsize=14,
    )
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    if show:
        plt.show()
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=40_960)
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=25)
    parser.add_argument("--plot", type=Path, default=Path("outputs/lesson_25_standard_pendulum.png"))
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/lesson_25_sb3_ppo.zip"))
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    description = describe_environment()
    result = train_standard_ppo(args.timesteps, args.envs, args.seed)
    plot_result(result, args.plot, args.show)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    result.model.save(str(args.checkpoint))

    reset_env = gym.make("Pendulum-v1")
    reset_observation, _ = reset_env.reset(seed=args.seed)
    reset_env.close()
    angle, angular_velocity = decode_observation(reset_observation)
    first_action = float(result.after.trace.actions[0])
    first_manual_reward = manual_reward(result.after.trace.observations[0], first_action)
    print("Gymnasium Pendulum-v1 interface:")
    print(f"  observation space: {description.observation_low} .. {description.observation_high}")
    print(f"  action space: {description.action_low} .. {description.action_high} N m")
    print(
        f"  episode: {description.maximum_episode_steps} steps ×"
        f" {description.physics_dt:.2f} s ="
        f" {description.maximum_episode_steps * description.physics_dt:.1f} s"
    )
    print(
        f"  reset example: {reset_observation}, theta={math.degrees(angle):+.1f} deg,"
        f" theta_dot={angular_velocity:+.3f} rad/s"
    )
    print("  reward = -(theta^2 + 0.1*theta_dot^2 + 0.001*torque^2)")

    print("\nStable-Baselines3 PPO:")
    print(f"  parallel environments: {args.envs}")
    print(f"  rollout buffer: {args.envs} × 1024 = {args.envs * 1024} transitions")
    print("  PPO epochs per rollout buffer: 10")
    print(f"  policy parameters (Actor + Critic): {policy_parameter_count(result.model)}")
    print(f"  requested/actual timesteps: {result.requested_timesteps}/{result.actual_timesteps}")
    print(f"  CPU training time: {result.training_seconds:.2f} s")

    print("\nIndependent deterministic evaluation on the same 10 seeds:")
    print(
        f"  before: {result.before.mean_return:+.1f} ±"
        f" {result.before.std_return:.1f}"
    )
    print(
        f"  after:  {result.after.mean_return:+.1f} ±"
        f" {result.after.std_return:.1f}"
    )
    print(
        f"  first after-training step: action={first_action:+.3f} N m,"
        f" reward={result.after.trace.rewards[0]:+.5f},"
        f" manual={first_manual_reward:+.5f}"
    )
    print(
        f"  first episode ended: terminated={result.after.trace.terminated},"
        f" truncated={result.after.trace.truncated}"
    )
    print(f"  plot: {args.plot}")
    print(f"  checkpoint: {args.checkpoint}")


if __name__ == "__main__":
    main()
