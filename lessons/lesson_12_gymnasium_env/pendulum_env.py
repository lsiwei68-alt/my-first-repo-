"""A Gymnasium environment for torque control of a single rigid link."""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from lessons.lesson_11_gravity_compensation.gravity_compensation import (
    PendulumParameters,
    forward_dynamics,
)

Array = NDArray[np.float32]
Policy = Callable[[Array], Array]


def wrapped_angle_error(target: float, position: float) -> float:
    """Return target-position wrapped to [-pi, pi)."""

    return (target - position + math.pi) % (2.0 * math.pi) - math.pi


class TorquePendulumEnv(gym.Env[Array, Array]):
    """Move a rigid link to a target angle using normalized torque actions."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        target_position: float = math.radians(60.0),
        maximum_torque: float = 8.0,
        policy_dt: float = 0.02,
        physics_dt: float = 0.002,
        maximum_steps: int = 200,
        maximum_safe_velocity: float = 25.0,
    ) -> None:
        super().__init__()
        if maximum_torque <= 0:
            raise ValueError("maximum_torque must be positive")
        if policy_dt <= 0 or physics_dt <= 0:
            raise ValueError("time steps must be positive")
        ratio = policy_dt / physics_dt
        if not math.isclose(ratio, round(ratio), rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("policy_dt must be an integer multiple of physics_dt")
        if maximum_steps <= 0 or maximum_safe_velocity <= 0:
            raise ValueError("episode limits must be positive")

        self.parameters = PendulumParameters()
        self.target_position = float(target_position)
        self.maximum_torque = float(maximum_torque)
        self.policy_dt = float(policy_dt)
        self.physics_dt = float(physics_dt)
        self.decimation = int(round(ratio))
        self.maximum_steps = int(maximum_steps)
        self.maximum_safe_velocity = float(maximum_safe_velocity)

        # [sin(q), cos(q), qdot, sin(q_target), cos(q_target)]
        float_limit = np.finfo(np.float32).max
        self.observation_space = spaces.Box(
            low=np.array([-1.0, -1.0, -float_limit, -1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0, float_limit, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(1,),
            dtype=np.float32,
        )
        self.position = 0.0
        self.velocity = 0.0
        self.step_count = 0

    def _observation(self) -> Array:
        return np.array(
            [
                math.sin(self.position),
                math.cos(self.position),
                self.velocity,
                math.sin(self.target_position),
                math.cos(self.target_position),
            ],
            dtype=np.float32,
        )

    def _reward(self, normalized_action: float) -> tuple[float, dict[str, float]]:
        error = wrapped_angle_error(self.target_position, self.position)
        tracking = math.exp(-4.0 * error**2)
        velocity_penalty = 0.01 * self.velocity**2
        action_penalty = 0.001 * normalized_action**2
        reward = tracking - velocity_penalty - action_penalty
        return reward, {
            "tracking_reward": tracking,
            "velocity_penalty": velocity_penalty,
            "action_penalty": action_penalty,
            "angle_error": error,
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[Array, dict]:
        super().reset(seed=seed)
        options = options or {}
        if "initial_position" in options:
            self.position = float(options["initial_position"])
        else:
            self.position = float(
                self.np_random.uniform(math.radians(-15.0), math.radians(15.0))
            )
        if "initial_velocity" in options:
            self.velocity = float(options["initial_velocity"])
        else:
            self.velocity = float(self.np_random.uniform(-0.1, 0.1))
        self.step_count = 0
        return self._observation(), {
            "target_position": self.target_position,
            "step_count": self.step_count,
        }

    def step(self, action: Array) -> tuple[Array, float, bool, bool, dict]:
        action_array = np.asarray(action, dtype=np.float32)
        if action_array.shape != (1,):
            raise ValueError("action must have shape (1,)")
        normalized_action = float(np.clip(action_array[0], -1.0, 1.0))
        torque = normalized_action * self.maximum_torque

        # A policy action is held constant over several faster physics steps.
        for _ in range(self.decimation):
            acceleration = forward_dynamics(
                self.position,
                self.velocity,
                torque,
                self.parameters,
            )
            self.velocity += acceleration * self.physics_dt
            self.position += self.velocity * self.physics_dt

        self.step_count += 1
        reward, reward_terms = self._reward(normalized_action)
        finite_state = math.isfinite(self.position) and math.isfinite(self.velocity)
        unsafe_speed = abs(self.velocity) > self.maximum_safe_velocity
        terminated = (not finite_state) or unsafe_speed
        truncated = self.step_count >= self.maximum_steps
        info = {
            **reward_terms,
            "applied_torque": torque,
            "step_count": self.step_count,
            "terminated_reason": "unsafe_state" if terminated else None,
        }
        return self._observation(), float(reward), terminated, truncated, info


@dataclass(frozen=True)
class Rollout:
    name: str
    times: NDArray[np.float64]
    positions: NDArray[np.float64]
    velocities: NDArray[np.float64]
    actions: NDArray[np.float64]
    rewards: NDArray[np.float64]
    total_reward: float
    terminated: bool
    truncated: bool


def observation_position(observation: Array) -> float:
    """Recover q from [sin(q), cos(q), ...]."""

    return math.atan2(float(observation[0]), float(observation[1]))


def pd_expert_policy(
    observation: Array,
    maximum_torque: float = 8.0,
    kp: float = 8.0,
    kd: float = 1.8,
    gravity_coefficient: float = 4.905,
) -> Array:
    """A hand-written PD plus gravity-feedforward baseline policy."""

    position = observation_position(observation)
    velocity = float(observation[2])
    target = math.atan2(float(observation[3]), float(observation[4]))
    feedback = kp * wrapped_angle_error(target, position) - kd * velocity
    gravity_feedforward = gravity_coefficient * math.sin(position)
    torque = feedback + gravity_feedforward
    normalized = np.clip(torque / maximum_torque, -1.0, 1.0)
    return np.array([normalized], dtype=np.float32)


def rollout_policy(
    env: TorquePendulumEnv,
    name: str,
    policy: Policy,
    seed: int,
) -> Rollout:
    observation, _ = env.reset(seed=seed)
    positions = [env.position]
    velocities = [env.velocity]
    actions: list[float] = []
    rewards: list[float] = []
    terminated = False
    truncated = False

    while not (terminated or truncated):
        action = policy(observation)
        observation, reward, terminated, truncated, _ = env.step(action)
        positions.append(env.position)
        velocities.append(env.velocity)
        actions.append(float(np.clip(action[0], -1.0, 1.0)))
        rewards.append(reward)

    return Rollout(
        name=name,
        times=np.arange(len(positions), dtype=np.float64) * env.policy_dt,
        positions=np.asarray(positions),
        velocities=np.asarray(velocities),
        actions=np.asarray(actions),
        rewards=np.asarray(rewards),
        total_reward=float(np.sum(rewards)),
        terminated=terminated,
        truncated=truncated,
    )


def plot_rollouts(
    rollouts: list[Rollout],
    target_position: float,
    maximum_torque: float,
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
    position_axis, reward_axis, action_axis = axes

    for rollout in rollouts:
        position_axis.plot(
            rollout.times,
            np.degrees(rollout.positions),
            linewidth=2.2,
            label=rollout.name,
        )
        reward_axis.plot(
            rollout.times[1:],
            rollout.rewards,
            linewidth=2.0,
            label=f"{rollout.name}: return={rollout.total_reward:.1f}",
        )
        action_axis.plot(
            rollout.times[1:],
            rollout.actions * maximum_torque,
            linewidth=2.0,
            label=rollout.name,
        )

    position_axis.axhline(
        math.degrees(target_position),
        color="black",
        linestyle="--",
        label="target",
    )
    position_axis.set_xlabel("time (s)")
    position_axis.set_ylabel("joint angle (deg)")
    position_axis.set_title("Different policies, same environment")
    position_axis.grid(True, alpha=0.3)
    position_axis.legend(fontsize=8)

    reward_axis.set_xlabel("time (s)")
    reward_axis.set_ylabel("reward per policy step")
    reward_axis.set_title("Reward measures behavior, not control")
    reward_axis.grid(True, alpha=0.3)
    reward_axis.legend(fontsize=8)

    action_axis.axhline(maximum_torque, color="gray", linestyle="--", linewidth=0.8)
    action_axis.axhline(-maximum_torque, color="gray", linestyle="--", linewidth=0.8)
    action_axis.set_xlabel("time (s)")
    action_axis.set_ylabel("applied torque (N m)")
    action_axis.set_title("Normalized action scaled to physical torque")
    action_axis.grid(True, alpha=0.3)
    action_axis.legend(fontsize=8)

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
        default=Path("outputs/lesson_12_gymnasium_env.png"),
    )
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    env = TorquePendulumEnv()
    random_generator = np.random.default_rng(args.seed + 1)
    policies: list[tuple[str, Policy]] = [
        ("zero action", lambda observation: np.zeros(1, dtype=np.float32)),
        (
            "random action",
            lambda observation: random_generator.uniform(-1.0, 1.0, 1).astype(
                np.float32
            ),
        ),
        (
            "PD + gravity expert",
            lambda observation: pd_expert_policy(
                observation,
                maximum_torque=env.maximum_torque,
            ),
        ),
    ]
    rollouts = [
        rollout_policy(env, name, policy, seed=args.seed)
        for name, policy in policies
    ]

    initial_observation, initial_info = env.reset(seed=args.seed)
    print(f"observation_space = {env.observation_space}")
    print(f"action_space      = {env.action_space}")
    print(f"initial observation = {initial_observation}")
    print(f"reset info = {initial_info}")
    print(
        f"policy frequency = {1/env.policy_dt:.0f} Hz, "
        f"physics frequency = {1/env.physics_dt:.0f} Hz, "
        f"decimation = {env.decimation}"
    )
    print()
    print("policy          return   final angle   ended by")
    for rollout in rollouts:
        ending = "terminated" if rollout.terminated else "truncated"
        print(
            f"{rollout.name:13s} {rollout.total_reward:8.2f} "
            f"{math.degrees(rollout.positions[-1]):11.2f} deg   {ending}"
        )

    plot_rollouts(
        rollouts,
        env.target_position,
        env.maximum_torque,
        args.plot,
        show=args.show,
    )
    env.close()
    print(f"\nplot: {args.plot}")


if __name__ == "__main__":
    main()
