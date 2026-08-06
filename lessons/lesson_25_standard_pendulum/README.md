# 第25课：标准Pendulum-v1与Stable-Baselines3

## 1. 为什么换环境

前面的环境是我们自己实现的，适合逐行理解算法。但公开项目通常使用统一接口：

```text
Gymnasium：规定环境怎样reset和step
Stable-Baselines3：提供经过测试的PPO实现
```

标准接口让同一个PPO算法可以替换不同环境，也让其他人更容易复现实验。

本课使用官方文档：

- [Gymnasium Pendulum-v1](https://gymnasium.farama.org/main/environments/classic_control/pendulum/)
- [Stable-Baselines3 PPO](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html)
- [RL Zoo PPO超参数](https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/hyperparams/ppo.yml)

## 2. 这是怎样的摆

`Pendulum-v1`是一根固定转轴、受重力作用、可以施加关节力矩的单杆。任务不是跟踪60°，而是从随机初始角度摆到竖直向上：

```text
theta = 0
cos(theta) = 1
```

初始角度随机分布在 `[-π,π]`，初始角速度在 `[-1,1] rad/s`。

## 3. Observation只有三个数

```text
[cos(theta), sin(theta), theta_dot]
```

空间：

```text
low  = [-1, -1, -8]
high = [+1, +1, +8]
shape = (3,)
```

角度恢复：

```text
theta = atan2(sin(theta), cos(theta))
```

与自定义环境相比，这里没有目标输入，因为目标永远固定为竖直向上。如果要支持不同目标角度，就必须把目标加入Observation或改成误差形式。

## 4. Action直接是物理力矩

```text
action shape = (1,)
action range = [-2, 2]
单位 = N·m
```

前面自定义环境使用归一化action：

```text
[-1,1] × 8 N·m
```

`Pendulum-v1`则直接把Actor动作解释成力矩。读取环境时不能只看shape，还必须确认数值范围和物理含义。

## 5. Reward越接近0越好

```text
reward = -(
    theta²
    + 0.1 × theta_dot²
    + 0.001 × torque²
)
```

三个惩罚项：

```text
theta²：        偏离竖直目标
0.1*theta_dot²：转动太快
0.001*torque²：使用过大力矩
```

每项都非负，前面有负号，因此单步reward最大为0：

```text
theta=0、theta_dot=0、torque=0
→ reward=0
```

所以训练曲线从 `-1200` 提升到 `-150` 是明显改善；不能沿用“正数越大越好”的直觉要求它超过0。

## 6. Terminated与Truncated

环境本身不会因为摆倒下而终止：摆可以连续旋转。

```text
terminated = False
```

外层`TimeLimit`在200步结束回合：

```text
truncated = True
```

物理步长是0.05秒，所以一回合模拟：

```text
200 × 0.05 = 10秒
```

`terminated`表示任务或物理终止，`truncated`表示外部时间/数据限制。计算bootstrap时二者不能随意混为一谈。

## 7. Gymnasium接口

```python
env = gym.make("Pendulum-v1")
observation, info = env.reset(seed=25)

next_observation, reward, terminated, truncated, info = env.step(action)
```

这与第12课自己写的接口完全一致，说明自定义环境是在实现通用协议，而不是创造一套私有用法。

## 8. SB3的一行训练背后仍是同一套PPO

```python
model = PPO("MlpPolicy", vector_env, ...)
model.learn(total_timesteps=40_960)
```

`learn`内部仍然执行：

```text
并行环境采集Rollout Buffer
→ 保存obs、action、reward、old log probability、value
→ 计算GAE Advantage和Return
→ 多个epoch、多个mini-batch
→ PPO clipped Actor loss
→ Value loss、entropy、梯度裁剪
```

库隐藏的是重复工程代码，不是改变算法原理。

## 9. 本课的并行shape

使用4个环境，每个环境采集1024步：

```text
每个时刻Observation：(4, 3)
每个时刻Action：      (4, 1)

Rollout Buffer：
4 × 1024 = 4096条transition
```

四个环境各自保持时间顺序，但同一时间步可以批量送入Actor。

训练总计40,960条transition：

```text
40,960 ÷ 4,096 = 10次PPO update
```

每批训练10个epoch、mini-batch size为64。

## 10. 使用的超参数从哪里来

核心配置来自SB3官方配套RL Zoo的Pendulum配置：

```text
n_envs = 4
n_steps = 1024
gamma = 0.9
gae_lambda = 0.95
n_epochs = 10
learning_rate = 1e-3
clip_range = 0.2
use_sde = True
```

RL Zoo完整配置建议100,000 timesteps。本课只运行40,960步，用于学习接口和观察明显改善，不作为正式性能基准。

`use_sde`是状态相关探索噪声，属于成熟实现增加的连续控制能力；本课先把它当作“比固定std更完整的探索模块”，暂不推导。

## 11. 训练与评估必须分开

训练使用探索动作。评估使用：

```python
action, _ = model.predict(observation, deterministic=True)
```

程序在训练前后使用相同的10个reset seed，各运行完整200步，并报告：

```text
mean episode return ± episode standard deviation
```

这一课仍只有一个训练seed；下一课会运行至少3个训练seed，避免仅凭一次幸运训练下结论。

## 12. 模型输入输出

SB3默认`MlpPolicy`内部有Actor与Critic：

```text
Actor：3 → 64 → 64 → 1维动作分布
Critic：3 → 64 → 64 → 1维Value
```

训练结束保存zip checkpoint。部署或评估时：

```text
Observation shape (3,)
→ model.predict(..., deterministic=True)
→ Action shape (1,)，范围[-2,2] N·m
```

PPO、Rollout Buffer和Critic仍然只属于训练链路。

## 13. 与我们环境不能直接比Return

| 项目 | 自定义TorquePendulumEnv | Gymnasium Pendulum-v1 |
|---|---|---|
| 目标 | 输入指定，课程中60° | 固定竖直0° |
| Observation | 5维，包含目标 | 3维，不含目标 |
| Action | 归一化 `[-1,1]` | 力矩 `[-2,2] N·m` |
| Reward | 正跟踪奖励减惩罚 | 三项cost整体取负 |
| 初始状态 | 课程中固定0°评估 | 随机角度与速度 |
| 一回合 | 4秒 | 10秒 |

由于任务与Reward尺度不同，`175`和`-150`不能横向比较谁更强。只能比较各自在相同环境、相同评估协议下训练前后的变化。

## 14. 运行

```bash
cd /home/yanjw/repo/my-first-repo
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m lessons.lesson_25_standard_pendulum.standard_pendulum
```

CPU预计二三十秒，生成：

```text
outputs/lesson_25_standard_pendulum.png
outputs/lesson_25_sb3_ppo.zip
```

## 15. 本课验收

1. 为什么Observation使用cos和sin而不是直接theta？
2. 为什么episode return为 `-150` 比 `-1200`好？
3. 200步结束时为什么是truncated而不是terminated？
4. `model.learn`隐藏了哪些我们已经亲手实现的步骤？
5. 部署时是否还需要Stable-Baselines3的训练循环？

下一课会固定配置运行多个训练seed，报告均值、标准差和失败案例，并保存最佳checkpoint。
