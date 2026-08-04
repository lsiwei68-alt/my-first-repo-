# 第 12 课：第一个Gymnasium机器人环境

## 1. 环境不是策略

强化学习系统中需要先区分两部分：

```text
环境 Environment                 策略 Policy

保存物理状态                     读取observation
接收action                       输出action
推进动力学                       不直接修改物理状态
计算reward
判断episode是否结束
```

环境相当于出题、执行动作并评分；策略负责根据当前信息答题。

本课不会训练神经网络，而是让零动作、随机动作和手写“PD＋重力前馈”策略在同一个环境里运行。下一步才会让学习算法取代手写策略。

## 2. 本课任务

单关节杆初始位置在0°附近，目标是保持在60°。

每个策略周期执行：

```text
observation
    ↓
policy(observation)
    ↓
normalized action
    ↓
真实关节力矩
    ↓
动力学推进
    ↓
新 observation + reward + 结束信号
```

## 3. reset接口

官方Gymnasium接口：

```python
observation, info = env.reset(seed=7)
```

`reset()`负责：

- 开始一个新episode。
- 随机化初始角度和速度。
- 清零步数计数器。
- 返回第一帧observation。

相同seed应该产生相同的初始状态，这对实验复现非常重要。

## 4. Observation

本课observation为：

\[
o=[\sin q,\cos q,\dot q,\sin q_d,\cos q_d]
\]

shape为：

```text
(5,)
```

为什么不用简单的 \([q,\dot q,q_d]\)？

角度具有周期性：

```text
179° 和 -179° 在数值上相差358°
但实际方向只相差2°
```

使用 \(\sin q,\cos q\) 后：

- 不会在 \(-\pi\) 与 \(\pi\) 处突然跳变。
- 同一物理方向具有相同表示。
- 神经网络更容易学习角度的周期关系。

观测不一定等于仿真器内部完整状态。环境知道质量、惯量和真实角度，但策略只获得人为规定的observation。

## 5. Action与action scale

策略输出：

\[
a\in[-1,1]
\]

环境把它转换为真实力矩：

\[
\tau=8a\text{ N·m}
\]

例如：

```text
action = -1.0  → torque = -8 N·m
action =  0.0  → torque =  0 N·m
action =  0.5  → torque =  4 N·m
action =  1.0  → torque =  8 N·m
```

神经网络常输出归一化动作，再由部署代码恢复物理单位。这正是分析ONNX模型时必须确认的action scale。

本课直接输出力矩。人形运动策略更常输出关节目标增量，之后还要经过PD控制器；两者只是action定义不同，环境接口相同。

## 6. step接口

```python
observation, reward, terminated, truncated, info = env.step(action)
```

每个返回值的意义：

- `observation`：动作执行后的新观测。
- `reward`：本步表现分数。
- `terminated`：任务自身进入终止状态，例如摔倒或危险超速。
- `truncated`：因为外部限制结束，例如达到最大时长。
- `info`：训练不一定使用、但方便调试的详细指标。

不能把 `terminated` 与 `truncated` 当成完全相同的概念，后续计算价值目标时会用到这个区别。

## 7. Reward不是控制指令

本课reward为：

\[
r=
\underbrace{e^{-4e_q^2}}_{角度跟踪奖励}
-\underbrace{0.01\dot q^2}_{速度惩罚}
-\underbrace{0.001a^2}_{动作惩罚}
\]

其中：

\[
e_q=wrap(q_d-q)
\]

reward只评价结果，不告诉策略应该输出多少力矩。

例如“角度误差小就得高分”，并没有直接告诉策略要使用PD公式。强化学习算法需要通过大量尝试，发现哪些动作长期能够获得更高回报。

## 8. Reward、Return与Objective

`reward`是单个时刻的分数：

\[
r_t
\]

一次episode累计的分数称为return：

\[
R=\sum_t r_t
\]

学习算法的目标不是只让某一步reward最大，而是提高未来累计回报。

这意味着策略可能需要暂时付出动作代价，把杆抬到目标位置，从而在后续许多步获得更高跟踪奖励。

## 9. 策略频率与物理频率

本课设置：

```text
policy_dt  = 0.02 s   → 50 Hz
physics_dt = 0.002 s  → 500 Hz
decimation = 10
```

策略每20 ms输出一次动作，但仿真器每2 ms推进一次。

一次 `env.step(action)` 内部会：

```text
保持同一个action
    ↓
连续执行10次physics step
    ↓
返回下一帧observation
```

所以：

\[
policy\_dt=decimation\times physics\_dt
\]

Isaac Lab中的策略频率和仿真频率也通常通过这种方式连接。

## 10. 为什么先写手工策略

本课比较三个策略：

- 零动作：验证无控制时的自然行为。
- 随机动作：验证action确实能够影响环境，检查范围和数值稳定性。
- PD＋重力前馈expert：验证任务原则上可解，并为后续RL提供基线。上一课已经证明纯PD会有重力稳态误差，因此合格基线也必须处理重力。

如果手写策略都无法工作，通常应先检查动力学、单位、动作映射和reward，而不是立即开始训练。

## 11. 运行

```bash
cd /home/yanjw/repo/my-first-repo
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m lessons.lesson_12_gymnasium_env.pendulum_env
```

输出：

```text
outputs/lesson_12_gymnasium_env.png
```

## 12. 本课需要掌握

1. 环境和策略的职责不同。
2. observation是策略实际能看到的信息，不等于完整物理状态。
3. action的shape、范围和物理含义必须明确。
4. reward评价行为，但不是控制命令。
5. terminated表示任务终止，truncated表示时间等外部限制。
6. 一次policy step可以包含多次physics step。

下一课将正式介绍MDP、策略、轨迹、折扣回报，并用数据解释一个动作为什么不能只看当前reward。
