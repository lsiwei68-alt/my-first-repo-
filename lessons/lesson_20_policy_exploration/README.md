# 第20课：策略自己探索并保存Rollout

## 1. 这一课只回答一个问题

上一课中的网络已经从专家动作标签学过：

```text
observation → 网络 → 模仿专家的action
```

真正的强化学习没有“这个状态的正确action是0.73”这样的标签。它只能：

```text
观察状态 → 尝试动作 → 环境变化 → 得到reward
```

本课先完成“尝试和记录”。**网络参数还不会根据reward更新。** 下一课会直接使用本课保存的数据解释怎样评价一次尝试。

## 2. 先看一个具体状态

初始时：

- 杆的位置是0°；
- 速度是0；
- 目标是60°；
- observation是 `[0, 1, 0, 0.866, 0.5]`。

未训练网络输出：

```text
action mean = 0
```

这不是说动作一定为0。训练时在均值周围加入随机探索：

```text
raw action = mean + standard_deviation × random_noise
```

本课固定 `standard_deviation=0.35`。使用种子7，同一状态连续采样十次得到：

```text
-0.051  +0.275  +0.331  -0.390  +0.592
-0.313  -0.124  +0.431  +0.048  -0.589
```

输入状态完全相同，输出动作却不同。这不是网络不稳定，而是训练阶段主动探索。

## 3. mean、raw action和applied action

一次决策有三个容易混淆的值：

| 名称 | 本课含义 |
|---|---|
| `mean` | 网络认为通常应该采用的动作 |
| `raw action` | 在mean附近随机采样出来的动作 |
| `applied action` | 限制到 `[-1, 1]` 后真正交给环境的动作 |

例如：

```text
mean = 0.0
raw action = 1.18
applied action = 1.0
实际力矩 = 1.0 × 8 N·m
```

为什么还要保存raw action？因为它来自哪个概率分布，是以后计算“这个动作有多可能被当前策略选中”的依据。

本课为直观起见使用高斯采样后限幅。成熟连续动作算法也常使用带变换的分布，以便正确处理动作边界；现在不用展开。

## 4. 训练阶段与评估阶段不同

训练时：

```text
mean + 随机噪声 → 不断尝试不同动作
```

评估或部署时：

```text
直接使用mean → 同一状态得到可重复动作
```

随机探索的目的不是让机器人永远随机运动，而是收集“哪些尝试比较好”的证据。学好以后关闭探索，再测量真正的控制效果。

本次固定种子下，随机轨迹的return碰巧比全零均值动作高。这只是一条采样轨迹更幸运，不表示策略已经学会；判断策略进步需要经过参数更新，并对多个独立回合取平均。

## 5. Rollout是什么

一次rollout就是策略从环境reset开始，连续交互到本回合结束所保存的完整记录。

第 `t` 行记录：

```text
observation_t
action_mean_t
raw_action_t
applied_action_t
log_probability_t
reward_t
```

环境随后产生 `observation_(t+1)`。所以200步rollout中：

- 有200个动作和reward；
- 有201个observation，最后一个是最后动作执行后的状态。

这和真实机器人日志很相似：每20 ms保存一帧状态、指令和评分信息。

## 6. 一行数据怎样读

程序会打印前五行。例如第一行表示：

```text
step 0
q=0°，qdot=0
网络mean=0
采样raw action=-0.051
动作未越界，所以applied action=-0.051
环境执行20 ms后给出reward
```

注意，reward评价的是动作执行后的结果。它没有直接告诉网络“下一次应该输出多少”。

## 7. 为什么现在还没有训练

我们已经有：

```text
策略产生动作
环境产生reward
```

但仅看某一步reward还不能公平判断该动作。例如当前动作可能暂时扣分，却为一秒后到达目标创造了条件。

因此还缺一层：

```text
这一时刻之后实际获得了多少累计成绩？
```

下一课会直接打开本课CSV，从最后一行倒着计算每个时刻的后续Return，再解释Value和Advantage。等这些量变成具体数字以后，才更新Actor。

## 8. 运行

```bash
cd /home/yanjw/repo/my-first-repo
source .venv/bin/activate
python -m lessons.lesson_20_policy_exploration.policy_exploration
```

运行耗时只有数秒，产物为：

- `outputs/lesson_20_policy_exploration.png`：位置、动作、reward和同状态采样图；
- `outputs/lesson_20_rollout.csv`：完整训练rollout。

可以查看CSV前几行：

```bash
head outputs/lesson_20_rollout.csv
```

## 9. 本课只需要记住四句话

1. Actor网络输出的是连续动作分布的均值。
2. 训练时从分布采样，以便探索不同动作。
3. 环境只给执行结果的reward，不给正确动作标签。
4. Rollout保存实际发生的轨迹，下一步训练必须以这些数据为依据。

## 10. 下一课

下一课不会再凭空引入变量。我们会选CSV中的一个具体时刻，从最后一步向前相加，得到它的Return；然后用几行具体数据说明Value为什么是一种预测，以及Advantage为什么是“实际成绩减去预计成绩”。
