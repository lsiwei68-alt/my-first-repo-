# 第21课：用真实Rollout理解Return、Value和Advantage

## 1. 先把三个成绩放在同一行

这一课读取第二十课保存的 `outputs/lesson_20_rollout.csv`。对其中某个时刻，我们最终会看到：

```text
当步reward     这一小步做完后环境给的分
实际Return     从这一刻到回合结束实际积累的折扣成绩
预测Value      在未来尚未发生时，根据当前状态预测的通常成绩
Advantage      实际Return - 预测Value
```

先不要记字母。可以把它们理解为：

```text
本次小测得分 / 后续总成绩 / 考前预计总成绩 / 超出预期多少
```

## 2. Return为什么能够包含尚未发生的未来

机器人运行到 `t=1.0s` 时，未来当然还没有发生，因此当时不知道真实Return。

训练通常分成两段：

```text
第一段：先运行完整rollout，把200个reward全部保存下来
第二段：回合结束后，从最后一行向前计算Return
```

最后三步假设为：

```text
r197 = 0.10
r198 = 0.20
r199 = 0.30
gamma = 0.99
```

从最后向前算：

```text
G199 = 0.30
G198 = 0.20 + 0.99 × 0.30 = 0.497
G197 = 0.10 + 0.99 × 0.497 = 0.592
```

所以算法没有预知未来。它是**先经历未来，再回头给过去的动作计算成绩**。

## 3. 折扣在这里具体有多大

本课控制周期是20 ms，`gamma=0.99`：

```text
下一帧reward权重：0.99
50帧后，也就是1秒后：0.99^50 ≈ 0.605
200帧后，也就是4秒后：0.99^200 ≈ 0.134
```

折扣不是说未来不重要，而是越远的结果对当前动作归因越弱。

本课在固定4秒处结束任务，并把终点后的成绩按0处理。这是一个明确的有限时长任务假设。

## 4. Value从哪里来

真实Return只有回合结束后才能得到。如果机器人刚看到一个状态，我们仍希望提前估计：

```text
从这个状态继续按当前策略行动，通常还能得到多少成绩？
```

这就是Value。

本课另外运行64条随机探索rollout，每条都有200行，共12800个训练样本：

```text
输入：当时的5维observation
标签：那条rollout结束后算出的实际Return
```

因为本课任务固定在4秒结束，同一姿态出现在第0秒和第3.9秒时，剩余成绩的含义不同。因此Critic还会看到一个“回合剩余比例”；这不是额外的机器人传感器，而是任务计时信息。

Value网络结构：

```text
5维observation + 1维剩余比例 → 32 → 32 → 1个预计成绩
```

这看起来像监督学习，但标签不是专家给出的正确action，而是策略与环境交互后自己得到的Return。

## 5. 为什么相似状态的Return也不完全相同

训练策略仍在随机探索。即使两个时刻的状态很相似，后面采样的动作也可能不同，因此最终Return不同。

Value网络不应该背下某一条幸运轨迹，而是学习当前策略在类似状态下的**平均预期成绩**。

这就是为什么不能用一条随机轨迹的高分宣布训练成功，也解释了Value为什么是一种预测而不是精确答案。

## 6. Advantage是“比预期好多少”

回合完成以后，同时有：

```text
实际Return G
预测Value V
```

相减：

```text
Advantage = G - V
```

- `Advantage > 0`：这次后续结果比该状态下通常预期更好；
- `Advantage < 0`：这次后续结果比通常预期更差；
- 接近0：基本符合预期。

下一课Actor会使用这个信号：提高正Advantage动作的概率，降低负Advantage动作的概率。

## 7. Value不是控制器

两个网络职责不同：

```text
Actor(observation) → action分布
Value(observation) → 一个预计未来成绩
```

Value输出不是角度、速度或力矩，不能直接发给机器人。它只在训练时帮助评价Actor曾经采样的动作。

部署时通常只需要Actor；Critic/Value网络可以不进入实时控制链路。

## 8. 为什么本课仍然没有更新Actor

本课做了两件事：

1. 根据完整rollout计算Return；
2. 让Value网络学习预测Return。

动作策略仍然是上一课的零均值随机策略。这样可以单独看清评分过程，避免Actor和Value同时变化造成混乱。

下一课才形成第一次完整Actor-Critic更新：

```text
Actor采样 → 环境rollout → Return → Value → Advantage → 更新Actor
```

## 9. 运行

```bash
cd /home/yanjw/repo/my-first-repo
source .venv/bin/activate
python -m lessons.lesson_21_rollout_value_advantage.rollout_value_advantage
```

默认只需要几秒。程序会：

- 读取第二十课的CSV；
- 打印最后三步的倒推过程；
- 打印0、1、2、3秒四个真实时刻；
- 生成 `outputs/lesson_21_rollout_value_advantage.png`。

## 10. 看输出时只回答三个问题

1. `reward`和`Return`为什么大小不同？
2. `Value`是事前预测还是事后真实成绩？
3. Advantage为正表示实际表现比预计更好还是更差？

能够用输出中的具体数字回答，就已经掌握了本课。
