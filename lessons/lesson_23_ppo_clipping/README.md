# 第23课：PPO到底在重复使用什么

## 1. 先给出答案

同一批Rollout被重复训练时，下面的数据确实已经确定，不会改变：

```text
observation
当时采样的action
reward和Return
Advantage
old policy当时选择该action的概率
```

但是Actor更新一次以后，网络参数改变了。因此下面这些量每次都要重新计算：

```text
当前Actor在该observation下输出的new mean
当前Actor选择旧action的new probability
new probability / old probability
本次loss
本次梯度
```

PPO重复使用的是同一批“经历和评分”，不是重复得到完全相同的训练结果。

## 2. 先看第22课的一条真实数据

这条数据在Rollout完成后已经固定：

```text
observation：杆在0°、速度0、目标60°
old Actor mean：0.000
实际采样action：+0.539
Advantage：+0.358
old probability：由mean=0、std=0.35的分布计算
```

`Advantage=+0.358`的含义是：

> 这次采样动作 `+0.539` 后的实际结果，比该状态下通常预计的结果好。

所以训练方向是：

```text
提高在这个observation下再次采到action=+0.539附近的概率
```

注意，这句话说的是“提高这个已采样动作的概率”，暂时没有直接说mean一定增大。

## 3. Advantage确定，为什么每次训练结果还会变化

第一次使用这条数据时：

```text
new Actor还等于old Actor
new mean = 0.000
ratio = new probability / old probability = 1.000
```

优化器根据正Advantage更新Actor，使mean朝 `+0.539`靠近。假设一次小更新后：

```text
new mean = 0.030
```

虽然Rollout中的action和Advantage都没有改变，但新Actor已经改变。重新计算得到：

```text
action仍然是+0.539
Advantage仍然是+0.358
old probability仍然不变
new probability变大
ratio约为1.137
```

第二次使用同一条数据，再做一个小更新后，假设：

```text
new mean = 0.050
ratio约为1.234
```

因此三次计算并不相同：

| 时刻 | 固定action | 固定Advantage | 当前new mean | 重新计算的ratio |
|---|---:|---:|---:|---:|
| 采集完成 | +0.539 | +0.358 | 0.000 | 1.000 |
| 更新一次后 | +0.539 | +0.358 | 0.030 | 约1.137 |
| 再更新后 | +0.539 | +0.358 | 0.050 | 约1.234 |

固定的是训练样本，变化的是正在被训练的Actor。

这和普通监督学习相似：

```text
同一张图片和同一个标签不变
但网络每训练一个epoch，预测、loss和梯度都会改变
```

## 4. Advantage正负不直接等于mean增减

Advantage决定的是：提高还是降低“已采样action”的概率。

mean怎样移动，还要看action在当前mean的哪一侧。

假设当前mean为0：

| 采样action | Advantage | 希望怎样改变该action概率 | mean倾向 |
|---:|---:|---|---|
| +0.5 | 正 | 提高 `+0.5` 概率 | mean向右增大 |
| -0.5 | 正 | 提高 `-0.5` 概率 | mean向左减小 |
| +0.5 | 负 | 降低 `+0.5` 概率 | mean远离它，向左减小 |
| -0.5 | 负 | 降低 `-0.5` 概率 | mean远离它，向右增大 |

所以不能只根据：

```text
Advantage > 0
```

就断言mean一定增大。准确说法是：

```text
Advantage > 0 → mean倾向于靠近已采样action
Advantage < 0 → mean倾向于远离已采样action
```

如果网络还会学习标准差，策略也可能通过改变分布宽度来改变动作概率。本课程暂时固定 `std=0.35`，因此主要观察mean变化。

## 5. 为什么一次更新不能把方向走完

一批数据不是只有一条，而是例如3200条：

```text
样本1：obs_A下，希望提高action=+0.5的概率
样本2：obs_B下，希望提高action=-0.3的概率
样本3：obs_C下，希望降低action=+0.8的概率
...
```

Actor使用同一组神经网络参数处理所有observation。一次 `optimizer.step()` 只是综合3200条梯度后移动一小步：

```text
3200条样本提出不同要求
        ↓
梯度取平均
        ↓
网络参数移动一小步
```

一次更新通常不能同时充分满足所有样本。因此可以把同一批数据打乱、分成mini-batch，再训练多个epoch。

例如：

```text
3200条transition
mini-batch size = 400
每个epoch有8个mini-batch更新
训练4个epoch共32次optimizer.step()
```

每次都使用相同的固定样本字段，但用最新Actor重新计算new mean、new probability、ratio和loss。

## 6. 为什么又不能无限重复使用

这些action是old Actor采样出来的。如果Actor已经变化很大：

```text
旧数据描述的是old Actor会做什么
当前训练的是已经明显不同的new Actor
```

旧Rollout就越来越不能代表new Actor现在会遇到的状态和动作分布。

如果仍然对同一批数据训练很多次，可能出现：

```text
某些正Advantage动作的概率被推得极高
某些负Advantage动作的概率被压得极低
Actor离产生数据时的策略越来越远
下一次真实Rollout表现突然下降
```

所以问题不是Advantage不确定，而是：

> 这份确定的Advantage是针对old Actor采集到的经历计算的，不能无限指导一个已经改变很多的Actor。

## 7. PPO是什么

PPO全称：

```text
Proximal Policy Optimization
近端策略优化
```

三个词分别表示：

```text
Policy：Actor表示的动作策略
Optimization：利用Rollout更新网络参数
Proximal：更新后的策略保持在old policy附近
```

PPO不是一个新的控制器，也不是新的网络结构。它是训练Actor和Critic的方法。

它主要解决：

```text
怎样让同一批Rollout训练多个epoch
同时降低Actor一次变化过大的风险
```

## 8. Old probability和New probability

收集Rollout时保存：

```text
observation_t
action_t
old_log_probability_t
reward_t
value_t
```

其中 `old_log_probability` 在整个PPO训练阶段固定。

每次mini-batch更新时：

```text
同一个observation_t输入当前Actor
        ↓
得到当前new mean
        ↓
计算旧action_t在当前分布下的new_log_probability
        ↓
ratio = exp(new_log_probability - old_log_probability)
```

ratio含义：

| ratio | 含义 |
|---:|---|
| 1.0 | 当前Actor和old Actor同样容易选择这个动作 |
| 1.2 | 当前Actor选择这个动作的概率密度是原来的1.2倍 |
| 0.8 | 当前Actor选择这个动作的概率密度只剩原来的0.8倍 |

连续动作严格比较的是概率密度，但通常简称动作概率。

## 9. Clipping如何限制重复利用

本课设置：

```text
epsilon = 0.2
参考范围 = [0.8, 1.2]
```

对于正Advantage样本 `action=+0.539`：

```text
ratio=1.000 → 可以继续提高它的概率
ratio=1.137 → 仍然可以继续
ratio=1.234 → 已超过1.2，不再因为这条样本获得额外收益
ratio=2.595 → 普通目标继续变好，但PPO目标仍停在1.2对应的收益
```

程序实际输出：

| new mean | ratio | 普通目标 `ratio×A` | PPO clipped目标 |
|---:|---:|---:|---:|
| 0.00 | 1.000 | 0.358 | 0.358 |
| 0.05 | 1.234 | 0.441 | 0.429 |
| 0.30 | 2.595 | 0.929 | 0.429 |

当ratio从1.234继续升到2.595时，这条旧样本不再给Actor额外奖励。

注意：clipping不是强制把实际ratio改成1.2。它只是让越过边界的有利变化不再改善目标。其他样本共享网络参数，仍可能让该ratio继续变化。

## 10. 负Advantage对应另一侧

另一条真实数据：

```text
old mean = 0
action = -0.443
Advantage = -0.849
```

因为Advantage为负，应该降低该动作概率。当前mean向正方向移动，会远离 `-0.443`：

| new mean | ratio | 普通目标 | PPO clipped目标 |
|---:|---:|---:|---:|
| 0.00 | 1.000 | -0.849 | -0.849 |
| 0.05 | 0.826 | -0.702 | -0.702 |
| 0.30 | 0.234 | -0.199 | -0.679 |

PPO最大化目标。普通目标从 `-0.849` 提升到 `-0.199`，会继续奖励把这个动作概率压得更低；PPO在ratio低于0.8后，不再提供额外收益。

快速记忆：

```text
正Advantage：防止为了收益把ratio推得过高
负Advantage：防止为了收益把ratio压得过低
```

## 11. 完整PPO的一批数据怎样使用

```text
步骤1：冻结当前Actor为old policy

步骤2：用old policy收集Rollout
       保存obs、action、reward、old log probability、value

步骤3：计算固定的Return和Advantage

步骤4：开始epoch 1
       用当前Actor重新计算new probability和ratio
       更新Actor与Critic

步骤5：开始epoch 2
       obs、action、Advantage、old probability仍然不变
       当前Actor已经变化
       所以重新计算的new probability、ratio和梯度会变化

步骤6：训练几个epoch后停止使用该批数据

步骤7：用更新后的Actor收集下一批新Rollout
```

因此可以分成两类：

| 在一批PPO epoch中固定 | 每次更新重新计算 |
|---|---|
| Observation | Current Actor mean |
| Sampled action | New log probability |
| Old log probability | Probability ratio |
| Return | PPO Actor loss |
| Advantage | Gradient |

## 12. PPO clipping不等于其他限制

| 名称 | 限制什么 |
|---|---|
| Action clipping | 交给环境的动作限制在 `[-1,1]` |
| Gradient clipping | 限制一次反向传播的梯度范数 |
| PPO ratio clipping | 限制偏离old policy带来的目标收益 |

PPO clipping不直接限制力矩、关节角或网络参数，也不能单独保证机器人安全。

## 13. 运行本课图表

```bash
cd /home/yanjw/repo/my-first-repo
source .venv/bin/activate
python -m lessons.lesson_23_ppo_clipping.ppo_clipping
```

生成：

```text
outputs/lesson_23_ppo_clipping.png
```

这节只计算概率密度、ratio和clipped目标，不重新训练机器人策略。

## 14. 本课只检查四句话

1. Advantage在同一批PPO训练中是固定的。
2. Advantage正负控制的是已采样action概率的提高或降低，不直接等于mean增减。
3. Actor每更新一次，new probability、ratio、loss和梯度都会改变。
4. PPO允许一批数据做多个小更新，但不允许从远离old policy继续获得额外收益。

下一课才会把这套过程实现成完整单杆PPO训练。
