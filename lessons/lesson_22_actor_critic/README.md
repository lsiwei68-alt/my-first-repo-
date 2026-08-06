# 第22课：最小Actor-Critic训练

## 1. 这一课终于更新Actor

前两课已经分别得到：

```text
第20课：Actor采样动作，环境保存Rollout
第21课：Critic预测Value，Return - Value得到Advantage
```

本课把它们连起来。每轮更新只重复四件事：

```text
1. 当前Actor采集16条新Rollout
2. Critic学习预测这些轨迹的Return
3. 计算Advantage = Return - Value
4. 用Advantage更新Actor
```

默认重复30轮，共采样：

```text
30 × 16 × 200 = 96000个transition
```

这里仿真跑得比实时快，所以CPU上只需要十几秒，并不需要等待96000×20 ms。

## 2. Actor和Critic各做什么

Actor负责控制：

```text
5维observation → 动作均值
固定std=0.35 → 训练时采样动作
```

Critic负责评分：

```text
5维observation + 回合剩余比例 → 预计Value
```

训练时两者都存在；部署时只运行Actor即可。

## 3. 一轮训练的具体数据流

假设某行Rollout记录：

```text
当前Actor均值 mean = 0.20
实际采样 raw action = 0.45
事后Return G = 4.2
Critic预计Value V = 2.7
Advantage A = 4.2 - 2.7 = +1.5
```

这表示动作0.45之后的实际表现比预计好，因此更新方向是：

```text
让当前状态下再次采到0.45附近动作的概率提高
```

另一个样本如果：

```text
raw action = -0.30
Advantage = -1.1
```

就降低再次采到它附近动作的概率。

Actor并没有看到“正确action应该是多少”。它只知道哪些实际采样比预期好，哪些比预期差。

## 4. Actor loss先按一句话理解

程序使用：

```text
Actor loss = -平均(log_probability × Advantage)
```

暂时不用推导对数概率。只看优化方向：

| Advantage | 更新效果 |
|---|---|
| 正 | 提高这次采样动作的概率 |
| 负 | 降低这次采样动作的概率 |
| 接近0 | 这次动作对Actor更新影响很小 |

负号来自PyTorch优化器默认做梯度下降，而我们希望提高好动作的概率。

## 5. Critic loss与Actor loss不是同一个东西

Critic做普通回归：

```text
Critic loss = 平均((Value预测 - 实际Return)²)
```

Actor则改变动作概率。两个loss数值单位、尺度和目标都不同，不能比较“谁的loss更小所以谁训练得更好”。

真正评价控制效果要关闭探索噪声，运行独立确定性评估并看：

- episode return；
- 最终角度误差；
- 整条运动曲线。

## 6. 为什么每轮都要采集新Rollout

Actor更新后，动作分布已经改变：

```text
旧Actor采集的数据 ≠ 新Actor当前会产生的数据
```

本课每轮只用当前Actor新采集的数据更新一次Actor，下一轮立即重新采样。这叫on-policy训练。

如果拿一批旧数据反复大幅更新，策略可能已经离产生这些数据的旧策略很远，评分关系就不再可靠。

## 7. 训练结果为什么不是单调上升

默认种子下通常可以看到：

```text
update 0：Return约2.5
update 5：明显上升
update 10：可能暂时下降
后续：重新上升到约170
```

原因包括：

- Rollout由随机动作采样，数据有噪声；
- Critic只是近似预测，Advantage也会有误差；
- 一次Actor更新可能对某些状态改善、对另一些状态变差；
- 当前算法没有限制新旧策略一次改变多少。

所以“训练曲线有波动”和“算法完全没有学习”不是一回事。要结合整体趋势和独立评估判断。

## 8. 这与PD控制的关系

训练后曲线会把Actor均值与PD专家画在一起，但PD只用于事后比较，没有提供训练action标签。

Actor可能学到类似的反馈规律：

```text
离目标较远 → 较大正向动作
接近目标 → 减小动作
```

它不需要参数与PD完全相同，只需要在环境reward下获得较好闭环表现。

## 9. 本课不是PPO

本课是最小Monte Carlo Actor-Critic：

- 用完整Rollout Return训练Critic；
- 用Advantage做一次Actor策略梯度更新；
- 没有PPO clipping；
- 没有GAE；
- 没有并行GPU环境。

它的价值是让完整训练链路第一次真正工作。下一课再只解决一个问题：为什么要限制Actor一次更新的幅度。

## 10. 运行

```bash
cd /home/yanjw/repo/my-first-repo
source .venv/bin/activate
python -m lessons.lesson_22_actor_critic.actor_critic
```

默认CPU训练约十几秒，远低于10分钟限制。生成：

- `outputs/lesson_22_actor_critic.png`；
- `outputs/lesson_22_actor_critic.pt`。

Checkpoint同时保存Actor和Critic。真正部署时只需加载其中的 `actor_state_dict`。

## 11. 本课只需要回答四个问题

1. 正Advantage的动作概率应该提高还是降低？
2. Critic输出的是动作还是预计成绩？
3. 为什么Actor每轮更新后需要重新采样？
4. 为什么训练中的Return不保证每轮都上升？
