# 第 13 课：MDP、轨迹与折扣回报

## 1. 强化学习在优化什么

控制器常根据当前误差直接计算动作；强化学习策略则通过数据，寻找能够让长期累计奖励更高的行为。

强化学习通常把环境描述成马尔可夫决策过程（Markov Decision Process，MDP）：

\[
\mathcal M=(\mathcal S,\mathcal A,P,R,\gamma)
\]

不需要先记符号，先看它们在单杆任务中的对应关系。

## 2. MDP的五个组成部分

### 状态 \(s_t\)

描述当前做决策所需的信息。本课策略收到：

\[
s_t=[\sin q,\cos q,\dot q,\sin q_d,\cos q_d]
\]

如果当前信息足以预测执行动作后的状态分布，就满足马尔可夫性质。简单说：

> 已知现在以后，预测未来不需要再翻阅更早的历史。

真实机器人可能因为延迟、接触、未观测外力等原因不能完全满足，所以常加入历史观测或使用带记忆的策略。

### 动作 \(a_t\)

本课为归一化力矩：

\[
a_t\in[-1,1]
\]

### 状态转移 \(P\)

描述执行动作后环境如何到达下一个状态：

\[
s_{t+1}\sim P(s_{t+1}|s_t,a_t)
\]

本课的转移由刚性杆动力学和数值积分决定。给定完全相同的状态和动作，结果是确定的；更复杂环境可以包含噪声和随机化。

### 奖励 \(R\)

环境在每一步给出标量评价：

\[
r_t=R(s_t,a_t,s_{t+1})
\]

本课奖励关节接近60°，并惩罚速度和动作。

### 折扣因子 \(\gamma\)

决定未来奖励在当前有多重要：

\[
0\le\gamma\le1
\]

## 3. Policy

策略描述在给定状态下如何选择动作：

\[
a_t\sim\pi(a_t|s_t)
\]

手写PD是确定性策略：相同状态总是产生相同动作。

PPO通常训练一个随机策略：网络输出动作分布的参数，训练时从分布采样，评估时常使用均值动作。

策略不是环境的一部分。更换策略，不需要修改动力学与reward。

## 4. Trajectory

从reset到episode结束得到一条轨迹：

\[
\tau=(s_0,a_0,r_0,s_1,a_1,r_1,\ldots,s_T)
\]

训练数据不是孤立的状态，而是一批这样的时间序列。

程序里一次rollout会保存：

- 每一步observation或状态。
- 策略选择的action。
- 环境返回的reward。
- episode结束标志。

## 5. Reward与Return

Reward只评价一步：

\[
r_t
\]

从时刻 \(t\) 开始的折扣回报是：

\[
\boxed{
G_t=r_t+\gamma r_{t+1}+\gamma^2r_{t+2}+\cdots
}
\]

强化学习希望提高的是期望回报，而不是单独某一步的reward：

\[
J(\pi)=\mathbb E_{\tau\sim\pi}[G_0]
\]

## 6. 当前环境里的反直觉例子

从 \(q=0,\dot q=0\) 开始，逐个尝试第一步动作。

零动作：

```text
action = 0
immediate reward ≈ 0.01244
```

专家策略为了抬杆，第一步使用最大正力矩：

```text
action = 1
immediate reward ≈ 0.00972
```

专家第一步反而得分更低，原因是：

- 20 ms内角度改善很小。
- 关节速度已经增大。
- 大动作受到惩罚。

只优化当前reward的策略会倾向于不动。

但从整个episode看：

- 零动作一直留在0°附近，持续拿低分。
- 专家暂时付出代价，把杆抬到60°，之后连续获得接近1的奖励。

因此长期return会完全反转策略排名。

## 7. Gamma怎样影响未来

### \(\gamma=0\)

\[
G_t=r_t
\]

完全不关心未来。当前例子中，它会认为零动作优于专家第一步。

### \(\gamma=0.9\)

10步后的奖励权重：

\[
0.9^{10}\approx0.35
\]

50步后的权重约为0.005，比较短视。

### \(\gamma=0.99\)

100步后的奖励权重：

\[
0.99^{100}\approx0.366
\]

能够重视更长期的机器人行为。

### \(\gamma=1\)

有限episode中所有未来reward权重相同：

\[
G_t=\sum_{k=t}^{T-1}r_k
\]

但在无限任务中可能不收敛，估计方差也可能更大。

## 8. Gamma的有效时间尺度

常用直觉：

\[
有效步数\approx\frac{1}{1-\gamma}
\]

例如：

```text
gamma=0.90 → 约10步
gamma=0.99 → 约100步
gamma=0.995 → 约200步
```

本课policy频率为50 Hz，所以100步约等于2秒。选择gamma时不仅要看数值，还要结合控制频率。

## 9. Reward-to-go

轨迹中每个时刻都有自己的未来回报：

\[
G_t=r_t+\gamma G_{t+1}
\]

可以从轨迹末尾向前递推：

```python
future_return = 0
for t in reversed(range(T)):
    future_return = reward[t] + gamma * future_return
    returns[t] = future_return
```

后续REINFORCE会使用这些return评价每个动作对未来结果的贡献。

## 10. MDP与Observation的一个细节

环境内部状态与策略observation不总是相同。

例如本课有最大episode步数。如果策略的最优决策依赖“还剩多少时间”，严格来说剩余时间也应该属于状态；但当前observation没有提供它。

这提示我们：设计observation时，要包含完成决策真正需要的信息。人形策略常加入历史帧，也是为了补偿单帧观测不足。

## 11. 运行

```bash
cd /home/yanjw/repo/my-first-repo
source .venv/bin/activate
python -m lessons.lesson_13_mdp_return.mdp_return
```

输出：

```text
outputs/lesson_13_mdp_return.png
```

## 12. 本课需要掌握

1. MDP由状态、动作、转移、奖励和折扣因子组成。
2. Policy根据状态选择动作，trajectory记录完整交互序列。
3. Reward是单步分数，return是未来奖励的折扣总和。
4. 最大化当前reward可能产生短视行为。
5. Gamma决定策略的时间视野，并且必须结合policy频率理解。

下一课将讲Value、Q-value和Advantage：不只看一次轨迹得了多少分，还要判断在当前状态下某个动作比通常水平好多少。
