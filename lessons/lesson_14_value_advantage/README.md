# 第 14 课：Value、Q-value与Advantage

## 1. 先看固定实验

把单杆固定在同一个初始状态：

```text
当前角度 q = 0°
当前速度 qdot = 0
目标角度 = 60°
```

只改变第一步动作：

```text
实验A：第一步action=-1，之后全部使用专家
实验B：第一步action= 0，之后全部使用专家
实验C：第一步action=+1，之后全部使用专家
```

这样，三次实验的唯一区别就是第一步动作。

使用 \(\gamma=0.99\)，实际结果约为：

| 第一步action | 第一笔reward | 后续折扣总回报 |
|---:|---:|---:|
| -1 | 0.00863 | 69.604 |
| 0 | 0.01244 | 70.525 |
| +1 | 0.00972 | 71.360 |

第一步reward认为action=0最好；长期结果认为action=+1最好。

## 2. Q-value：状态下采取这个动作值多少

Q-value写成：

\[
Q^\pi(s,a)
\]

具体含义：

> 在状态 \(s\) 先执行动作 \(a\)，然后一直按照策略 \(\pi\) 行动，预计能获得多少折扣回报。

在本课中：

- \(s\)：杆位于0°、速度为0、目标为60°。
- \(a\)：指定的第一步动作。
- \(\pi\)：第一步之后使用的专家策略。

所以：

```text
Q(s,-1) ≈ 69.604
Q(s, 0) ≈ 70.525
Q(s,+1) ≈ 71.360
```

Q评价的是“状态＋动作”这一对，而不是只评价动作。相同的 `action=+1` 在0°可能合理，在已经超过60°时可能很差。

## 3. V-value：处在这个状态通常值多少

现在假设当前策略在第一步不是固定动作，而是：

```text
20%概率选择 -1
30%概率选择  0
50%概率选择 +1
```

那么处在状态 \(s\) 时，按当前策略行动的平均预期回报为：

\[
V^\pi(s)=\sum_a\pi(a|s)Q^\pi(s,a)
\]

代入：

\[
V(s)=0.2Q(s,-1)+0.3Q(s,0)+0.5Q(s,+1)
\]

V评价的是：

> 不提前指定某个动作，只问当前策略从这个状态出发，通常能拿多少分。

Q评价具体动作，V评价策略在这个状态的平均水平。

## 4. Advantage：这个动作比通常水平好多少

定义：

\[
\boxed{A(s,a)=Q(s,a)-V(s)}
\]

- \(A>0\)：动作比当前策略的通常水平好。
- \(A<0\)：动作比通常水平差。
- \(A=0\)：动作和平均水平相当。

假设本课算出的 \(V(s)\) 约为70.8，那么：

```text
action=-1：Q低于V，Advantage为负
action= 0：Q略低于V，Advantage为负
action=+1：Q高于V，Advantage为正
```

策略更新就有了明确方向：

- 增加正Advantage动作的概率。
- 降低负Advantage动作的概率。

## 5. 为什么不直接使用Return

假设机器人已经在59°，即使采取一个普通动作也可能获得很高return，因为这个状态本身很容易。

另一个机器人还在0°，即使采取正确动作，短期return可能仍较低，因为状态本身困难。

只比较return可能混淆：

```text
高分是因为状态本来就好？
还是因为这次动作特别好？
```

V提供状态基线，Advantage把状态本身的难易扣除：

```text
这次实际结果
    -
当前状态通常结果
    =
这个动作额外带来的好坏
```

这也能降低策略梯度的方差，使训练更稳定。

## 6. Value怎样估计尚未发生的未来

上一课的完整return要等待后续reward真实发生。

如果已经执行一步并得到：

- 当前真实reward：\(r_t\)
- 下一个状态：\(s_{t+1}\)

Value网络可以预测下一个状态的未来价值：

\[
V(s_{t+1})
\]

于是构造一步目标：

\[
\boxed{
y_t=r_t+\gamma V(s_{t+1})
}
\]

含义：

```text
已经发生的当前一步：使用真实reward
尚未发生的未来：使用Value网络预测
```

这叫bootstrapping。

如果任务真正terminated，后面已经没有未来reward：

\[
y_t=r_t
\]

如果只是因为时间限制truncated，物理任务本身仍可能继续，通常仍应保留 \(V(s_{t+1})\)。这就是前面区分terminated和truncated的重要原因。

## 7. Value网络是什么

在PPO中通常有一个神经网络：

```text
observation
    ↓
Value network
    ↓
一个标量V(s)
```

输入和策略类似，例如：

\[
[\sin q,\cos q,\dot q,\sin q_d,\cos q_d]
\]

输出不是action，而是：

```text
从当前状态继续运行，预计能取得多少折扣回报
```

PPO通常同时训练：

- Actor/Policy：输出动作分布。
- Critic/Value：预测状态价值。

## 8. Q网络与Value网络的区别

Q网络输入状态和动作：

```text
state + action → Q(s,a)
```

Value网络只输入状态：

```text
state → V(s)
```

像DQN这样的离散动作算法常直接学习Q。PPO面对连续机器人动作时，通常学习policy和V，再通过采样数据估计Advantage。

## 9. 一个重要性质

因为V是Q在当前策略动作分布下的平均值：

\[
V(s)=\mathbb E_{a\sim\pi}[Q(s,a)]
\]

所以Advantage的策略加权平均值为0：

\[
\mathbb E_{a\sim\pi}[A(s,a)]=0
\]

这并不表示所有动作都一样，而是正、负Advantage围绕当前策略平均水平分布。

## 10. 运行

```bash
cd /home/yanjw/repo/my-first-repo
source .venv/bin/activate
python -m lessons.lesson_14_value_advantage.value_advantage
```

输出：

```text
outputs/lesson_14_value_advantage.png
```

## 11. 本课需要掌握

1. Q评价在某状态采取某动作后的长期结果。
2. V评价当前策略从某状态出发的平均长期结果。
3. Advantage等于Q减V，表示动作比通常水平好或坏多少。
4. Value可以估计尚未真实发生的未来回报。
5. PPO用Advantage决定提高还是降低已采样动作的概率。

下一课将用一个最小随机策略讲Policy Gradient：怎样把正、负Advantage真正变成策略参数的更新。
