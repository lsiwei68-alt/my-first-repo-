# 第23课：PPO为什么限制策略更新

## 1. 问题来自“重复使用旧数据”

第22课每轮这样做：

```text
旧Actor采集3200条transition
→ Actor只更新一次
→ 丢弃数据并重新采集
```

这比较保守，但数据只使用一次。我们希望同一批数据训练多个mini-batch epoch，提高利用率。

问题是Actor第一次更新后已经变化。继续使用同一批数据时：

```text
数据中的action来自旧Actor
正在训练的是新Actor
```

如果新Actor变化太大，旧数据就越来越不能代表新Actor现在会访问的动作和状态。

## 2. Old policy到底是什么

Old policy不是另一个长期训练的模型。它是采集当前Rollout时Actor的冻结快照：

```text
采集前：复制 Actor → old policy
采集时：保存 old policy选择每个action的log probability
训练时：old probability保持不变，new probability随更新变化
```

下一批Rollout开始时，当前Actor又会成为新的old policy。

## 3. 沿用第22课真实样本

第22课第一批数据中有一行：

```text
old mean = 0
sampled raw action = +0.539
normalized Advantage = +0.358
std = 0.35
```

正Advantage表示这次动作的结果比预计好，Actor应该提高它的概率。

旧Actor在该动作处有一个概率密度。Actor更新mean以后，可以重新计算新概率密度。

## 4. Ratio表示动作概率改变了多少

PPO计算：

```text
ratio = new policy对已保存action的概率密度
        -----------------------------------
        old policy当时对该action的概率密度
```

快速解释：

| ratio | 含义 |
|---:|---|
| 1.0 | 新旧Actor同样容易选择这个动作 |
| 1.2 | 新Actor选择它的密度是旧Actor的1.2倍 |
| 0.8 | 新Actor选择它的密度只剩旧Actor的0.8倍 |

连续动作中“精确取某个数”的概率为零，严格说这里比较的是概率密度；为了阅读方便通常仍简称动作概率。

## 5. 很小的mean变化也可能造成明显ratio变化

对于真实样本 `action=+0.539`：

```text
old mean = 0.00 → ratio = 1.000
new mean = 0.05 → ratio ≈ 1.23
new mean = 0.30 → ratio明显超过1.2
```

虽然mean只移动0.05，但这个位于分布右侧的动作已经变得约1.23倍容易出现。

这解释了为什么只看网络参数变化量或mean差值并不直观；PPO直接观察已采样动作的新旧概率比。

## 6. 正Advantage时限制上边界

普通目标会计算：

```text
ratio × Advantage
```

当Advantage为正，ratio越大，目标越好。同一批旧数据反复训练可能持续把ratio推得很大。

PPO设置 `epsilon=0.2`，把用于目标计算的ratio限制到最多1.2：

```text
positive A：
ratio 1.0 → 继续鼓励提高概率
ratio 1.1 → 继续鼓励
ratio 1.2 → 到达收益上限
ratio 1.8 → 不再因为这条旧样本获得额外收益
```

它不是把实际ratio强行改回1.2，而是让越过边界以后，这条样本不再提供继续向外推的收益。

## 7. 负Advantage时限制下边界

第22课另一个真实样本：

```text
old mean = 0
sampled action = -0.443
normalized Advantage = -0.849
```

负Advantage要求降低该动作概率。但也不能使用一条旧样本把概率无限降低：

```text
negative A：
ratio 1.0 → 可以降低概率
ratio 0.9 → 可以继续降低
ratio 0.8 → 到达收益边界
ratio 0.3 → 不再因为这条旧样本获得额外收益
```

因此正负Advantage对应不同危险方向：

```text
正A：防止ratio升得过高
负A：防止ratio降得过低
```

## 8. min公式为什么看起来绕

PPO每条样本使用：

```text
min(
    ratio × Advantage,
    clip(ratio, 0.8, 1.2) × Advantage
)
```

`min`总是选择更保守、收益更低的那个结果：

- 正A且ratio太高：选择1.2倍的收益；
- 负A且ratio太低：选择0.8倍的结果；
- 更新朝错误方向时，PPO不会用clipping把错误遮住，仍保留不利目标推动它回来。

现在不需要背公式，只需记住“不给离旧策略太远的有利更新继续加分”。

## 9. PPO clipping不是什么

三个容易混淆的限制：

| 名称 | 限制对象 |
|---|---|
| Action clipping | 交给环境的动作必须位于 `[-1,1]` |
| Gradient clipping | 防止一次反向传播的梯度数值过大 |
| PPO ratio clipping | 限制偏离旧策略带来的目标收益 |

PPO clipping不直接限制关节角、力矩或网络参数，也不能单独保证机器人安全。

## 10. 为什么这样就能重复使用数据

同一批Rollout可以分成mini-batch训练多个epoch：

```text
固定old log probability
epoch 1：更新new Actor
epoch 2：重新计算new probability和ratio
epoch 3：继续更新，但clipping限制过度收益
```

PPO因此比第22课“一批数据只更新一次”更充分利用样本，同时降低策略一步变化过大的风险。

注意它只是降低风险，不保证每次更新后Return一定提高。实际实现还会观察KL散度、entropy、value loss和独立评估。

## 11. 运行

```bash
cd /home/yanjw/repo/my-first-repo
source .venv/bin/activate
python -m lessons.lesson_23_ppo_clipping.ppo_clipping
```

这节不训练机器人策略，运行只需一两秒，生成：

```text
outputs/lesson_23_ppo_clipping.png
```

图中依次展示动作分布、ratio变化、正Advantage clipping和负Advantage clipping。

## 12. 下一课

下一课把PPO真正放回单杆环境：

```text
并行/批量Rollout
→ 保存old log probability
→ 计算Return与Advantage
→ 多个mini-batch epoch
→ clipped Actor更新和Critic更新
→ 独立确定性评估
```

训练仍限制在10分钟以内，并与第22课最小Actor-Critic结果比较。
