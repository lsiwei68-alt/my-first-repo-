# 第24课：完整最小PPO训练

## 1. 这一课只是在第22课中间加入重复训练

第22课：

```text
采集一批Rollout
→ 计算Return、Value、Advantage
→ Actor更新一次
→ 丢弃数据
```

第24课PPO：

```text
采集一批Rollout并冻结old probability
→ 计算Return、Value、Advantage
→ 同一批数据训练4个epoch
→ 每次重算new probability与ratio
→ clipped Actor更新
→ 丢弃数据并重新采样
```

PPO没有改变Actor的输入输出。部署时仍然是：

```text
5维Observation → Actor → 1维Action mean
```

## 2. 三层循环不要混在一起

默认配置：

```text
20个PPO update
每个update采集16条Rollout
每条Rollout 200步
每批3200条transition
同一批训练4个epoch
每个mini-batch 400条
```

结构是：

```text
外层：20次重新采样
  ├─ 用当前Actor采集16×200=3200条数据
  │
  └─ 中层：同一批数据训练4个epoch
       └─ 内层：每个epoch分成8个mini-batch
            └─ 每批400条，更新Actor和Critic一次
```

因此每次采样后：

```text
4 × 8 = 32次optimizer.step()
```

但环境transition仍然只采集了3200条。

## 3. 一批数据中什么固定

Rollout结束后固定：

```text
Observation                  (3200, 5)
Raw action                   (3200, 1)
Old log probability          (3200, 1)
Return                       (3200, 1)
Normalized Advantage         (3200, 1)
```

这五项在4个epoch中不会改变。

## 4. 每个mini-batch重新计算什么

每次使用当前Actor计算：

```text
Current mean
New log probability
Ratio = exp(new log probability - old log probability)
Clipped Actor loss
```

所以同一条固定数据在epoch 1和epoch 4中可能产生不同ratio与梯度。

## 5. 第一批数据会直接打印变化过程

程序在训练前记录epoch 0，此时：

```text
new Actor = old Actor
所有ratio = 1
clip fraction = 0%
```

完成每个epoch后，用同一批3200条固定数据重新计算：

```text
第一条transition的ratio
整批active clip fraction
```

其中active clip表示：

```text
正Advantage且ratio > 1.2
或
负Advantage且ratio < 0.8
```

这些样本已经进入“有利方向不再提供额外收益”的平台区。

## 6. Mini-batch为什么还要打乱

一次用全部3200条也能计算梯度，但mini-batch允许：

```text
400条 → 更新一步
重新取400条 → 再更新一步
```

每个epoch使用 `randperm` 打乱索引，确保3200条数据各使用一次。4个epoch中每条transition参与4次Actor和Critic训练，只是所在mini-batch不同。

## 7. Actor和Critic分别训练什么

Actor：

```text
输入：Observation
重算：Current mean、New log probability、Ratio
权重：固定Advantage
目标：最大化PPO clipped objective
```

Critic：

```text
输入：Observation + 剩余时间
输出：Value
目标：拟合固定Return
```

Actor没有正确action标签；Critic的标签来自环境Rollout的实际Return。

## 8. 为什么一个epoch以后不重算Advantage

标准PPO把当前Rollout当成old policy产生的一批固定训练目标：

```text
old action概率固定
Return固定
Advantage固定
```

Critic虽然在4个epoch中不断改变，但不会回头改写本批Advantage。下一次收集新Rollout后，再用更新后的Critic计算新Advantage。

这样一批数据的训练目标保持一致，也使new/old比较含义清楚。

## 9. 与第22课的比较

| 项目 | 第22课Actor-Critic | 第24课PPO |
|---|---:|---:|
| Rollout批大小 | 3200 | 3200 |
| 每批Actor训练 | 1次全批更新 | 4 epoch × 8 mini-batch |
| Old log probability | 不保存 | 保存 |
| Ratio clipping | 无 | `[0.8,1.2]`目标平台 |
| 默认采样总量 | 96000 | 64000 |
| 部署产物 | Actor | Actor |

这不是严格算法基准，因为网络初始化、学习率和更新次数不同。它只展示PPO怎样用更少的新采样、更多受限的重复训练完成同一任务。

## 10. 训练指标怎样读

`evaluation return`：

```text
关闭探索噪声，只执行Actor mean
最直接反映当前控制效果
```

`sampled rollout mean`：

```text
训练时带std=0.35随机探索
通常比确定性评估更抖动
```

`clip fraction`：

```text
当前批次中进入有利clipping平台的样本比例
不是越高越好
过高可能表示一次变化太大
```

`approximate KL`：

```text
新旧策略整体变化量的近似诊断
本课只记录，不用于提前停止
```

## 11. 本课仍然是教学简化版

为了让数据流可读，本实现省略或简化了：

- GAE，仍使用完整Monte Carlo Return；
- 可学习动作标准差；
- entropy bonus；
- value loss clipping；
- KL过大提前停止；
- 真正并行的向量化环境；
- observation与reward归一化。

成熟的RSL-RL、Stable-Baselines3或Isaac Lab训练配置会包含其中多项。

## 12. 运行

```bash
cd /home/yanjw/repo/my-first-repo
source .venv/bin/activate
python -m lessons.lesson_24_minimal_ppo.minimal_ppo
```

默认CPU训练预计十几秒，生成：

```text
outputs/lesson_24_minimal_ppo.png
outputs/lesson_24_minimal_ppo.pt
```

Checkpoint同时保存Actor和Critic。部署时仍然只需要Actor参数。

## 13. 本课验收

看程序输出回答：

1. epoch 0时为什么ratio必定为1？
2. Advantage固定时，为什么example ratio每个epoch仍然改变？
3. 3200条数据训练4个epoch，采样量为什么仍然只是3200？
4. PPO训练完成后，机器人运行时还需要old policy和ratio吗？
