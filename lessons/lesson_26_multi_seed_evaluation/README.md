# 第26课：多随机种子与可靠评估

## 1. 先看一个具体问题

第25课只训练了一次：

```text
training seed = 25
最终平均Return = -206.1
```

这能证明“这一次训练有效”，但不能证明：

```text
同样的算法重新训练，通常都能得到相近结果
```

神经网络训练、探索动作和环境采样都包含随机性。一次结果可能特别好，也可能特别差。

## 2. Seed到底控制什么

训练seed会影响：

```text
网络初始权重
训练环境的初始状态序列
Actor探索时采样的动作
mini-batch打乱顺序
```

因此即使超参数和代码完全相同，不同训练seed也可能学出不同策略。

seed不是“让训练没有随机性”，而是给伪随机数生成器一个可重复的起点：

```text
相同代码 + 相同版本 + 相同seed + 确定性计算条件
→ 通常可以复现相同随机序列
```

## 3. 训练seed和评估seed不是一回事

本课训练三个模型：

```text
training seeds = [25, 26, 27]
```

训练seed回答：

```text
换一次训练随机过程，结果会不会变化？
```

每个模型都使用相同的10个评估seed：

```text
evaluation seeds = [1000, 1001, ..., 1009]
```

评估seed控制Pendulum的初始角度和初始角速度，回答：

```text
这个已经训练好的模型，从不同初始状态出发表现如何？
```

## 4. 为什么必须固定评估seed

假设有两个策略：

```text
策略A：抽到10个容易的初始状态，平均Return=-100
策略B：抽到10个困难的初始状态，平均Return=-300
```

不能据此判断A更好，因为策略和测试题同时变了。

公平比较应当是：

```text
模型A ─┐
       ├→ 完全相同的10个初始状态
模型B ─┘
```

这叫控制变量。只改变训练随机性，评估条件保持不变。

## 5. 两种不同的波动

程序会打印类似：

```text
training seed 25: -206 ± 113
training seed 26: -180 ± 90
training seed 27: -250 ± 140

across training seeds: -212 ± 29
```

这里有两种标准差：

### 每个模型后面的±

例如：

```text
seed 25: -206 ± 113
```

`113`来自同一个模型面对10个不同初始状态的波动。这反映任务初始状态的难易差异。

### across training seeds后面的±

例如：

```text
3次训练最终均值：-212 ± 29
```

`29`来自3次独立训练最终成绩的波动。这才反映训练算法的稳定性。

二者不能混为同一个标准差。

## 6. 数据层级

本课的数据结构是：

```text
3个training seed
  └── 每个训练出1个模型
        └── 每个模型评估10个episode
              └── 每个episode有200条transition
```

最终评估共有：

```text
3 × 10 = 30个episode
30 × 200 = 6000条评估transition
```

这些评估transition不会用于训练Actor，只用于评价已经训练好的模型。

## 7. 应该报告什么

一个比较诚实的实验报告至少包括：

```text
训练seed列表
每个seed单独的最终成绩
跨训练seed的mean ± std
每个模型使用相同评估协议
训练步数、环境版本和主要超参数
```

不要只挑最好的seed作为算法成绩。最好的模型可以保存用于演示，但报告中仍要保留所有运行结果。

本课只有3个训练seed，足以看懂方法，但统计上仍然很少。正式实验通常应根据计算预算增加重复次数，并报告置信区间。

## 8. 为什么曲线不完全相同

三个模型都使用：

```text
相同PPO代码
相同网络结构
相同超参数
相同训练步数
```

但它们早期探索到的状态和动作不同：

```text
早期数据不同
→ Actor和Critic更新方向不同
→ 后续策略不同
→ 后续采集的数据继续不同
```

这是一个不断反馈的闭环，所以很小的初始随机差异也可能逐渐放大。

## 9. 运行

```bash
cd /home/yanjw/repo/my-first-repo
source .venv/bin/activate
python -m lessons.lesson_26_multi_seed_evaluation.multi_seed
```

默认执行3次短训练，CPU约1分钟，生成：

```text
outputs/lesson_26_multi_seed_evaluation.png
outputs/lesson_26_best_ppo.zip
```

其中checkpoint保存评估均值最高的模型，但图和终端会报告全部3次结果。

## 10. 生成单摆动画

训练完成后，不需要重新训练。直接加载保存的最佳模型：

```bash
python -m lessons.lesson_26_multi_seed_evaluation.animate_pendulum
```

默认使用评估seed `1004`。它从接近竖直向下的 `-179.7°` 开始，比接近直立的seed更容易观察摆起过程。程序逐步执行：

```text
当前Observation
→ PPO Actor确定性推理
→ 输出关节力矩
→ Pendulum-v1前进一步
→ 按真实theta绘制下一帧
```

生成：

```text
outputs/lesson_26_trained_pendulum.gif
```

GIF按20帧每秒播放。环境每步是0.05秒，因此动画时间和仿真时间一致：

```text
1 / 0.05 = 20 Hz
200步 / 20 Hz = 10秒
```

## 11. 本课验收

1. training seed和evaluation seed分别控制什么？
2. 为什么3个模型必须使用相同的evaluation seed？
3. 单个模型10个episode的标准差代表什么？
4. 3次训练最终均值的标准差又代表什么？
5. 为什么不能只报告最好的一次训练？
