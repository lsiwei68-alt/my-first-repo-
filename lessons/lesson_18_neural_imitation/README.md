# 第 18 课：PyTorch神经网络模仿专家

这一课开始使用真正的神经网络，但仍然不是强化学习。

训练目标保持不变：

> 给定observation，让网络输出尽可能接近专家的action。

## 1. 为什么从线性模型换成网络

第17课只有：

\[
action=w_e\times error+w_v\times velocity+b
\]

它不能准确表示专家中的 \(\sin(q)\) 重力关系和复杂限幅区域，闭环最终停在约54°。

神经网络增加隐藏层，让输入能够进行多次组合和非线性变换。

## 2. 输入和输出

网络输入与Gymnasium环境observation一致：

\[
[\sin q,\cos q,\dot q,\sin q_d,\cos q_d]
\]

Shape：

```text
单条observation：(5,)
一批observation：(batch_size, 5)
```

输出：

```text
归一化action，shape=(batch_size, 1)
```

最后使用Tanh，把输出限制在 \([-1,1]\)。

## 3. 网络结构

```text
[batch, 5]
    ↓ Linear(5, 32)
[batch, 32]
    ↓ Tanh
[batch, 32]
    ↓ Linear(32, 32)
[batch, 32]
    ↓ Tanh
[batch, 32]
    ↓ Linear(32, 1)
[batch, 1]
    ↓ Tanh
action in [-1, 1]
```

网络只有1281个可训练参数，CPU几秒内即可训练完成。

## 4. 数据集

程序使用自己的单杆仿真专家生成数据：

```text
角度：-30°到120°
速度：-4到+4 rad/s
目标：30°、60°、90°
```

每条样本：

```text
5维observation → 1维expert action
```

80%用于训练，20%用于验证。

## 5. Batch是什么

不一次使用全部数据，也不一次只使用一条，而是每次取128条：

```text
observations shape = [128, 5]
expert actions shape = [128, 1]
```

网络一次并行计算128个预测action。

完整训练集全部用过一次，称为一个epoch。

## 6. 一次参数更新

### Forward

```text
observations
    ↓
network
    ↓
predicted actions
```

### Loss

比较网络输出与专家action：

\[
loss=mean((a_{network}-a_{expert})^2)
\]

### Backward

```python
loss.backward()
```

PyTorch根据计算图求出每个参数应该怎样变化才能降低loss。

### Optimizer

```python
optimizer.step()
```

Adam根据梯度更新1281个参数。

### 清空旧梯度

```python
optimizer.zero_grad()
```

否则PyTorch默认会累积多次梯度。

完整顺序：

```text
forward
  → loss
  → zero_grad
  → backward
  → optimizer.step
```

## 7. 验证集为什么不更新参数

验证集用于回答：

> 网络对没有参与参数更新的数据是否仍然准确？

因此验证时：

```python
model.eval()
with torch.inference_mode():
    validation_prediction = model(validation_observation)
```

只计算loss，不调用backward和optimizer。

如果用验证集更新参数，它就不再是独立检查数据。

## 8. Checkpoint

训练完成后保存：

```text
outputs/lesson_18_policy.pt
```

保存的是网络参数。重新运行控制前：

```text
创建相同网络结构
  → 加载state_dict
  → model.eval()
  → 使用inference_mode推理
```

这已经接近后续ONNX部署的基本流程。

## 9. 闭环验证仍然必要

训练loss小只表示单步action接近专家。

程序会重新加载checkpoint并放回环境：

```text
observation
  → restored PyTorch network
  → action
  → torque
  → dynamics
  → next observation
```

比较：

- 第17课线性模型。
- PyTorch神经网络。
- 原始专家。

网络只有在连续闭环运行中也接近专家，才说明模仿结果真正可用。

## 10. 训练时长原则

本课默认200个epoch，CPU目标是数秒级。

后续教学任务遵守：

- 默认训练不超过10分钟。
- 优先缩小网络、数据和迭代次数。
- 重点展示完整数据流和图表，不以长时间训练换取少量性能。
- Isaac Lab重训练先做短冒烟测试，正式长训练单独决定。

## 11. 与强化学习的关系

当前网络已经具备Policy的运行形式：

```text
observation → neural network → action
```

当前训练信号：

```text
专家action
```

后续强化学习训练信号：

```text
环境reward
```

网络结构可以相似，主要变化是怎样评价输出动作、怎样计算参数更新方向。

## 12. 运行

```bash
cd /home/yanjw/repo/my-first-repo
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m lessons.lesson_18_neural_imitation.neural_imitation
```

输出：

```text
outputs/lesson_18_neural_imitation.png
outputs/lesson_18_policy.pt
```

## 13. 本课只需要掌握

1. 神经网络仍然是observation到action的带参数函数。
2. 隐藏层让模型能够表达非线性关系。
3. Batch是一组并行训练样本，epoch表示完整遍历一次训练集。
4. Loss衡量模仿误差，backward计算梯度，optimizer更新参数。
5. 验证集只检查，不参与更新。
6. 单步loss之后仍需闭环验证。

下一课不增加新训练算法，将重点拆解训练好的网络在每个20 ms控制周期中如何推理、怎样加载checkpoint，以及训练分布之外的状态为什么可能失败。
