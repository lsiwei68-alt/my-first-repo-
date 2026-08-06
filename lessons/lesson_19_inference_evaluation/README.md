# 第 19 课：Checkpoint推理与闭环评估

这一课不训练新模型，只使用第18课已经训练好的checkpoint。

核心问题：

> 训练完成的网络怎样每20 ms实时输出动作，以及怎样判断它在什么范围内可靠？

## 1. Checkpoint是什么

第18课保存：

```text
outputs/lesson_18_policy.pt
```

它主要包含每层训练完成后的weight和bias。

它不包含：

- 专家数据集。
- 200个epoch的历史动作。
- 物理仿真状态。
- Reward或Return。
- 一个会继续运行的训练进程。

加载过程：

```text
创建相同的PolicyNetwork结构
    ↓
从checkpoint加载state_dict
    ↓
model.eval()
    ↓
开始推理
```

如果网络结构与checkpoint不一致，参数shape就无法匹配。

## 2. 一次推理

假设当前：

```text
q=0°
qdot=0
target=60°
```

构造：

```text
observation shape = (5,)
```

神经网络需要batch维度：

```text
(5,) → unsqueeze → (1, 5)
```

网络输出：

```text
(1, 1) → squeeze → action标量
```

推理使用：

```python
model.eval()
with torch.inference_mode():
    action = model(observation)
```

不调用loss、backward和optimizer，参数不会在机器人运行中自行变化。

## 3. 50 Hz闭环时间线

```text
t=0 ms
  采集q和qdot
  构造observation
  网络推理action
  action×8得到torque

t=0～20 ms
  torque保持不变
  物理仿真每2 ms更新一次，共10次

t=20 ms
  重新观测状态
  再次网络推理
```

一次推理必须明显短于20 ms，否则控制周期会超时。

当前网络很小，CPU推理通常远低于1 ms。

## 4. 整段RMS与稳态RMS

每一步位置误差：

\[
e_k=wrap(q_d-q_k)
\]

整段RMS：

\[
RMS_{all}=\sqrt{\frac1N\sum e_k^2}
\]

它包含从初始位置运动到目标的暂态误差。

最后0.5秒RMS：

\[
RMS_{steady}=RMS(e_{最后25个控制点})
\]

它更适合评价稳定后的跟踪精度。

两个指标要同时看：快速到达但稳态有偏差，与缓慢到达但最终准确，是不同控制表现。

## 5. 稳定与成功

本课定义最近连续0.5秒：

```text
abs(velocity) < 0.05 rad/s
```

表示状态基本稳定。

再加：

```text
abs(position error) < 1°
```

才表示成功稳定在目标附近。

所以：

```text
停在错误角度：稳定，但没有成功
停在目标附近：稳定且成功
仍在振荡：尚未稳定
```

## 6. 三种测试范围

第18课训练目标只有：

```text
30°、60°、90°
```

### 训练目标60°

这是训练数据直接覆盖的目标，应当表现最好。

### 插值目标45°

45°没有直接出现在目标集合中，但位于30°和60°之间。网络若学到平滑关系，通常能够插值。

### 范围外目标150°

150°远离训练目标范围。网络没有见过对应输入与正确动作，输出即使仍在 \([-1,1]\)，也不保证控制正确。

## 7. Tanh限幅不等于安全可靠

网络最后一层Tanh保证：

\[
action\in[-1,1]
\]

它只能保证数值范围，不能保证：

- 动作方向正确。
- 轨迹稳定。
- 目标可达。
- 网络在训练分布外仍然合理。

所以部署不能只检查输出有没有越界，还要检查输入分布和闭环行为。

## 8. 为什么训练分布外会失败

监督学习网络主要学习训练样本覆盖区域中的函数。

```text
训练范围内：有许多专家答案约束网络
训练范围之间：可以尝试平滑插值
训练范围外：属于外推，缺少数据约束
```

应对方式包括：

- 扩大训练数据覆盖范围。
- 随机化初始状态和目标。
- 明确部署输入边界。
- 超出边界时切换安全控制器或拒绝任务。
- 在闭环仿真中专门测试边界和失败案例。

## 9. 与ONNX部署的关系

当前使用PyTorch checkpoint：

```text
observation
  → PyTorch model
  → action
```

以后导出ONNX：

```text
同样的observation
  → ONNX Runtime
  → action
```

模型格式变化，但必须保持一致的：

- Observation顺序和单位。
- Shape和dtype。
- 网络参数。
- Action含义与scale。
- 控制频率。

## 10. 运行

先确保第18课checkpoint存在：

```bash
cd /home/yanjw/repo/my-first-repo
source .venv/bin/activate
python -m lessons.lesson_18_neural_imitation.neural_imitation
python -m lessons.lesson_19_inference_evaluation.inference_evaluation
```

输出：

```text
outputs/lesson_19_inference_evaluation.png
```

本课不进行训练，运行时间主要是三组短仿真和推理测量。

## 11. 本课只需要掌握

1. Checkpoint保存训练后的参数，推理时不执行backward。
2. 网络每20 ms读取新状态并输出新动作。
3. 整段RMS和稳态RMS评价不同阶段。
4. 稳定不等于成功到达目标。
5. 训练范围内准确不代表范围外可靠。
6. 输出限幅不能代替分布外测试和安全边界。

下一课将移除专家action标签，让同一类Policy网络开始通过环境reward采样动作；训练仍限制在10分钟以内，并用短实验展示完整数据流。
