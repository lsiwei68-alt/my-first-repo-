# 第 16 课之后的实践学习路线

## 1. 这份计划解决什么问题

这份路线承接第16课，不替代原来的 [24周学习计划](learning-plan.md)。

此前已经学习：

- PD、轨迹控制和重力补偿。
- FK、IK、Jacobian和奇异点。
- Gymnasium环境的observation、action、reward和控制周期。
- 两动作策略与连续动作分布的最小训练示例。

后续目标是完成一条可以实际运行和验证的主线：

```text
observation
  → 神经网络Policy
  → continuous action
  → action后处理
  → PD / torque
  → 物理仿真
  → reward与训练
  → ONNX导出
  → 独立推理与Sim2Sim
```

学习方式调整为：

1. 先运行具体例子和观察曲线。
2. 再给已经看到的现象贴术语标签。
3. 每次只增加一个主要变量。
4. 抽象概念暂时不懂时不继续叠加公式。
5. 每节必须有代码、数值结果、图或动画以及测试。
6. 默认单次教学训练不超过10分钟，优先使用小模型和短实验展示完整过程。

未来课号是暂定安排，可以根据理解程度拆分或合并。

## 2. 路线总览

| 阶段 | 暂定课程 | 核心问题 | 主要产物 | GPU |
|---|---|---|---|---|
| A. 神经网络策略 | 17～19 | observation怎样变成不同action | 模仿专家的小网络 | 本地CPU |
| B. 强化学习训练 | 20～24 | 没有专家标签时怎样靠reward学习 | 最小Actor-Critic与PPO | 本地CPU/GPU可选 |
| C. 标准环境验证 | 25～26 | 自己的实现怎样与成熟工具对齐 | Gymnasium训练与实验报告 | 本地优先 |
| D. Isaac Lab | 27～29 | 怎样并行训练大量机器人 | 官方任务复现与reward消融 | 云端GPU |
| E. 人形运动策略 | 30～32 | Policy怎样连接关节目标和PD | 人形策略链路说明与实验 | 云端GPU |
| F. 导出与部署 | 33～35 | 训练产物怎样独立运行 | ONNX推理与MuJoCo Sim2Sim | 本地＋云端 |

## 3. 阶段A：从连续动作到神经网络策略

### 第17课：不同状态需要不同动作

当前第16课只学习一个全局动作均值，所有状态都会输出相同动作。第17课加入多个角度和速度。

先使用线性模型：

\[
action=w_1(q_d-q)+w_2\dot q+b
\]

实践内容：

- 准备多个角度和速度样本。
- 比较固定动作与状态相关动作。
- 可视化位置误差、速度和输出力矩的关系。
- 观察参数 \(w_1,w_2,b\) 改变后的控制行为。

验收：

- 能用自然语言解释一个observation如何经过参数变成action。
- 能指出这个线性模型与PD控制器的相似之处。

### 第18课：PyTorch网络模仿专家

先不使用强化学习。由“PD＋重力前馈”专家生成公开的自有仿真数据：

```text
observation → expert action
```

训练一个小型多层感知机：

```text
5维observation
  → Linear
  → 激活函数
  → Linear
  → 1维action
```

只在具体训练过程中介绍：

- Dataset和batch。
- Forward和loss。
- Backward和optimizer。
- Epoch、训练集和验证集。
- Checkpoint保存与加载。

验收：

- 网络在验证集上的action误差明显低于未训练模型。
- 能读出每层输入输出shape。
- 能解释loss下降不等于闭环控制一定成功。

### 第19课：神经网络闭环控制

把第18课网络放回Gymnasium环境：

```text
环境observation
  → 神经网络
  → action
  → 单杆动力学
  → 新observation
```

比较：

- 专家轨迹。
- 神经网络轨迹。
- 未见初始角度上的泛化。
- 单步action误差和整段控制误差。

验收：

- 网络能够从多个初始角度控制单杆到目标附近。
- 能解释开环数据拟合与闭环部署的差异。

### 阶段A产物

- 自己生成的专家数据集。
- 一个PyTorch策略checkpoint。
- 专家与神经网络闭环轨迹对比图。
- 第一张清晰的 `observation → network → action` 数据表。

## 4. 阶段B：从模仿专家到强化学习

### 第20课：策略自己探索

移除专家action标签。网络输出连续动作分布：

```text
observation → action mean
固定std → 随机采样action
```

实践重点：

- 观察同一状态下的多个随机动作。
- 保存完整rollout。
- 比较训练采样动作和评估均值动作。
- 暂时不推导复杂概率公式。

### 第21课：用真实日志重新理解评分基准

从一次实际rollout选择几个时刻，逐行展示：

```text
observation
action
reward
后续实际成绩
网络预计成绩
二者差值
```

等数据可见以后，再重新解释：

- Return：后续实际累计成绩。
- Value：网络预测的正常成绩。
- Advantage：实际结果比预测好或坏多少。

第14课的抽象材料在这里复习，不要求提前背诵。

### 第22课：最小Actor-Critic

训练两个职责不同的模块：

```text
Actor：observation → action分布
Critic：observation → 预计未来成绩
```

可视化：

- Actor动作均值如何变化。
- Critic预测与真实return的差距。
- 正、负相对成绩怎样改变动作概率。

### 第23课：PPO为什么限制更新幅度

用一个动作概率从旧值变到新值的数字例子解释：

- 更新太小：学习缓慢。
- 更新太大：旧数据失效，策略可能突然崩坏。
- PPO clipping：限制一次更新不要离旧策略太远。

先画概率变化，再引入对应公式。

### 第24课：完成最小PPO训练

在当前单杆环境中完成：

```text
并行/批量采样
  → 计算训练目标
  → 更新Actor
  → 更新Critic
  → 独立评估
```

验收：

- 训练后策略明显优于零动作和随机策略。
- 评估使用确定性动作，不混用训练采样成绩。
- 保存配置、随机种子、checkpoint和曲线。

### 阶段B产物

- 一个不依赖专家action的训练脚本。
- Actor与Critic训练曲线。
- 训练前后动作和轨迹对比。
- 一页PPO数据流说明。

## 5. 阶段C：标准Gymnasium环境与实验方法

### 第25课：迁移到标准环境

选择 `Pendulum-v1` 或 `CartPole-v1`：

- 读懂observation_space和action_space。
- 逐项拆解reward与termination。
- 使用成熟RL库训练。
- 与自己的最小实现比较接口和结果。

### 第26课：可复现RL实验

必须练习：

- 至少3个随机种子。
- 训练回报与独立评估回报分开。
- 报告均值和方差。
- 固定依赖与配置。
- 保存checkpoint和视频。
- 做一次单变量reward或超参数消融。

验收：

- 同一命令能够复现实验。
- 不能只用最好的一次运行下结论。
- 能解释训练曲线抖动不一定表示策略退化。

## 6. 阶段D：Isaac Lab并行训练

这一阶段才需要租用GPU服务器。之前所有内容优先在本地完成。

### 第27课：运行官方Isaac Lab任务

从官方CartPole或同等小任务开始，定位：

- Simulation和Scene。
- Articulation。
- Observation。
- Action。
- Reward。
- Termination和Event。

先使用少量环境冒烟测试，再扩大环境数量。

### 第28课：GPU并行环境

理解批量数据shape：

```text
[num_envs, observation_dim]
  → Policy一次前向
  → [num_envs, action_dim]
```

实践：

- 比较1、64、1024个环境。
- 测量采样速度和显存。
- 理解为什么并行仿真适合on-policy训练。

### 第29课：Reward单变量消融

只修改一个reward term，例如动作平滑惩罚，比较：

- Return。
- 任务成功率。
- 动作抖动。
- 能耗或力矩。

验收：

- 能解释每个reward term希望鼓励什么、可能带来什么副作用。
- 有基线组和实验组，而不是只展示成功视频。

## 7. 阶段E：人形机器人运动策略

### 第30课：拆解人形Observation与Action

建立完整表格，记录每一项：

- 名称。
- Shape。
- 单位。
- 坐标系。
- 归一化方式。
- 数据来源。

常见observation包括：

- Base角速度和重力方向。
- 速度或动作指令。
- 关节位置与速度。
- 上一帧action。
- 历史观测。

常见action后处理：

\[
q_{target}=q_{default}+action\_scale\times action
\]

### 第31课：Policy、PD和动力学链路

完整追踪：

```text
observation
  → Policy
  → normalized action
  → joint target
  → PD controller
  → torque
  → simulator / motor
```

验收：

- 能区分模型输出、目标关节角、关节力矩和电机侧命令。
- 能说明policy frequency、physics frequency和decimation。

### 第32课：Velocity Tracking与Motion Tracking

比较：

```text
Velocity Tracking：给速度指令，策略自主产生步态
Motion Tracking：给参考动作，策略跟踪身体和关节运动
```

再回到公开SONIC资料，分析它在全身遥操作链路中的位置，以及训练产物的输入、输出和下游控制器。

## 8. 阶段F：ONNX、独立推理与Sim2Sim

### 第33课：导出和验证ONNX

实践：

- 切换PyTorch `eval` 模式。
- 固定输入输出签名。
- 导出ONNX。
- 用同一输入比较PyTorch和ONNX输出。
- 记录模型输入名称、shape、dtype和关节顺序。

### 第34课：独立推理程序

脱离训练环境内部对象，重建：

```text
原始机器人状态
  → observation构造
  → normalization
  → ONNX Runtime
  → action后处理
  → joint target
```

这一步直接对应实际机器人软件中 `obs builder → inference → controller` 的边界。

### 第35课：MuJoCo Sim2Sim

在MuJoCo中运行同一策略，并逐项核对：

- 关节顺序和正负方向。
- 弧度与其他单位。
- 默认关节角。
- Observation顺序和归一化。
- Action scale与限幅。
- PD参数。
- 控制频率和仿真步长。
- 延迟、噪声和物理参数。

### 阶段F产物

- ONNX模型和输入输出说明。
- 独立Python推理程序。
- PyTorch与ONNX一致性测试。
- Isaac Lab与MuJoCo轨迹对比报告。

## 9. 选修方向

完成主线后再选择，不同时展开：

### A. 人形全身控制与遥操作

- Motion retargeting。
- VR三点或多点遥操作。
- 全身reference构造。
- SONIC等公开全身控制项目。

### B. 机械臂模仿学习

- 数据采集和回放。
- Behavior Cloning。
- ACT或Diffusion Policy。
- LeRobot与公开机械臂环境。

### C. VLA

- 图像和语言条件。
- Action normalization与action chunk。
- 小规模LoRA微调。
- VLA高层输出与低层控制器接口。

## 10. 近期执行顺序

当前只关注接下来的五步：

```text
第17课：线性模型让不同状态输出不同action
  ↓
第18课：PyTorch网络模仿专家
  ↓
第19课：网络放回环境闭环运行
  ↓
第20课：移除专家标签，让网络通过reward探索
  ↓
第21课：用真实训练日志重新理解Value和Advantage
```

在第19课完成以前，不增加新的强化学习公式。

## 11. 每课固定交付

每节课都应包含：

1. 一个明确问题，不同时引入多个核心概念。
2. 一个可以直接运行的命令。
3. 一组具体输入和预期输出。
4. 曲线、表格或动画中的至少一种。
5. 自动化测试。
6. 一段“它和真实机器人链路有什么关系”的说明。
7. 学习进度记录。

若出现以下情况，应暂停推进并换一种解释方式：

- 无法用当前单杆例子解释新概念。
- 新术语超过三个且没有对应数据。
- 只能复述公式，无法指出程序中的变量。
- 不清楚某个量只在训练使用，还是部署也需要。

## 12. GPU与开源边界

### 训练时间预算

- 本地教学例程目标为秒级到数分钟，硬上限为10分钟。
- 预计超过10分钟时，先缩小数据、网络、环境数或训练步数。
- 若缩小后仍然过慢，使用短冒烟训练配合预生成曲线或公开checkpoint讲解完整流程。
- 长时间正式训练只有在明确需要比较最终性能时才单独安排，不作为理解概念的前提。
- 所有脚本记录实际训练耗时，避免把等待时间误认为学习内容。

本地完成：

- 第17～26课。
- NumPy、PyTorch小网络和Gymnasium。
- ONNX导出与小模型一致性测试。

租用GPU完成：

- Isaac Lab并行训练。
- 人形策略训练或公开checkpoint评估。
- 较大规模模仿学习或视觉模型。

所有公开产物继续遵守：

- 不复制公司内部源码、模型、配置、数据、日志和文档。
- 只使用公开资产或自己生成的数据。
- 记录第三方代码、模型和数据许可证。
- 发布模型前确认训练数据和资产允许再分发。
