# 24 周具身机器人学习计划

## 目标

完成这条可解释、可训练、可部署的主线：

```text
机器人状态
  → Observation
  → Controller / Policy
  → Action 后处理
  → 仿真器关节命令
  → 新的机器人状态
```

最终独立完成一个公开项目：

> 在 Isaac Lab 中训练一个运动控制策略，导出模型，并在 MuJoCo 中完成 Sim2Sim 评估。

建议每周投入 8～12 小时。时间不足时延长周期，不跳过阶段验收。

## 第 1 阶段：控制与仿真基础（第 1～4 周）

### 要掌握

- 位置、速度、加速度、力矩
- 仿真时间步长与控制频率
- 开环和闭环
- PD 控制、限幅、阻尼、超调
- `qpos`、`qvel`、`ctrl`
- 弧度、关节顺序和坐标系

### 实践

- 第 1 周：单关节 PD 控制
- 第 2 周：给定关键点的关节轨迹插值
- 第 3 周：二连杆 FK 和 Jacobian
- 第 4 周：二连杆 IK 与末端圆轨迹

### 阶段验收

- 能解释 `Kp`、`Kd` 对响应的影响。
- 能说明控制周期为什么影响稳定性。
- 能画出目标角、实际角、速度和力矩曲线。
- 能独立写出 `state → controller → action → step` 循环。

推荐资料：

- [MuJoCo Python](https://mujoco.readthedocs.io/en/latest/python.html)
- [Underactuated Robotics](https://underactuated.csail.mit.edu/)

## 第 2 阶段：强化学习基础（第 5～8 周）

### 要掌握

- MDP、observation、action、reward、termination
- policy、value、return、advantage
- on-policy 与 off-policy
- Policy Gradient、Actor-Critic、PPO
- rollout、batch、epoch、随机种子和评估

### 实践

- 第 5 周：Gymnasium CartPole，读懂环境接口
- 第 6 周：实现 REINFORCE
- 第 7 周：实现最小 Actor-Critic
- 第 8 周：实现最小 PPO，并与成熟库结果比较

### 阶段验收

- 能画出一次 PPO 更新的数据流。
- 能解释策略损失、价值损失和熵奖励。
- 能区分训练回报和独立评估回报。
- 至少用 3 个随机种子报告均值和方差。

推荐资料：

- [Spinning Up: RL Introduction](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html)
- [Berkeley CS285](https://rail.eecs.berkeley.edu/deeprlcourse/)
- [Gymnasium](https://gymnasium.farama.org/)

## 第 3 阶段：Isaac Lab（第 9～12 周）

### 要掌握

- Articulation、scene、environment
- Direct 与 Manager-based 环境
- GPU 并行环境
- observation、reward、action、event、termination 配置
- headless 训练、checkpoint、TensorBoard、视频评估

### 实践

- 第 9 周：运行 CartPole，定位完整环境定义
- 第 10 周：修改 observation 和 reward，做一次对照实验
- 第 11 周：运行四足速度跟踪
- 第 12 周：加入摩擦随机化或外力扰动

### 阶段验收

- 小环境数完成冒烟测试，再扩大并行环境数。
- 能解释每一个 reward term 的目的和副作用。
- 训练配置、日志、checkpoint、评估脚本能够对应。
- 有至少一项单变量消融实验。

推荐资料：

- [Isaac Lab Tutorials](https://isaac-sim.github.io/IsaacLab/main/source/tutorials/index.html)
- [Isaac Lab RL](https://isaac-sim.github.io/IsaacLab/main/source/overview/reinforcement-learning/index.html)

## 第 4 阶段：人形运动控制（第 13～16 周）

### 要掌握

- velocity tracking 与 motion tracking 的区别
- reference motion、proprioception、history
- normalized action、action scale、default joint position
- 接触、平衡、动作平滑、能耗等 reward
- motion retargeting 的目的

### 实践

- 第 13 周：运行公开 G1/人形 checkpoint
- 第 14 周：追踪 `reference → observation → action → q_target`
- 第 15 周：加入 observation 噪声和控制延迟
- 第 16 周：用少量公开动作做小规模训练或微调

### 阶段验收

- 能写出策略所有输入输出的 shape、单位和坐标系。
- 能区分模型输出、关节目标角和底层电机命令。
- 能解释策略在延迟、噪声或关节映射错误时为何失败。

推荐资料：

- [GR00T Whole-Body Control / SONIC](https://nvlabs.github.io/GR00T-WholeBodyControl/)

## 第 5 阶段：模型导出与 Sim2Sim（第 17～20 周）

### 要掌握

- PyTorch `eval` 与推理
- observation normalization
- ONNX 输入输出签名
- 关节顺序映射
- 仿真时间步长与 policy decimation
- Isaac Lab 和 MuJoCo 参数差异

### 实践

- 第 17 周：导出并检查 ONNX
- 第 18 周：写独立 Python 推理程序
- 第 19 周：在 MuJoCo 重建 observation/action 链路
- 第 20 周：比较 Isaac Lab 与 MuJoCo 的轨迹和稳定性

### 阶段验收

- ONNX与PyTorch相同输入下输出误差在合理范围内。
- 推理程序不依赖训练环境内部对象。
- Sim2Sim失败时能从顺序、单位、频率、PD和物理参数逐项排查。

## 第 6 阶段：选修方向与结题（第 21～24 周）

三选一：

### A. 人形控制

- 更复杂的 motion tracking
- domain randomization
- 扰动恢复
- VR 三点遥操作

### B. 机械臂模仿学习

- 数据采集和回放
- Behavior Cloning
- ACT / Diffusion Policy
- Isaac Lab Mimic 或 LeRobot

### C. VLA

- 图像和语言条件
- action normalization / action chunk
- 小规模 LoRA 微调
- VLA高层动作与低层控制器的接口

### 结题交付

- 可复现代码和固定依赖
- 架构图
- observation/action 表
- 三个随机种子的评估
- 至少一项消融
- 成功与失败视频
- 技术报告
- 数据、模型和代码许可证说明

## GPU 使用原则

本地优先完成：

- Python、NumPy、PyTorch小模型
- Gymnasium、MuJoCo
- 控制算法、测试、数据分析

租用GPU完成：

- Isaac Lab并行训练
- 人形策略训练
- 视觉策略或VLA微调

云端工作流：

```text
本地编写和测试
  → 云端少量环境冒烟测试
  → headless 正式训练
  → 下载日志、配置、checkpoint和视频
  → 关闭实例
```

## 开源边界

- 只使用公开代码、论文、数据和机器人资产。
- 不复制公司内部源码、配置、模型、数据、日志、文档和命名。
- 记录第三方项目的许可证和引用。
- 发布数据或模型前再次确认其再分发许可。
- 为本仓库选择开源许可证之前，先确认代码所有权和GitHub账号信息。

