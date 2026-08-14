# Embodied Robotics Learning Lab

这是一个从机器人基础控制出发，逐步学习强化学习、人形运动控制和具身智能的公开学习仓库。

现阶段不依赖真实机器人，也不依赖公司内部代码或数据。所有练习都应基于公开资料、公开资产和自己的实现。

## 从这里开始

1. 阅读 [24 周学习计划](docs/learning-plan.md)。
2. 阅读 [第 16 课之后的实践学习路线](docs/learning-plan-after-lesson-16.md)。
3. 复习 [第 1 课：单关节 PD 控制](lessons/lesson_01_pd_control/README.md)。
4. 复习 [第 2 课：轨迹生成与跟踪](lessons/lesson_02_trajectory_control/README.md)。
5. 复习 [第 3 课：二维二连杆正运动学](lessons/lesson_03_forward_kinematics/README.md)。
6. 复习 [第 4 课：解析IK与最近解](lessons/lesson_04_inverse_kinematics/README.md)。
7. 复习 [第 5 课：关节限位与IK可行性](lessons/lesson_05_joint_limits/README.md)。
8. 复习 [第 6 课：旋转矩阵与齐次变换](lessons/lesson_06_rotation_matrices/README.md)。
9. 复习 [第 7 课：Jacobian正向速度映射](lessons/lesson_07_jacobian/README.md)。
10. 复习 [第 8 课：Jacobian逆与速度IK](lessons/lesson_08_velocity_ik/README.md)。
11. 复习 [第 9 课：Jacobian奇异点](lessons/lesson_09_singularity/README.md)。
12. 复习 [第 10 课：阻尼最小二乘速度IK](lessons/lesson_10_damped_least_squares/README.md)。
13. 复习 [第 11 课：单关节动力学与重力补偿](lessons/lesson_11_gravity_compensation/README.md)。
14. 复习 [第 12 课：第一个Gymnasium机器人环境](lessons/lesson_12_gymnasium_env/README.md)。
15. 复习 [第 13 课：MDP、轨迹与折扣回报](lessons/lesson_13_mdp_return/README.md)。
16. 将 [第 14 课：Value、Q-value与Advantage](lessons/lesson_14_value_advantage/README.md) 作为稍后复习材料。
17. 复习 [第 15 课：两个动作的可视化策略训练](lessons/lesson_15_two_action_training/README.md)。
18. 复习 [第 16 课：连续动作分布训练](lessons/lesson_16_continuous_action/README.md)。
19. 复习 [第 17 课：Observation到Action的线性模型](lessons/lesson_17_linear_policy/README.md)。
20. 复习 [第 18 课：PyTorch神经网络模仿专家](lessons/lesson_18_neural_imitation/README.md)。
21. 复习 [第 19 课：Checkpoint推理与闭环评估](lessons/lesson_19_inference_evaluation/README.md)。
22. 复习 [第 20 课：策略自己探索并保存Rollout](lessons/lesson_20_policy_exploration/README.md)。
23. 复习 [第 21 课：用真实Rollout理解Return、Value和Advantage](lessons/lesson_21_rollout_value_advantage/README.md)。
24. 复习 [第 22 课：最小Actor-Critic训练](lessons/lesson_22_actor_critic/README.md)。
25. 复习 [第 23 课：PPO为什么限制策略更新](lessons/lesson_23_ppo_clipping/README.md)。
26. 复习 [第 24 课：完整最小PPO训练](lessons/lesson_24_minimal_ppo/README.md)。
27. 复习 [第 25 课：标准Pendulum-v1与Stable-Baselines3](lessons/lesson_25_standard_pendulum/README.md)。
28. 复习 [第 26 课：多随机种子与可靠评估](lessons/lesson_26_multi_seed_evaluation/README.md)。
29. 复习 [第 27 课：并行采样与GPU准备](lessons/lesson_27_parallel_gpu_readiness/README.md)。
30. 开始 [第 28 课：Isaac Lab G1人形机器人训练](lessons/lesson_28_isaaclab_g1_training/README.md)。
31. 完成 [第 29—32 课：混合地形、机械臂操作与高速跑](lessons/lesson_29_project_pipeline/README.md)。
32. 在 [学习进度](docs/progress.md) 中记录实验结论。

训练录像、曲线和最终策略保存在
[精选学习成果](learning_artifacts/README.md)。其中的大二进制由 Git LFS 管理；
换电脑后运行 `git lfs pull` 即可下载。

运行第一课：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python lessons/lesson_01_pd_control/pd_control.py
python -m lessons.lesson_01_pd_control.compare_pd
python -m unittest discover -s tests -v
```

预期看到关节从 `0 rad` 收敛到接近 `1 rad`，在 `outputs/` 下生成
单次响应图和PD参数对比图，以及全部测试通过。

运行第二课：

```bash
python -m lessons.lesson_02_trajectory_control.trajectory_control
```

它会比较阶跃、匀速直线和三次平滑轨迹。

运行第三课：

```bash
python -m lessons.lesson_03_forward_kinematics.forward_kinematics
```

它会计算并画出二连杆姿态和完整可达工作空间。

运行第四课：

```bash
python -m lessons.lesson_04_inverse_kinematics.inverse_kinematics
```

它会计算同一末端目标的两个IK解，并根据当前关节角选择最近解。

运行第五课：

```bash
python -m lessons.lesson_05_joint_limits.joint_limits
```

它会先根据关节限位过滤IK解，再从剩余可行解中选择最近解。

运行第六课：

```bash
python -m lessons.lesson_06_rotation_matrices.rotation_matrices
```

它会可视化主动旋转、坐标系变换和二连杆齐次变换链。

运行第七课：

```bash
python -m lessons.lesson_07_jacobian.jacobian
```

它会从FK求导，并可视化每个关节速度对末端速度的贡献。

运行第八课：

```bash
python -m lessons.lesson_08_velocity_ik.velocity_ik
```

它会把期望末端速度反解成关节速度，并逐周期跟踪笛卡尔直线。

运行第九课：

```bash
python -m lessons.lesson_09_singularity.singularity
```

它会用速度椭圆、奇异值和条件数展示伸直姿态如何丢失运动方向。

运行第十课：

```bash
python -m lessons.lesson_10_damped_least_squares.damped_least_squares
```

它会比较伪逆与DLS在奇异点附近的关节速度、末端残差和奇异方向增益。

运行第十一课：

```bash
python -m lessons.lesson_11_gravity_compensation.gravity_compensation
```

它会比较单关节摆在纯PD和PD加重力补偿下的角度、误差与力矩。

运行第十二课：

```bash
python -m lessons.lesson_12_gymnasium_env.pendulum_env
```

它会运行零动作、随机动作和手写PD策略，展示强化学习环境的完整交互循环。

运行第十三课：

```bash
python -m lessons.lesson_13_mdp_return.mdp_return
```

它会比较单步reward与整段return，展示折扣因子如何改变策略对未来奖励的重视程度。

运行第十四课：

```bash
python -m lessons.lesson_14_value_advantage.value_advantage
```

它会从同一状态测试不同第一步动作，具体计算Q、V和Advantage。

运行第十五课：

```bash
python -m lessons.lesson_15_two_action_training.two_action_training
```

它会让一个只有两个动作的策略从50%概率开始训练，并生成概率变化曲线和动画。

运行第十六课：

```bash
python -m lessons.lesson_16_continuous_action.continuous_action
```

它会训练一个连续动作分布的中心，并展示探索样本如何逐渐移向高分力矩。

运行第十七课：

```bash
python -m lessons.lesson_17_linear_policy.linear_policy
```

它会用位置误差和速度训练一个三参数线性策略，再放回单杆环境闭环运行。

运行第十八课：

```bash
python -m lessons.lesson_18_neural_imitation.neural_imitation
```

它会在CPU上用小型PyTorch网络模仿专家，并比较线性模型、神经网络和专家的闭环轨迹。

运行第十九课：

```bash
python -m lessons.lesson_19_inference_evaluation.inference_evaluation
```

它会加载第十八课checkpoint，测量单次推理，并比较训练范围内、插值和范围外的闭环表现。

运行第二十课：

```bash
python -m lessons.lesson_20_policy_exploration.policy_exploration
```

它会让未训练策略从连续动作分布中探索，保存完整rollout，并对比训练时随机动作和评估时均值动作。

运行第二十一课：

```bash
python -m lessons.lesson_21_rollout_value_advantage.rollout_value_advantage
```

它会读取第二十课的真实rollout，从后向前计算Return，再训练一个小Value网络预测通常成绩并得到Advantage。

运行第二十二课：

```bash
python -m lessons.lesson_22_actor_critic.actor_critic
```

它会交替收集rollout、训练Critic并用Advantage更新Actor，展示策略从零均值动作逐渐学会到达目标。

运行第二十三课：

```bash
python -m lessons.lesson_23_ppo_clipping.ppo_clipping
```

它会用第22课的真实动作样本计算新旧策略概率比，并画出正负Advantage下PPO clipping的限制效果。

运行第二十四课：

```bash
python -m lessons.lesson_24_minimal_ppo.minimal_ppo
```

它会运行完整PPO循环：固定old log probability与Advantage，在同一批Rollout上执行4个mini-batch epoch，再重新采样。

运行第二十五课：

```bash
python -m lessons.lesson_25_standard_pendulum.standard_pendulum
```

它会逐项检查Gymnasium官方`Pendulum-v1`接口，并用Stable-Baselines3的PPO完成短训练和独立评估。

运行第二十六课：

```bash
python -m lessons.lesson_26_multi_seed_evaluation.multi_seed
```

它会使用3个训练seed重复同一PPO实验，并始终在同一组10个评估seed上比较最终策略。

运行第二十七课：

```bash
python -m lessons.lesson_27_parallel_gpu_readiness.parallel_sampling
python -m lessons.lesson_27_parallel_gpu_readiness.gpu_preflight
```

它会测量CPU向量环境的批量shape和采样吞吐，并生成租赁GPU服务器前的只读硬件检查结果。

第二十八课使用远端RTX 4090运行Isaac Lab 2.2.1的G1人形机器人速度策略。训练命令、真实Observation/Action/Reward、官方源码快照和结果说明见课程讲义。

第二十九至三十二课完成G1/Go2混合地形、Franka抓取/抽屉和Go2高速跑。课程保留了并发性能反例、奖励过稀失败实验、reward hacking、强制楼梯评估、训练曲线和17段原始录像。

## 仓库结构

```text
.
├── docs/
│   ├── learning-plan.md       # 24 周路线和阶段验收标准
│   ├── learning-plan-after-lesson-16.md # 第16课后的实践主线
│   └── progress.md            # 学习日志与实验记录
├── lessons/
│   ├── lesson_01_pd_control/          # 第一课：闭环、PD、控制周期
│   ├── lesson_02_trajectory_control/  # 第二课：轨迹生成与跟踪
│   ├── lesson_03_forward_kinematics/  # 第三课：二维二连杆FK
│   ├── lesson_04_inverse_kinematics/  # 第四课：解析IK与最近解
│   ├── lesson_05_joint_limits/        # 第五课：关节限位与IK可行性
│   ├── lesson_06_rotation_matrices/   # 第六课：旋转矩阵与齐次变换
│   ├── lesson_07_jacobian/            # 第七课：Jacobian正向速度映射
│   ├── lesson_08_velocity_ik/         # 第八课：Jacobian逆与速度IK
│   ├── lesson_09_singularity/         # 第九课：Jacobian奇异点
│   ├── lesson_10_damped_least_squares/ # 第十课：阻尼最小二乘速度IK
│   ├── lesson_11_gravity_compensation/ # 第十一课：动力学与重力补偿
│   ├── lesson_12_gymnasium_env/        # 第十二课：Gymnasium环境接口
│   ├── lesson_13_mdp_return/           # 第十三课：MDP与折扣回报
│   ├── lesson_14_value_advantage/      # 第十四课：Value与Advantage（稍后复习）
│   ├── lesson_15_two_action_training/  # 第十五课：两动作策略训练
│   ├── lesson_16_continuous_action/    # 第十六课：连续动作分布
│   ├── lesson_17_linear_policy/        # 第十七课：线性策略
│   ├── lesson_18_neural_imitation/     # 第十八课：神经网络模仿专家
│   ├── lesson_19_inference_evaluation/ # 第十九课：推理与闭环评估
│   ├── lesson_20_policy_exploration/   # 第二十课：策略探索与Rollout
│   ├── lesson_21_rollout_value_advantage/ # 第二十一课：Return、Value与Advantage
│   ├── lesson_22_actor_critic/         # 第二十二课：最小Actor-Critic
│   ├── lesson_23_ppo_clipping/         # 第二十三课：PPO clipping
│   ├── lesson_24_minimal_ppo/          # 第二十四课：完整最小PPO
│   ├── lesson_25_standard_pendulum/    # 第二十五课：标准环境与成熟PPO库
│   ├── lesson_26_multi_seed_evaluation/ # 第二十六课：多seed可靠评估
│   ├── lesson_27_parallel_gpu_readiness/ # 第二十七课：并行采样与GPU准备
│   ├── lesson_28_isaaclab_g1_training/   # 第二十八课：远端G1人形训练
│   └── lesson_29_project_pipeline/       # 第二十九至三十二课：地形、操作与高速跑
├── tests/                     # 可重复验证
├── guess.py                   # 原有 Git/GitHub 练习，保留
└── requirements.txt
```

## 学习原则

- 先理解闭环，再训练神经网络。
- 每个项目都明确 observation、action、控制频率和评价指标。
- 每次实验只改变少数变量，并保存配置、随机种子和结果。
- 不只展示成功视频，也记录失败现象和原因。
- 不复制或改写公司内部源码、配置、模型、数据、日志或文档。

## 后续主题

```text
PD 与轨迹控制
  → FK / IK / Jacobian
  → Gymnasium 与最小 PPO
  → Isaac Lab 并行训练
  → G1 Motion Tracking
  → ONNX 与 Isaac Lab → MuJoCo Sim2Sim
  → 模仿学习或 VLA
```
