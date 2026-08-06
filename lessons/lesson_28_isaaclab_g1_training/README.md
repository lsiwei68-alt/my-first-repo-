# 第28课：Isaac Lab G1人形机器人速度策略训练

## 本课正在运行的实验

```text
任务：Isaac-Velocity-Flat-G1-v0
算法：RSL-RL PPO
并行环境：4096
每环境Rollout：24步
每次PPO更新：4096 × 24 = 98,304条transition
最大迭代：1500
仿真设备：RTX 4090 cuda:0
训练方式：headless
```

远端工作目录：

```text
/root/gpufree-data/lesson_28_g1_flat
├── train.log
└── logs/rsl_rl/g1_flat/<run>/
    ├── model_0.pt
    ├── model_50.pt
    ├── ...
    ├── model_1499.pt
    ├── params/
    └── events.out.tfevents...
```

## 先看完整数据流

```text
4096个G1当前状态
    ↓ 拼成Observation batch
(4096, 123)
    ↓ 同一个Actor并行推理
(4096, 37) Action
    ↓ ActionManager转成37个关节目标
    ↓ 每个策略步包含4个物理步
4096个环境同时前进一步
    ↓
Reward、terminated、next observation
    ↓ 每环境连续采集24步
98,304条transition
    ↓
计算Return和Advantage
    ↓
PPO更新Actor与Critic
```

## Observation：123维

本次启动日志给出的真实组成：

| 字段 | 维数 | 含义 |
|---|---:|---|
| base_lin_vel | 3 | 基座线速度 |
| base_ang_vel | 3 | 基座角速度 |
| projected_gravity | 3 | 重力在机身坐标系中的方向 |
| velocity_commands | 3 | 目标前进、横移和转向速度 |
| joint_pos | 37 | 37个关节相对默认姿态的位置 |
| joint_vel | 37 | 37个关节速度 |
| actions | 37 | 上一周期动作 |
| 合计 | 123 | Actor输入 |

为什么加入上一周期Action：策略需要知道自己刚刚发出了什么命令，才能更容易产生平滑、连续的下一步动作。

## Action：37维

```text
Actor输出：(4096, 37)
```

这里的Action不是电机力矩，而是经过缩放后加到默认姿态上的关节位置目标：

```text
关节目标 = 默认关节角 + action_scale × Actor输出
```

仿真中的关节执行器再根据位置误差和关节速度产生力矩。这与实际机器人常见的链路对应：

```text
RL策略输出关节位置目标
→ 底层PD Controller
→ 关节力矩
→ 机器人运动
```

## 控制频率

启动日志：

```text
physics dt = 0.005 s → 200 Hz
policy dt  = 0.020 s → 50 Hz
decimation = 4
```

Actor每20 ms输出一次新关节目标；这个目标在4个物理步内保持不变。

## Reward：不是只有“向前走”

本任务有16项Reward：

### 主要正奖励

```text
track_lin_vel_xy_exp：跟踪目标平面线速度
track_ang_vel_z_exp：跟踪目标转向角速度
feet_air_time：形成合理的双足迈步腾空时间
```

### 稳定和安全惩罚

```text
lin_vel_z_l2：减少上下弹跳
ang_vel_xy_l2：减少横滚和俯仰摆动
flat_orientation_l2：保持躯干竖直
termination_penalty：躯干触地时大惩罚
dof_pos_limits：避免撞关节限位
```

### 动作质量惩罚

```text
dof_torques_l2：减少髋和膝力矩
dof_acc_l2：减少关节加速度
action_rate_l2：减少相邻周期动作突变
feet_slide：减少脚接触地面时打滑
joint_deviation_*：约束手臂、手指、躯干和髋部姿态
```

策略真正优化的是这些目标的加权和，而不是代码中存在一个手写“走路动作”。

## Actor和Critic

```text
Actor：123 → 256 → 128 → 128 → 37维动作分布
Critic：123 → 256 → 128 → 128 → 1维Value
激活函数：ELU
```

PPO配置：

```text
gamma = 0.99
lambda = 0.95
clip = 0.2
learning rate = 1e-3，自适应调节
每批训练5个epoch
4个mini-batch
保存间隔50次迭代
```

## 为什么训练时看不到机器人

训练阶段同时运行4096个G1。如果渲染画面，会把大量GPU资源消耗在显示而不是物理和训练上。因此：

```text
训练：4096环境，headless，不录视频
评估：少量环境，加载checkpoint，开启camera并录MP4
```

训练结束后保留：

```text
早期checkpoint视频：观察策略摔倒
最终checkpoint视频：观察稳定站立和速度跟踪
TensorBoard训练曲线
所有定期checkpoint
完整训练日志
```

训练完成并拉回`train.log`后，生成学习曲线和CSV：

```bash
python -m lessons.lesson_28_isaaclab_g1_training.analyze_training \
  outputs/lesson_28_g1_remote_run/train.log
```

生成：

```text
outputs/lesson_28_g1_training.png
outputs/lesson_28_g1_training.csv
```

## 本次实际训练结果

2026-08-06在单张RTX 4090上完成了官方G1平地速度任务的1500次PPO迭代：

```text
并行环境：4096
每次更新：4096 × 24 = 98,304 transitions
总采样量：147,456,000 transitions
总耗时：24分51秒
平均吞吐：约99,000 transitions/s
Mean reward：-0.71 → 28.10
Mean episode length：13.41 → 1000步（20秒上限）
训练显存：约4.96 GB
```

三个视频使用相同的评估任务和seed 42，只替换checkpoint：

```text
iter 0：尚未学会平衡，反复倒地并触发重置
iter 300：已能保持20秒并执行速度命令
iter 1499：稳定保持20秒，动作和速度跟踪进一步改善
```

本地结果保存在`outputs/`（该目录被Git忽略）：

```text
lesson_28_g1_comparison.mp4：早期/中期/最终三画面同步对比
lesson_28_g1_early.mp4：iter 0
lesson_28_g1_mid.mp4：iter 300
lesson_28_g1_final.mp4：iter 1499
lesson_28_g1_final_close.mp4：最终模型近景版
lesson_28_g1_training.png：训练曲线
lesson_28_g1_training.csv：逐迭代数据
lesson_28_g1_remote_run/：完整日志、TensorBoard、checkpoint和导出模型
```

## upstream_snapshot目录

该目录保存本次服务器上Isaac Lab 2.2.1的相关官方源码快照，仅用于对照学习：

```text
g1/__init__.py：Gymnasium任务注册
g1/flat_env_cfg.py：平地任务差异
g1/rough_env_cfg.py：G1机器人、Reward和终止条件
g1/agents/rsl_rl_ppo_cfg.py：PPO网络与超参数
velocity_env_cfg.py：通用速度任务Observation、Action和Reward
unitree.py：G1机器人资产与执行器配置
train.py：RSL-RL训练入口
play.py：加载checkpoint、评估与录制视频
```

阅读顺序：

```text
任务注册
→ flat_env_cfg
→ rough_env_cfg
→ velocity_env_cfg
→ unitree资产/执行器
→ PPO配置
→ train.py / play.py
```
