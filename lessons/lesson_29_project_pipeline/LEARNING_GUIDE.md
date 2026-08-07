# 三个Isaac Lab项目的读码地图

先看视频和曲线，再读配置，不需要从Isaac Sim底层源码开始。三个项目共用同一条闭环：

```text
4096个环境产生observation
  → Actor为每个环境输出action
  → action经过关节目标接口交给执行器
  → 物理仿真推进
  → reward和下一帧observation
  → 24或96步组成一次rollout，再做PPO更新
```

本轮使用的官方源码快照位于：

```text
outputs/lesson_29_31_remote_runs/source_materials/
```

## 第一遍：只建立输入、输出和目标

### G1与Go2混合地形

先读：

```text
.../locomotion/velocity/config/g1/rough_env_cfg.py
.../locomotion/velocity/config/go2/rough_env_cfg.py
.../locomotion/velocity/config/*/agents/rsl_rl_ppo_cfg.py
.../isaaclab/terrains/config/rough.py
```

- observation描述机器人当前姿态、速度、上一动作、速度指令和脚下高度扫描。本轮运行时实际shape为G1 `310`维、Go2 `235`维；大量维度来自高度扫描点。
- action是各关节的归一化位置目标偏移，不是电机力矩；G1为`37`维，Go2为`12`维。
- reward同时鼓励速度跟踪和存活，并抑制摔倒、打滑、过大力矩、加速度及动作突变。
- 每次PPO更新采集`4096 × 24 = 98,304`条transition。
- G1与Go2使用相同训练框架，但机器人关节数、支撑多边形、动作缩放和具体奖励权重不同。

不要只比较最终reward的绝对值：两项任务的奖励定义与权重并不完全相同。优先比较存活长度、速度误差、terrain level和视频现象。

### Franka抓方块

先读：

```text
.../manipulation/lift/lift_env_cfg.py
.../manipulation/lift/config/franka/joint_pos_env_cfg.py
.../manipulation/lift/mdp/rewards.py
```

策略观察关节位置与速度、方块位置、目标位置和上一动作。输出7个机械臂关节位置偏移，加1个夹爪开/合动作。

奖励按阶段塑形：

1. 末端靠近方块，权重1。
2. 方块离桌超过4 cm，权重15。
3. 已抬起时接近目标，粗粒度权重16、精细权重5。
4. 动作变化和关节速度受到小惩罚，后期逐渐加强。

所以策略不需要偶然完成整次抓取才得到信息；靠近、抬起、移动到目标都提供连续学习信号。

### Franka开抽屉

先读：

```text
.../manipulation/cabinet/cabinet_env_cfg.py
.../manipulation/cabinet/config/franka/joint_pos_env_cfg.py
.../manipulation/cabinet/mdp/rewards.py
```

策略观察机器人关节状态、抽屉关节状态、末端到把手的相对关系和上一动作；仍输出7个关节位置偏移及夹爪开/合。

奖励明确分成三段：靠近并对齐把手、让两指包围并抓住把手、增加抽屉关节位移。这个任务比抓自由方块多了一项持续接触约束：末端不仅要到达，还要保持合适方向和抓持关系，再沿抽屉的单自由度方向施力。

## 第二遍：沿一条数据追踪

选定一个任务，只回答下面五个问题：

1. `ObservationsCfg`把哪些张量拼成网络输入？
2. `ActionsCfg`如何把`[-1, 1]`附近的网络输出缩放成关节目标？
3. 每推进一次policy，物理引擎实际走几小步（`decimation`）？
4. `RewardsCfg`中的每一项是在鼓励还是惩罚什么？
5. `rsl_rl_ppo_cfg.py`一次更新收集多少条transition，又重复训练几个epoch？

答完后再打开`train.py`。它主要负责解析参数、创建环境与runner、调用`runner.learn()`；真正决定任务含义的是上面的配置，而不是训练入口本身。

## 第三遍：用成果验证源码

- 对照早期和最终视频：动作是否由随机抖动变成有目的的闭环行为。
- 对照训练曲线：视频改善前，哪个子奖励或误差先发生变化。
- 对比G1和Go2：不要只问谁reward高，要问相同地形上谁更易存活、谁更快恢复、动作有什么形态差异。
- 对比抓取和抽屉：观察“到达目标点”为什么不足以解决接触操作。

这三遍完成后，再尝试改变一个变量，例如地形台阶高度、方块初始范围或奖励权重，并用同一评估seed做对照实验。
