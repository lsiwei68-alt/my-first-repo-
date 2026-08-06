# 第27课：并行采样与GPU准备

## 1. 现在是否需要租GPU

结论：

```text
本课不需要GPU
下一课开始部署Isaac Lab时再租
```

Pendulum只有一个刚体和一个关节，CPU几十秒就能训练完成。现在租高端显卡，大部分费用会浪费在安装、下载和理解命令上。

GPU真正有价值的阶段是：

```text
复杂机器人接触仿真
数百至数千个并行环境
人形机器人运动策略训练
相机Observation或大网络
```

Isaac Lab的核心优势就是把大量环境向量化，并进行端到端GPU训练。官方资料：

- [Isaac Lab Quickstart](https://isaac-sim.github.io/IsaacLab/main/source/setup/quickstart.html)
- [训练与调试指南](https://isaac-sim.github.io/IsaacLab/main/source/overview/reinforcement-learning/training_guide.html)
- [性能与显存基准](https://isaac-sim.github.io/IsaacLab/main/source/overview/reinforcement-learning/performance_benchmarks.html)

## 2. 并行环境的数据shape

Pendulum单个环境：

```text
Observation shape = (3,)
Action shape      = (1,)
```

4个并行环境：

```text
Observation batch shape = (4, 3)
Action batch shape      = (4, 1)
```

一次Actor前向推理不再处理一个状态，而是处理一批状态：

```text
4行Observation
→ 同一个Actor网络
→ 4行动作
```

如果有4096个环境：

```text
Observation = (4096, obs_dim)
Action      = (4096, action_dim)
```

矩阵运算规模变大，GPU才能发挥大量核心并行计算的优势。

## 3. num_envs仍然不改变Episode长度

Pendulum依然是：

```text
1个Episode = 200步
```

假设：

```text
num_envs = 4
n_steps = 1024
```

一次Rollout：

```text
每个环境经历5个完整Episode，再采集24步
总数据量 = 4 × 1024 = 4096条transition
```

增加环境数量改变的是同时采集多少条数据，不会把单个Episode从200步变成1024步。

## 4. CPU向量化不等于GPU并行

本课使用`SyncVectorEnv`。它提供批量接口，但内部仍然主要在CPU依次推进环境：

```text
批量接口：一次传入N个action
内部执行：CPU推进N个Pendulum
```

因此增加环境数不保证获得N倍速度。有时只是让代码接口变成批量形式。

Isaac Lab的物理状态、策略推理和训练张量可以留在GPU上，减少CPU与GPU之间的数据搬运，并并行推进大量环境。但环境数也不是越大越好：超过硬件和任务的饱和点后，会出现收益递减或显存不足。

## 5. 为什么训练使用headless

```text
训练：物理仿真 + Actor/Critic更新
观看：渲染画面 + 编码视频
```

渲染不会增加训练数据质量，却会消耗GPU时间和显存。因此常用流程是：

```text
大量并行环境 + headless训练
→ 保存checkpoint
→ 少量环境加载checkpoint
→ 开启渲染录制视频
```

这和第26课先训练、再单独生成GIF完全相同。

## 6. 租赁配置建议

根据当前官方完整Isaac Lab安装说明，入门服务器优先满足：

```text
NVIDIA GPU：至少16 GB显存
系统内存：至少32 GB
系统：Ubuntu 22.04 x86_64优先
磁盘：预留足够空间存放环境、资产、日志和checkpoint
驱动：选择镜像中已验证的NVIDIA生产驱动
```

课程起步可优先考虑24 GB显存档位，例如RTX 3090/4090或同级数据中心卡。暂时不需要多卡。涉及Isaac Sim、Python和PyTorch版本时必须整套匹配，不能只看到“预装Isaac Lab”就认为环境一定可用。

官方版本与要求会更新，实际租用前以选定Isaac Lab版本对应的安装页为准：[当前安装说明](https://isaac-sim.github.io/IsaacLab/develop/source/setup/installation/index.html)。

## 7. SSH凭据怎样提供

不要发送长期账户密码。推荐顺序：

```text
临时SSH密钥
→ 限时账号
→ 任务结束后删除公钥或销毁实例
```

第一次连接只执行只读检查：

```text
nvidia-smi
系统、CPU、内存和磁盘检查
Python和PyTorch CUDA检查
确认已有Isaac Lab版本
```

检查通过后，再决定是否安装依赖或开始训练。

## 8. 本地运行

CPU并行采样基准：

```bash
python -m lessons.lesson_27_parallel_gpu_readiness.parallel_sampling
```

只读硬件预检：

```bash
python -m lessons.lesson_27_parallel_gpu_readiness.gpu_preflight
```

生成：

```text
outputs/lesson_27_parallel_sampling.png
```

之后可以把同一个`gpu_preflight.py`放到租赁服务器运行。

## 9. 本课验收

1. 64个Pendulum环境的Observation shape是什么？
2. `num_envs=64`会不会把Episode长度改成64倍？
3. 为什么CPU的向量接口不一定带来线性加速？
4. 为什么训练时使用headless，验证时再录视频？
5. 租GPU后为什么先检查环境而不是直接安装？
