# 第29—31课：成果驱动的Isaac Lab项目流水线

这一阶段先完成并录像，再从结果反推Observation、Action、Reward和Curriculum。

上一阶段`outputs/lesson_28_g1_remote_run/artifacts/final/videos/play`来自`Isaac-Velocity-Flat-G1-v0`，所以画面只有平地。任务名称中的`Flat`和`Rough`描述环境地形；训练好的策略不会改变环境，也不会在Flat任务里生成楼梯。

## 项目顺序

| 项目 | 官方任务 | 训练规模 | 主要学习点 |
|---|---|---:|---|
| G1混合地形 | `Isaac-Velocity-Rough-G1-v0` | 4096环境，1500次迭代 | 高度扫描、地形课程、双足越障 |
| Go2混合地形 | `Isaac-Velocity-Rough-Unitree-Go2-v0` | 4096环境，1000次迭代 | 四足步态、形态差异、样本效率 |
| Franka抓方块 | `Isaac-Lift-Cube-Franka-v0` | 4096环境，1000次迭代 | 到达、抓取、抬升、阶段奖励 |
| Franka开抽屉 | `Isaac-Open-Drawer-Franka-v0` | 4096环境，400次迭代 | 接触操作、把手对齐、拉开关节 |
| Go2平地高速跑 | `Isaac-Velocity-Flat-Unitree-Go2-v0` | 4096环境，600次迭代 | 1.5—3.0 m/s速度指令、快步态与普通行走对比 |

## 为什么没有同时训练三个任务

在同一张RTX 4090上实测G1和Go2两个Isaac Sim进程并发：

```text
G1 Rough：约31k transitions/s
Go2 Rough：约24k transitions/s
合计：约55k transitions/s
显存：约13.2 GB
GPU利用率：约96%
```

单独运行G1 Rough约为77k—80k transitions/s。并发虽然让GPU利用率数字更高，但有效总吞吐下降，完成所有项目反而更慢。因此采用单GPU顺序训练，每项内部使用4096个GPU并行环境。

G1 Rough官方配置为3000次迭代。本轮为了在租赁时间内比较三类机器人，将它截到`model_1500.pt`：仍包含147,456,000条transition，曲线已经进入中高难度地形；checkpoint可在以后继续训练到3000次。

Go2和Franka抓取同样采用可恢复的`model_1000.pt`作为本轮终点。这个取舍优先保证三个项目都有训练曲线、模型和可视化成果，不把租赁时长全部耗在单个任务的尾段收敛上。

## 每项必须保留的素材

```text
完整train.log
TensorBoard事件文件
环境与Agent配置
定期checkpoint
早期、中期、最终评估视频
训练曲线PNG和逐迭代CSV
最终ONNX/JIT导出模型（任务支持时）
```

## 观看结果时先回答的问题

### G1混合地形

1. 机器人在低台阶和高台阶上采用的抬脚高度是否相同？
2. 下楼梯时躯干姿态与平地行走有什么区别？
3. Curriculum中的平均地形等级怎样随训练上升？

官方`ROUGH_TERRAINS_CFG`生成10行×20列、每块8 m×8 m的地形：

| 地形 | 比例 | 难度范围 |
|---|---:|---|
| 上楼梯 | 20% | 台阶高0.05—0.23 m，宽0.30 m |
| 下楼梯 | 20% | 台阶高0.05—0.23 m，宽0.30 m |
| 随机方格障碍 | 20% | 高0.05—0.20 m |
| 随机粗糙地面 | 20% | 高度噪声0.02—0.10 m |
| 上坡 | 10% | 坡度0—0.4 |
| 下坡 | 10% | 坡度0—0.4 |

因此本项目有40%的地形是楼梯，不是偶尔随机出现一小块台阶。地形行数还承担课程等级：策略表现改善后，环境把机器人移动到更高难度行。

### Go2混合地形

1. 四足机器人为什么比双足机器人更容易保持支撑？
2. G1和Go2在相同24步Rollout下，Episode length提升速度是否相同？
3. 高度扫描对两种机器人分别起什么作用？

### Franka抓取与开抽屉

1. 机械臂首先学会的是靠近、闭合夹爪，还是抬升？
2. 只奖励最终成功会不会太稀疏？
3. 抓取方块与抓住抽屉把手的接触约束有什么不同？

## 远端顺序训练

`remote_train_pipeline.sh`等待已经启动的G1训练结束，然后依次运行Go2、Franka抓方块和Franka开抽屉。每个任务使用独立工作目录，避免日志和checkpoint混在一起。

`remote_extended_pipeline.sh`在上述流水线完成后追加Go2平地高速跑。它关闭站立、横移和转向指令，只随机采样0.5—2.5 m/s前进速度；速度跟踪奖励使用更宽的`std=1.0`并提高权重，最终用固定2.0 m/s录像。这是为了得到视觉上明确的跑步任务，不把普通低速行走视频误称为跑步。

第一版直接从随机策略训练1.5—3.0 m/s，并沿用官方`std=0.5`指数奖励。到第355次时episode已满1000步，但速度平方误差仍约4.5：初始误差太大使奖励接近饱和的零，策略只学会站稳。失败实验保存在`project_32_go2_fast_flat`，用来说明reward需要给学习过程提供渐进信号；修正版保存在`project_32_go2_fast_flat_v2`。

## 本轮实际结果

| 任务 | 日志起点 → 终点 | 主要现象 |
|---|---|---|
| G1 Rough | reward `-0.53 → 15.22`；episode `13 → 983` | 先学会存活，再把terrain level提升到约6，最后继续降低速度误差 |
| Go2 Rough | reward `-0.50 → 20.55`；episode `12 → 956` | terrain level升到约5.4，最终速度误差约0.4 |
| Franka Lift | reward `0.70 → 63.78`；episode `21 → 250` | 约600次更新后抬升奖励快速增长；课程惩罚加强时出现一次明显reward下跳 |
| Franka Drawer | reward `1.71 → 96.04`；episode `90 → 480` | 抽屉能打开，但`grasp_handle`几乎为0，策略主要利用接触勾/推 |
| Go2 Fast v1 | reward `-0.55 → 13.76`；速度误差约4.5 | 只学会不摔，没有学会高速跟踪，作为失败对照保留 |
| Go2 Fast v2 | reward `-0.44 → 67.42`；速度误差约`3.0 → 0.20` | 放宽奖励作用范围后快速学会0.5—2.5 m/s速度跟踪 |

不要把G1和Go2的reward绝对值直接比较：两者奖励项和权重不同。可比较的证据是episode length、速度误差、terrain level以及固定条件视频。

### 楼梯结果

- Go2在难度0.6的强制楼梯上完成上楼并继续前进。
- G1在难度0.6的录像中没有完成可确认的爬楼；这段失败保留。
- G1在难度0.3、初始yaw和heading都对准楼梯后完成低台阶上楼。按0.05—0.23 m线性难度范围估算，该台阶约0.10 m；Go2难度0.6约0.16 m。
- 第一次G1低难度补录仍从楼梯旁走开，说明只固定地形、不固定评估朝向，并不能证明策略爬过楼梯。

### 抽屉任务的reward hacking

源码中的`open_drawer_bonus`直接按抽屉关节位置给分；两指位于把手上下时奖励翻倍，但它不要求夹爪闭合。`grasp_handle`只有末端离把手小于3 cm且夹爪闭合才为正。本轮策略的开度奖励约5.4，而抓持奖励约0，因此应描述为“打开抽屉”，不能描述成“规范抓住把手后拉开”。

## 本地产物

所有大文件保存在Git忽略的目录：

```text
outputs/lesson_29_31_remote_runs/
├── project_29_g1_rough/              # 完整日志、配置、checkpoint和6类录像
├── project_30_go2_rough/
├── project_31_franka_lift/
├── project_31_franka_drawer/
├── project_32_go2_fast_flat/         # v1失败对照
├── project_32_go2_fast_flat_v2/      # v2成功实验
├── source_materials/                 # 本轮Isaac Lab官方核心源码快照
├── *_training.csv / *_training.png   # 逐迭代数据与曲线
├── contact_sheets/                   # 视频抽帧验收图
├── comparisons/                      # 早/中/末与双足/四足并排视频
├── support/                          # 传输包、临时诊断与远端运行记录归档
└── video_manifest.txt                # 分辨率、帧数和时长验证
```

优先观看：

```text
comparisons/g1_vs_go2_stairs.mp4
comparisons/go2_fast_early_mid_final.mp4
comparisons/franka_lift_early_mid_final_zoom.mp4
comparisons/franka_drawer_early_mid_final.mp4
```

随后阅读`LEARNING_GUIDE.md`，再从任务配置追踪Observation、Action、Reward和PPO数据流。
