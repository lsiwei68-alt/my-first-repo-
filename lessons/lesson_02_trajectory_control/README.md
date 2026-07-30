# 第 2 课：轨迹生成与跟踪

## 这一课解决什么问题

上一课使用的是阶跃目标：

```text
t < 0：q_target = 0
t ≥ 0：q_target = 1
```

这意味着目标角瞬间变化，物理上要求无限大的目标速度和加速度。实际机器人通常不会直接让较大的关节目标瞬间跳变，而是生成一段随时间变化的轨迹：

```text
q_target(t)
dq_target(t)
```

位置PD于是变成轨迹跟踪控制器：

\[
\tau =
K_p(q_{target}(t)-q)
+K_d(\dot q_{target}(t)-\dot q)
\]

它仍然是位置PD，只是目标不再是常数。

## 三种目标

### 1. 阶跃

目标角瞬间从0变为1 rad：

\[
q_d(t)=1
\]

优点是简单，缺点是初始误差和控制冲击很大。

### 2. 匀速直线

\[
q_d(t)=q_0+(q_1-q_0)\frac{t}{T}
\]

运动过程中目标速度恒定：

\[
\dot q_d(t)=\frac{q_1-q_0}{T}
\]

位置连续，但目标速度会在开始和结束时跳变。

### 3. 三次平滑轨迹

令 \(u=t/T\)，使用：

\[
s(u)=3u^2-2u^3
\]

\[
q_d(t)=q_0+(q_1-q_0)s(u)
\]

它满足：

```text
开始位置 = q0
结束位置 = q1
开始速度 = 0
结束速度 = 0
```

因此比阶跃和匀速直线更适合直接作为关节参考。

## 第一步：运行对比

在仓库根目录：

```bash
source .venv/bin/activate
python -m lessons.lesson_02_trajectory_control.trajectory_control
```

输出图：

```text
outputs/lesson_02_trajectory_comparison.png
```

四张曲线依次为：

1. 目标位置与实际位置
2. 目标速度与实际速度
3. 位置跟踪误差
4. 控制力矩

虚线是目标，实线是实际响应。

## 第二步：改变运动时间

先预测再运行：

```bash
# 很快完成动作
python -m lessons.lesson_02_trajectory_control.trajectory_control \
  --move-duration 0.5 --plot outputs/lesson_02_fast.png

# 默认
python -m lessons.lesson_02_trajectory_control.trajectory_control \
  --move-duration 1.5 --plot outputs/lesson_02_default.png

# 慢速动作
python -m lessons.lesson_02_trajectory_control.trajectory_control \
  --move-duration 3.0 --simulation-duration 4.5 \
  --plot outputs/lesson_02_slow.png
```

思考：

- 同样移动1 rad，时间越短需要的速度和力矩怎样变化？
- 哪种情况下最容易达到力矩限幅？
- 动作更慢是否一定意味着跟踪误差更小？

## 第三步：忽略目标速度

默认控制器使用：

\[
K_d(\dot q_{target}-\dot q)
\]

执行：

```bash
python -m lessons.lesson_02_trajectory_control.trajectory_control \
  --ignore-target-velocity \
  --plot outputs/lesson_02_without_target_velocity.png
```

此时D项退化为：

\[
-K_d\dot q
\]

比较前后结果，思考：

- D项只做阻尼和同时跟踪目标速度有什么差别？
- 对运动中的目标，始终令目标速度为0是否合理？

## 和 SONIC 的联系

SONIC不会只看到一个孤立的目标姿态，它可以接收多帧未来参考：

```text
reference q(t)
reference dq(t)
reference orientation(t)
robot current q, dq, IMU
```

策略据此生成每个控制周期的Action。本课虽然仍然使用手写PD，但开始建立同一个概念：

> 控制器跟踪的是随时间演化的动作参考，而不是一次性把机器人“设置”到某个角度。

## 本课验收

你应当能回答：

1. 阶跃目标为什么不是真正可执行的物理轨迹？
2. 匀速直线轨迹哪里不平滑？
3. 三次轨迹保证了哪些边界条件？
4. `move_duration` 变短后，速度、力矩和误差如何变化？
5. `dq_target` 为什么能帮助跟踪运动中的参考？

