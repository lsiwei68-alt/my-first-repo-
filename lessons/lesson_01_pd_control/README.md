# 第 1 课：单关节 PD 控制

## 学习目标

完成本课后，你应该能解释：

1. 开环和闭环有什么区别。
2. `Kp`、`Kd` 分别使用了什么误差。
3. 为什么控制器输出需要限幅。
4. 为什么时间步长会影响仿真和控制稳定性。
5. SONIC输出的 `q_target` 如何进入下游PD控制。

## 被控对象

我们使用一个简化的旋转关节：

\[
I\ddot q = \tau - b\dot q
\]

- \(q\)：关节角，单位 rad
- \(\dot q\)：关节速度，单位 rad/s
- \(I\)：转动惯量
- \(b\)：被动阻尼
- \(\tau\)：控制力矩，单位 N·m

PD控制器为：

\[
\tau =
K_p(q_{target}-q)
+K_d(\dot q_{target}-\dot q)
\]

本课中目标速度为零，因此：

\[
\tau = K_p(q_{target}-q)-K_d\dot q
\]

## 第一步：运行基准实验

```bash
python3 lessons/lesson_01_pd_control/pd_control.py
```

默认设置：

```text
初始角度  = 0 rad
目标角度  = 1 rad
Kp        = 25
Kd        = 5
仿真时间  = 3 s
时间步长  = 0.002 s
力矩限制  = ±20 N·m
```

## 第二步：做三组对照

先写下预测，再运行：

```bash
# 几乎没有主动阻尼：是否会持续振荡？
python3 lessons/lesson_01_pd_control/pd_control.py --kp 25 --kd 0

# 基准
python3 lessons/lesson_01_pd_control/pd_control.py --kp 25 --kd 5

# 更大的比例增益：更快，还是更容易超调？
python3 lessons/lesson_01_pd_control/pd_control.py --kp 100 --kd 5
```

把结果填入 `docs/progress.md`。

## 第三步：导出完整轨迹

```bash
python3 lessons/lesson_01_pd_control/pd_control.py \
  --kp 25 --kd 5 --csv outputs/lesson_01_baseline.csv
```

CSV中包含：

```text
time_s,target_rad,position_rad,velocity_rad_s,torque_nm
```

你可以用任意绘图工具画出目标角、实际角和力矩曲线。

## 第四步：运行测试

```bash
python3 -m unittest discover -s tests -v
```

测试不是为了证明控制参数“最好”，而是保护以下基本约束：

- 力矩限幅生效。
- 合理参数下关节能够收敛。
- 非法物理参数会被拒绝。

## 和 SONIC 的联系

SONIC部署链路可简化成：

```text
policy action
  → q_target = default_q + action_scale × action
  → PD controller(q_target, measured_q, measured_dq)
  → torque
  → robot
```

本课实现的是最后三步的最简版本。后面加入RL时，只会替换产生目标或动作的部分，闭环控制思想不会消失。

## 课后问题

请先自己回答：

1. `Kp` 很大而 `Kd` 很小时，为什么容易超调或振荡？
2. 如果电机最大只能输出 `20 N·m`，为什么代码中必须限幅？
3. 目标角不变时，PD是否仍然需要每个周期重新计算？
4. 如果实际控制周期从2 ms变成20 ms，可能发生什么？
5. 在SONIC链路中，Policy和PD控制器分别解决什么问题？

