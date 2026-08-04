# 第 8 课：Jacobian逆与速度IK

## 1. 从正向映射反过来

上一课：

\[
\dot x=J(q)\dot q
\]

已知关节速度，计算末端速度。

现在希望末端以指定速度运动，需要反求关节速度：

\[
\dot q=J(q)^{-1}\dot x_{desired}
\]

这称为速度逆运动学或Resolved-rate IK。

## 2. 什么情况下可以直接求逆

二连杆平面位置任务中：

```text
关节速度 qdot：2维
末端速度 xdot：2维
Jacobian：2×2
```

方阵只有在：

\[
\det(J)\ne0
\]

时存在逆矩阵。

二连杆Jacobian的行列式可以化简为：

\[
\det(J)=l_1l_2\sin q_2
\]

所以当：

\[
q_2=0\quad\text{或}\quad q_2=\pi
\]

两根连杆完全伸直或完全折叠，Jacobian不可逆。

本课只在远离这些姿态时使用直接逆；下一课专门分析奇异点。

## 3. 默认数值

```text
q1=45°
q2=-60°
期望末端速度=(-0.08, 0.12) m/s
```

Jacobian：

\[
J=
\begin{bmatrix}
-0.5001&0.2071\\
1.4798&0.7727
\end{bmatrix}
\]

行列式：

\[
\det(J)=1.0\times0.8\times\sin(-60^\circ)
\approx-0.6928
\]

它明显不为零，可以求解：

\[
J\dot q=\dot x_{desired}
\]

代码使用 `numpy.linalg.solve(J, xdot)`，数值上比显式计算 `inv(J) @ xdot` 更合适。

## 4. 为什么不建议显式计算逆矩阵

数学表达可以写：

\[
\dot q=J^{-1}\dot x
\]

但程序通常使用线性方程求解：

```python
qdot = np.linalg.solve(J, xdot)
```

因为我们真正需要的是方程的解，不需要把整个逆矩阵构造出来。直接求解通常更快、误差也更小。

## 5. 回代验证

求出关节速度后，重新计算：

\[
\dot x_{achieved}=J\dot q
\]

它应当等于期望速度。程序会打印：

```text
desired xdot
qdot
J*qdot
velocity reconstruction error
```

远离奇异点时，回代误差通常接近浮点数精度。

## 6. 为什么必须每周期重新计算

即使希望末端保持恒定世界速度：

\[
\dot x_{desired}=constant
\]

关节速度也不是常数，因为：

```text
关节运动
  → q改变
  → J(q)改变
  → J(q)^{-1}改变
  → 所需qdot改变
```

控制循环为：

```text
读取当前q
  → 计算J(q)
  → 求解qdot = solve(J, xdot_cmd)
  → q = q + qdot*dt
  → 进入下一周期
```

课程图第三部分会显示：期望末端速度恒定，但 `qdot1`、`qdot2` 随时间变化。

## 7. 为什么加入位置误差反馈

只积分速度会积累数值误差，所以程序使用：

\[
\dot x_{cmd}
=
\dot x_{ff}
+K_p(x_{desired}-x_{actual})
\]

其中：

- \(\dot x_{ff}\)：期望直线的前馈速度
- \(K_p(x_d-x)\)：纠正累计位置误差

再求：

\[
\dot q=J^{-1}\dot x_{cmd}
\]

这是任务空间的运动学闭环，还没有涉及关节力矩或动力学。

## 8. 与解析IK的区别

解析位置IK：

```text
目标点(x,y)
  → 一次求出完整目标关节角q
```

速度IK：

```text
期望末端速度xdot
  → 当前周期关节速度qdot
  → 积分得到下一时刻q
```

速度IK适合：

- 摇杆控制末端速度
- VR手柄连续遥操作
- 末端轨迹跟踪
- 高自由度数值IK
- Whole-body differential IK

## 9. 方阵逆和伪逆

当前Jacobian是可逆的2×2方阵，可以使用普通逆。

更一般的机器人可能：

```text
任务维度 < 关节数：冗余，有无穷多解
任务维度 > 关节数：过约束，通常没有精确解
```

这时使用Moore–Penrose伪逆：

\[
\dot q=J^+\dot x
\]

对于当前可逆方阵：

\[
J^+=J^{-1}
\]

伪逆和冗余系统将在奇异点之后继续讲。

## 10. 运行

```bash
cd /home/yanjw/repo/my-first-repo
source .venv/bin/activate
python -m lessons.lesson_08_velocity_ik.velocity_ik
```

输出：

```text
outputs/lesson_08_velocity_ik.png
```

三张图：

1. 当前机械臂与期望末端速度。
2. 逐周期更新Jacobian后跟踪出的笛卡尔直线。
3. 为维持恒定末端速度而不断变化的两个关节速度。

## 11. 尝试奇异姿态

```bash
python -m lessons.lesson_08_velocity_ik.velocity_ik \
  --q1-deg 0 --q2-deg 0
```

程序会拒绝直接求逆：

```text
Jacobian determinant 0 is below threshold
```

这不是代码故障，而是该姿态下某些末端速度方向无法由关节瞬时运动产生。

下一课会解释：

- Jacobian丢失了哪个方向
- 为什么接近奇异点时关节速度会放大
- determinant、rank、奇异值和condition number分别表示什么

## 本课验收

你需要理解：

1. `solve(J, xdot)`求出的是什么？
2. 为什么求出qdot后应当回代验证？
3. 为什么恒定xdot对应变化的qdot？
4. 为什么每个控制周期都要更新Jacobian？
5. 为什么 `det(J)=0` 时不能使用普通逆？
6. 速度IK与一次性解析位置IK有什么区别？

