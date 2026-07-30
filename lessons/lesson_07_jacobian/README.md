# 第 7 课：Jacobian正向速度映射

## 1. Jacobian解决什么问题

FK回答：

```text
给定关节角 q
末端现在在哪里？
```

\[
x=f(q)
\]

Jacobian回答：

```text
在当前姿态下
给定关节速度 qdot
末端瞬时速度是多少？
```

\[
\dot x=J(q)\dot q
\]

对于二维二连杆：

\[
\dot q=
\begin{bmatrix}
\dot q_1\\
\dot q_2
\end{bmatrix},
\qquad
\dot x=
\begin{bmatrix}
\dot x\\
\dot y
\end{bmatrix}
\]

因此 \(J\) 是一个 \(2\times2\) 矩阵。

## 2. 从FK开始

末端位置：

\[
x=l_1\cos q_1+l_2\cos(q_1+q_2)
\]

\[
y=l_1\sin q_1+l_2\sin(q_1+q_2)
\]

可以写成：

\[
\begin{bmatrix}
x\\y
\end{bmatrix}
=
f
\left(
\begin{bmatrix}
q_1\\q_2
\end{bmatrix}
\right)
\]

当 \(q_1,q_2\) 发生很小变化时，末端位置变化可以用一阶近似：

\[
\Delta x\approx J(q)\Delta q
\]

两边除以很小的时间：

\[
\dot x=J(q)\dot q
\]

## 3. 对FK求偏导

Jacobian定义为：

\[
J(q)=
\frac{\partial(x,y)}{\partial(q_1,q_2)}
=
\begin{bmatrix}
\frac{\partial x}{\partial q_1}&
\frac{\partial x}{\partial q_2}\\
\frac{\partial y}{\partial q_1}&
\frac{\partial y}{\partial q_2}
\end{bmatrix}
\]

先对 \(x\) 求导：

\[
\frac{\partial x}{\partial q_1}
=-l_1\sin q_1-l_2\sin(q_1+q_2)
\]

\[
\frac{\partial x}{\partial q_2}
=-l_2\sin(q_1+q_2)
\]

再对 \(y\) 求导：

\[
\frac{\partial y}{\partial q_1}
=l_1\cos q_1+l_2\cos(q_1+q_2)
\]

\[
\frac{\partial y}{\partial q_2}
=l_2\cos(q_1+q_2)
\]

所以：

\[
J(q)=
\begin{bmatrix}
-l_1\sin q_1-l_2\sin(q_1+q_2)&
-l_2\sin(q_1+q_2)\\
l_1\cos q_1+l_2\cos(q_1+q_2)&
l_2\cos(q_1+q_2)
\end{bmatrix}
\]

三角函数求导要求关节角使用弧度。

## 4. Jacobian每一列的意义

把矩阵写成列：

\[
J=
\begin{bmatrix}
|&|\\
J_1&J_2\\
|&|
\end{bmatrix}
\]

于是：

\[
\dot x=J_1\dot q_1+J_2\dot q_2
\]

### 第一列 \(J_1\)

令：

```text
qdot1 = 1 rad/s
qdot2 = 0
```

则：

\[
\dot x=J_1
\]

所以第一列表示：只有第一个关节以1 rad/s旋转时，末端产生的世界坐标速度。

第一个关节会让整条手臂绕基座旋转，因此方向垂直于“基座到末端”的连线，大小等于基座到末端的距离乘1 rad/s。

### 第二列 \(J_2\)

令：

```text
qdot1 = 0
qdot2 = 1 rad/s
```

则：

\[
\dot x=J_2
\]

第二个关节只让第二根连杆绕肘部旋转，因此方向垂直于“肘部到末端”的连线，大小等于第二连杆长度乘1 rad/s。

二维中，向量：

\[
r=
\begin{bmatrix}r_x\\r_y\end{bmatrix}
\]

逆时针旋转90°得到：

\[
Sr=
\begin{bmatrix}
0&-1\\
1&0
\end{bmatrix}
\begin{bmatrix}r_x\\r_y\end{bmatrix}
=
\begin{bmatrix}-r_y\\r_x\end{bmatrix}
\]

因此：

\[
J_1=S(p_E-p_{joint1})
\]

\[
J_2=S(p_E-p_{joint2})
\]

这就是Jacobian的几何构造法。

## 5. 具体数字

默认：

```text
l1=1.0 m
l2=0.8 m
q1=45°
q2=-60°
qdot1=0.5 rad/s
qdot2=-0.3 rad/s
```

Jacobian约为：

\[
J=
\begin{bmatrix}
-0.5000&0.2071\\
1.4798&0.7727
\end{bmatrix}
\]

第一关节贡献：

\[
J_1\dot q_1=
\begin{bmatrix}
-0.5000\\1.4798
\end{bmatrix}
\times0.5
=
\begin{bmatrix}
-0.2500\\0.7399
\end{bmatrix}
\text{m/s}
\]

第二关节贡献：

\[
J_2\dot q_2=
\begin{bmatrix}
0.2071\\0.7727
\end{bmatrix}
\times(-0.3)
=
\begin{bmatrix}
-0.0621\\-0.2318
\end{bmatrix}
\text{m/s}
\]

相加：

\[
\dot x=
\begin{bmatrix}
-0.3121\\0.5081
\end{bmatrix}
\text{m/s}
\]

矩阵乘法 \(J\dot q\) 本质就是把各关节造成的速度贡献相加。

## 6. 单位

Jacobian平移部分的单位可以理解为：

\[
\frac{\text{m}}{\text{rad}}
\]

关节速度：

\[
\frac{\text{rad}}{\text{s}}
\]

相乘：

\[
\frac{\text{m}}{\text{rad}}
\frac{\text{rad}}{\text{s}}
=
\frac{\text{m}}{\text{s}}
\]

虽然弧度在量纲分析中常被视为无量纲，但保留 `m/rad` 有助于理解映射关系。

## 7. Jacobian是局部线性化

\[
\Delta x\approx J(q)\Delta q
\]

这里的 \(J(q)\) 只描述当前姿态附近。

如果关节持续运动：

- 姿态 \(q\) 在变
- Jacobian \(J(q)\) 也在变
- 末端真实路径通常是曲线

因此不能用初始Jacobian对很长时间进行一次性预测。正确做法是在每个控制周期根据新关节角重新计算Jacobian。

课程图第三部分比较：

```text
蓝色：持续更新FK得到的真实曲线路径
橙色：固定使用初始Jacobian得到的切线预测
```

二者在起点附近几乎重合，时间越长偏差越明显。

## 8. 三种方式验证Jacobian

代码使用三种独立方式计算：

1. 对FK公式解析求导。
2. 使用“关节到末端向量旋转90°”的几何法。
3. 使用有限差分：

\[
\frac{\partial f}{\partial q_i}
\approx
\frac{f(q+\epsilon e_i)-f(q-\epsilon e_i)}
{2\epsilon}
\]

三种结果一致，可以降低公式符号写错的风险。

有限差分常用于检查复杂机器人中手写或自动生成的Jacobian。

## 9. 运行

```bash
cd /home/yanjw/repo/my-first-repo
source .venv/bin/activate
python -m lessons.lesson_07_jacobian.jacobian
```

输出：

```text
outputs/lesson_07_jacobian.png
```

三张图分别显示：

1. 两个Jacobian列向量与机械臂几何关系。
2. 两个关节速度贡献如何相加成末端速度。
3. 初始Jacobian切线与真实FK曲线的区别。

## 10. 当前只做正向映射

本课解决：

\[
\dot q\longrightarrow\dot x
\]

还没有解决：

\[
\dot x_{desired}\longrightarrow\dot q
\]

后一个问题需要Jacobian逆矩阵或伪逆，也是下一课内容。

## 和机器人学习的联系

即使RL策略直接输出关节Action，Jacobian仍可用于：

- 计算手腕、脚等末端速度
- 将任务空间误差转换到关节空间
- 构造末端跟踪奖励
- Operational Space Control
- 遥操作中的手部速度映射
- 分析奇异姿态

学习型策略不一定显式调用Jacobian，但机器人运动学关系仍然客观存在。

## 本课验收

你需要能回答：

1. Jacobian的输入速度和输出速度分别属于哪个空间？
2. 第一列、第二列分别表示什么？
3. 为什么每列都垂直于对应关节到末端的连线？
4. 为什么多个关节的速度贡献可以相加？
5. 为什么Jacobian必须随当前姿态更新？
6. 为什么有限差分能够验证解析Jacobian？

