# 第 3 课：二维二连杆正运动学

## 正运动学解决什么问题

正运动学（Forward Kinematics，FK）的输入是关节角，输出是机器人各部位的位置和姿态：

```text
q1、q2
  → FK
  → 肘部坐标、末端坐标
```

它是一个确定性计算问题，不需要RL，也不是优化问题。

对于人形机器人，同样的思想会从两根连杆扩展到整棵运动学树：

```text
骨盆姿态 + 29个关节角
  → 大腿、小腿、躯干、手臂、手腕的世界坐标
```

## 二连杆定义

本课约定：

- 基座位于世界原点 \((0,0)\)。
- \(q_1\) 是第一根连杆相对世界x轴的角度。
- \(q_2\) 是第二根连杆相对第一根连杆的角度。
- 逆时针为正方向。
- 程序输入使用角度，内部计算转换为弧度。

因此第二根连杆在世界坐标系中的方向不是 \(q_2\)，而是：

\[
\theta_2=q_1+q_2
\]

## FK公式

肘部位置：

\[
x_e=l_1\cos q_1
\]

\[
y_e=l_1\sin q_1
\]

末端位置：

\[
x=l_1\cos q_1+l_2\cos(q_1+q_2)
\]

\[
y=l_1\sin q_1+l_2\sin(q_1+q_2)
\]

这两个公式是后面推导Jacobian和IK的基础。

## 第一步：运行

```bash
cd /home/yanjw/repo/my-first-repo
source .venv/bin/activate
python -m lessons.lesson_03_forward_kinematics.forward_kinematics
```

输出图：

```text
outputs/lesson_03_forward_kinematics.png
```

左图显示当前姿态、肘部和末端坐标；右图显示末端可达工作空间。

默认参数：

```text
l1 = 1.0 m
l2 = 0.8 m
q1 = 45°
q2 = -60°
```

因为 \(q_2\) 是相对角，所以第二根连杆的世界方向为：

\[
45^\circ-60^\circ=-15^\circ
\]

## 第二步：先预测，再运行

### 两根连杆水平向右

```bash
python -m lessons.lesson_03_forward_kinematics.forward_kinematics \
  --q1-deg 0 --q2-deg 0 --plot outputs/lesson_03_pose_00.png
```

### 整条手臂竖直向上

```bash
python -m lessons.lesson_03_forward_kinematics.forward_kinematics \
  --q1-deg 90 --q2-deg 0 --plot outputs/lesson_03_pose_900.png
```

### 第一根向右，第二根向上

```bash
python -m lessons.lesson_03_forward_kinematics.forward_kinematics \
  --q1-deg 0 --q2-deg 90 --plot outputs/lesson_03_pose_090.png
```

### 第一根向上，第二根世界方向向右

```bash
python -m lessons.lesson_03_forward_kinematics.forward_kinematics \
  --q1-deg 90 --q2-deg -90 --plot outputs/lesson_03_pose_90m90.png
```

在运行前，先在纸上写出肘部和末端的大致坐标。

## 工作空间

如果两个关节都能旋转一整圈，末端与基座之间的距离满足：

\[
|l_1-l_2|\le r\le l_1+l_2
\]

默认连杆长度下：

```text
最小距离 = |1.0 - 0.8| = 0.2 m
最大距离 = 1.0 + 0.8 = 1.8 m
```

中间的空洞来自两根连杆长度不同：即使完全折叠，也还会剩下0.2 m。

真实机器人的关节角有限，因此实际工作空间通常不是完整圆环。

## 和SONIC的联系

SONIC输出关节Action，部署层将其转换成关节目标角。关节角经过FK后，才对应到：

- 手腕世界位置
- 双脚位置
- 躯干方向
- 身体各关键点位置

训练motion tracking策略时，奖励不仅可以比较关节角，也可以通过FK比较机器人身体关键点和参考动作关键点的位置误差。

因此：

```text
关节空间：q
    ↓ FK
任务空间：手、脚、身体关键点的位置和姿态
```

## 本课验收

你应当能回答：

1. 为什么第二根连杆的世界角度是 \(q_1+q_2\)？
2. 当 `q1=0°、q2=90°` 时，肘部和末端分别在哪里？
3. 默认机械臂为什么无法到达距离原点小于0.2 m的位置？
4. FK是从关节空间到任务空间，还是反过来？
5. 多组不同关节角是否可能得到同一个末端位置？

