# 第 10 课：阻尼最小二乘速度IK

## 1. 这节课解决什么问题

普通伪逆在奇异点上知道某个方向不可实现，但在“非常接近奇异、尚未严格奇异”时，它仍会努力精确完成目标。

如果最小奇异值很小，精确完成目标就需要极大的关节速度。数学上有解，电机却做不到。

阻尼最小二乘法（Damped Least Squares，DLS）的选择是：

> 宁可接受一点末端速度误差，也不要输出危险的关节速度。

它也常被称为Levenberg-Marquardt式逆或阻尼伪逆。

## 2. 从普通最小二乘开始

希望实现末端速度：

\[
\dot x_d=J\dot q
\]

若无法精确实现，伪逆寻找使下面误差最小的关节速度：

\[
\min_{\dot q}\|J\dot q-\dot x_d\|^2
\]

但在接近奇异点时，只要能把末端误差降到0，它愿意使用非常大的 \(\dot q\)。这个目标函数没有惩罚关节速度。

## 3. DLS增加了关节速度代价

DLS改成：

\[
\min_{\dot q}
\underbrace{\|J\dot q-\dot x_d\|^2}_{末端速度误差}
+
\underbrace{\lambda^2\|\dot q\|^2}_{关节速度惩罚}
\]

其中 \(\lambda>0\) 是阻尼系数。

- 第一项希望末端跟准。
- 第二项希望关节速度不要太大。
- \(\lambda\) 小：更在意跟踪精度。
- \(\lambda\) 大：更在意关节速度平稳。

因此DLS不是“更精确的逆”，而是一个带权衡的安全近似。

## 4. 求解公式从哪里来

令：

\[
F(\dot q)=\|J\dot q-\dot x_d\|^2+\lambda^2\|\dot q\|^2
\]

对 \(\dot q\) 求导并令其为0：

\[
2J^T(J\dot q-\dot x_d)+2\lambda^2\dot q=0
\]

整理：

\[
(J^TJ+\lambda^2I)\dot q=J^T\dot x_d
\]

所以：

\[
\boxed{
\dot q=(J^TJ+\lambda^2I)^{-1}J^T\dot x_d
}
\]

因为加入了 \(\lambda^2I\)，即使 \(J^TJ\) 在奇异点不可逆，新矩阵通常仍然可逆。

## 5. 用一维例子看清阻尼

先把Jacobian简化成一个数：

\[
\dot x=\sigma\dot q
\]

普通逆为：

\[
\dot q=\frac{1}{\sigma}\dot x_d
\]

若 \(\sigma=0.01\)、\(\dot x_d=0.1\)：

\[
\dot q=10
\]

DLS为：

\[
\dot q=\frac{\sigma}{\sigma^2+\lambda^2}\dot x_d
\]

取 \(\lambda=0.05\)：

\[
\dot q=
\frac{0.01}{0.01^2+0.05^2}\times0.1
\approx0.385
\]

实际速度只有：

\[
\dot x=0.01\times0.385=0.00385
\]

相比目标0.1，误差很大；但关节速度从10降到了0.385。

这就是DLS明确做出的交换。

## 6. 从SVD看DLS怎样过滤危险方向

Jacobian奇异值分解：

\[
J=U\Sigma V^T
\]

普通伪逆在每个奇异方向上的增益是：

\[
g_{pinv}(\sigma)=\frac{1}{\sigma}
\]

所以 \(\sigma\to0\) 时增益趋向无穷大。

DLS增益为：

\[
g_{DLS}(\sigma)=\frac{\sigma}{\sigma^2+\lambda^2}
\]

分两种情况：

### 容易运动的方向：\(\sigma\gg\lambda\)

\[
\frac{\sigma}{\sigma^2+\lambda^2}\approx\frac{1}{\sigma}
\]

DLS接近普通伪逆，不明显影响正常方向。

### 困难方向：\(\sigma\ll\lambda\)

\[
\frac{\sigma}{\sigma^2+\lambda^2}\approx\frac{\sigma}{\lambda^2}
\]

当 \(\sigma\to0\) 时，增益也趋向0，不再放大这个危险方向。

所以 \(\lambda\) 可以理解为一道分界线：比它小很多的奇异值方向会被压制。

## 7. 二连杆的具体结果

目标末端速度固定为：

\[
\dot x_d=[0.1,0]^T\text{ m/s}
\]

在 \(q_2=1^\circ\) 附近，最小奇异值约为：

\[
\sigma_{min}=0.00709
\]

普通伪逆仍要求精确跟踪，因此关节速度范数约为14.1 rad/s。

DLS会降低关节速度，同时产生非零末端残差。运行程序会打印不同 \(\lambda\) 的准确结果。

## 8. DLS不能恢复丢失的方向

严格伸直时，机器人没有瞬时x方向速度能力。

DLS可以：

- 避免矩阵求逆失败。
- 避免输出巨大关节速度。
- 平滑地降低困难方向的指令。

DLS不能：

- 创造Jacobian列空间中不存在的方向。
- 让严格奇异姿态精确产生径向速度。

它处理的是数值和指令安全性，不会改变机器人的物理运动能力。

## 9. 阻尼是不是越大越好

不是。

若 \(\lambda\) 太小：

- 接近伪逆。
- 跟踪精确。
- 奇异附近仍可能速度过大。

若 \(\lambda\) 太大：

- 关节速度更小。
- 机器人响应迟钝。
- 即使远离奇异点也会产生明显误差。

工程上通常会结合最小奇异值或可操作度使用自适应阻尼：远离奇异点时阻尼很小，接近奇异点时逐渐增大。这会放到后续课程。

## 10. 运行实验

```bash
cd /home/yanjw/repo/my-first-repo
source .venv/bin/activate
python -m lessons.lesson_10_damped_least_squares.damped_least_squares
```

输出：

```text
outputs/lesson_10_damped_least_squares.png
```

三张图分别展示：

1. 接近奇异点时，伪逆关节速度发散，DLS保持有界。
2. DLS以末端速度误差为代价降低关节速度。
3. 普通逆的 \(1/\sigma\) 增益与DLS过滤增益。

## 11. 本课要回答的问题

1. DLS目标函数中的两项分别限制什么？
2. 为什么加上 \(\lambda^2I\) 后奇异点也能求解？
3. 增大 \(\lambda\) 后，关节速度和末端误差分别如何变化？
4. 为什么DLS没有真正消除机器人的运动学奇异点？

下一课将把速度IK放进一个逐周期控制仿真，比较伪逆、固定阻尼DLS和速度限幅穿过奇异区域时的实际轨迹。
