# 第 6 课：旋转矩阵与齐次变换

## 1. 为什么旋转矩阵重要

机器人上同时存在很多坐标系：

```text
世界坐标系
骨盆坐标系
大腿坐标系
小腿坐标系
手腕坐标系
相机坐标系
```

同一个物理向量，在不同坐标系中的数值不同。旋转矩阵解决两个相关但不同的问题：

1. 将一个向量真正旋转。
2. 物理向量不动，只改变用哪个坐标系描述它。

这两种用法如果混淆，常见结果就是方向相反、矩阵转置用错或者坐标系串错。

## 2. 二维旋转矩阵从哪里来

二维坐标系的单位基向量为：

\[
e_x=
\begin{bmatrix}1\\0\end{bmatrix},
\qquad
e_y=
\begin{bmatrix}0\\1\end{bmatrix}
\]

将x轴逆时针旋转 \(\theta\)：

\[
e'_x=
\begin{bmatrix}
\cos\theta\\
\sin\theta
\end{bmatrix}
\]

旋转后的y轴必须与它垂直，并保持右手方向：

\[
e'_y=
\begin{bmatrix}
-\sin\theta\\
\cos\theta
\end{bmatrix}
\]

把两个新基向量按列排列：

\[
R(\theta)=
\begin{bmatrix}
|&|\\
e'_x&e'_y\\
|&|
\end{bmatrix}
=
\begin{bmatrix}
\cos\theta&-\sin\theta\\
\sin\theta& \cos\theta
\end{bmatrix}
\]

因此，旋转矩阵的列具有直接的几何意义：

```text
第一列：旋转后x轴在原坐标系中的坐标
第二列：旋转后y轴在原坐标系中的坐标
```

这比死记四个三角函数更重要。

## 3. 主动旋转：向量真的转了

给定向量：

\[
v=
\begin{bmatrix}v_x\\v_y\end{bmatrix}
\]

将它逆时针旋转 \(\theta\)：

\[
v'=R(\theta)v
\]

这里坐标系不动，物理向量从 \(v\) 转到 \(v'\)，称为主动旋转。

例如：

\[
R(90^\circ)
\begin{bmatrix}1\\0\end{bmatrix}
=
\begin{bmatrix}0\\1\end{bmatrix}
\]

世界x方向的向量被转到了世界y方向。

## 4. 被动变换：向量不动，坐标描述改变

假设坐标系B相对世界坐标系W逆时针旋转 \(\theta\)，矩阵 \(R^W_B\) 的列表示B坐标轴在W中的方向。

同一个物理向量满足：

\[
v_W=R^W_Bv_B
\]

如果已知世界坐标 \(v_W\)，希望得到B坐标：

\[
v_B=(R^W_B)^{-1}v_W
\]

旋转矩阵的逆等于转置，所以：

\[
v_B=(R^W_B)^Tv_W
\]

这里向量没有真的旋转，只是坐标数字改变了，称为被动坐标变换。

记忆方式：

```text
R^W_B：把B坐标表示转换成W坐标表示
(R^W_B)^T：把W坐标表示转换回B坐标表示
```

## 5. 为什么逆矩阵等于转置

旋转后的两个基向量仍然：

- 长度为1
- 彼此垂直

所以矩阵列向量正交归一：

\[
R^TR=I
\]

两边右乘 \(R^{-1}\)：

\[
R^T=R^{-1}
\]

此外，合法的纯旋转还满足：

\[
\det(R)=1
\]

满足 \(R^TR=I\) 且 \(\det R=1\) 的二维旋转矩阵属于 \(SO(2)\)。

如果行列式为 \(-1\)，它包含镜像反射，不是纯旋转。

## 6. 旋转矩阵的复合

采用列向量约定，右侧变换先执行：

\[
v'=R_1R_2v
\]

表示：

```text
先用 R2 旋转
再用 R1 旋转
```

二维平面旋转满足：

\[
R(\theta_1)R(\theta_2)=R(\theta_1+\theta_2)
\]

这也解释了二连杆中第二根连杆的世界角度：

\[
\theta_2^{world}=q_1+q_2
\]

注意：二维纯旋转相互可交换，但三维旋转通常不可交换；带平移的刚体变换也不可交换，所以仍应严格保留乘法顺序。

## 7. 旋转矩阵不能直接表示平移

二维旋转矩阵只能处理：

\[
p'=Rp
\]

刚体变换需要：

\[
p'=Rp+t
\]

加法无法直接通过一个 \(2\times2\) 矩阵连乘表达，因此引入齐次坐标：

\[
\tilde p=
\begin{bmatrix}
x\\y\\1
\end{bmatrix}
\]

齐次变换矩阵：

\[
T=
\begin{bmatrix}
R&t\\
0&1
\end{bmatrix}
=
\begin{bmatrix}
r_{11}&r_{12}&t_x\\
r_{21}&r_{22}&t_y\\
0&0&1
\end{bmatrix}
\]

于是：

\[
\tilde p'=T\tilde p
\]

旋转和平移就可以统一进行矩阵连乘。

## 8. 点和方向为什么使用不同齐次坐标

点使用：

\[
\tilde p=
\begin{bmatrix}x\\y\\1\end{bmatrix}
\]

因此平移会作用到它。

方向向量使用：

\[
\tilde v=
\begin{bmatrix}v_x\\v_y\\0\end{bmatrix}
\]

最后一维为0，所以：

\[
T\tilde v=
\begin{bmatrix}
Rv\\0
\end{bmatrix}
\]

平移不会改变方向。这就是代码中 `transform_point` 和 `transform_direction` 分开的原因。

## 9. 二连杆的变换链

采用记号：

\[
T^A_B
\]

表示把B坐标系中的坐标转换到A坐标系：

\[
p_A=T^A_Bp_B
\]

对于二连杆：

\[
T^W_1=R(q_1)
\]

\[
T^1_2=Trans(l_1,0)R(q_2)
\]

\[
T^2_E=Trans(l_2,0)
\]

末端到世界的完整变换：

\[
T^W_E=T^W_1T^1_2T^2_E
\]

右侧先作用，所以一个末端局部点依次经历：

```text
末端坐标 E
  → link 2坐标
  → link 1坐标
  → 世界坐标 W
```

矩阵最后一列给出末端原点在世界坐标系中的位置，结果与之前直接写三角函数的FK完全一致。

## 10. 旋转和平移的顺序不能交换

考虑：

\[
T=Trans(1,0),\qquad R=R(90^\circ)
\]

采用列向量：

\[
TRp
\]

表示先旋转点，再沿世界/父坐标的x方向平移。

\[
RTp
\]

表示先平移，再把平移后的结果整体旋转。

一般有：

\[
TR\ne RT
\]

机器人变换链错误经常来自把：

```text
先旋转再平移
```

和：

```text
先平移再旋转
```

写反。

## 11. 运行可视化

```bash
cd /home/yanjw/repo/my-first-repo
source .venv/bin/activate
python -m lessons.lesson_06_rotation_matrices.rotation_matrices
```

输出：

```text
outputs/lesson_06_rotation_matrices.png
```

三张图分别表示：

1. 主动旋转：坐标系不动，向量真的旋转。
2. 被动变换：物理向量不动，换一个旋转后的坐标系描述。
3. 二连杆变换链：基座、肘部和末端各自的局部坐标轴。

命令行还会验证：

```text
R^T R = I
det(R) = 1
R^T(Rv) = v
R(q1)R(q2) = R(q1+q2)
矩阵FK结果 = 直接三角函数FK结果
```

## 12. 尝试90°旋转

```bash
python -m lessons.lesson_06_rotation_matrices.rotation_matrices \
  --angle-deg 90 --vector-x 1 --vector-y 0 \
  --plot outputs/lesson_06_rotate_90.png
```

你应看到：

\[
R(90^\circ)
\begin{bmatrix}1\\0\end{bmatrix}
\approx
\begin{bmatrix}0\\1\end{bmatrix}
\]

浮点输出中的 \(6.12\times10^{-17}\) 可以视为数值零。

## 13. 和Jacobian的连接

定义：

\[
S=
\begin{bmatrix}
0&-1\\
1&0
\end{bmatrix}
\]

\(S\) 会把一个二维向量逆时针旋转90°。旋转矩阵的导数满足：

\[
\frac{\partial R(\theta)}{\partial\theta}=R(\theta)S
\]

因此旋转关节角发生一个很小变化时，末端位置变化方向与“关节到末端的连线”垂直。

下一课会从：

\[
x=f(q)
\]

对关节角求偏导，得到：

\[
\dot x=J(q)\dot q
\]

这就是旋转矩阵和FK通向Jacobian的桥梁。

## 本课验收

你需要能区分：

1. \(Rv\) 主动旋转了什么？
2. \(R^Tv_W\) 为什么可以得到旋转坐标系中的表示？
3. 旋转矩阵的两列分别表示什么？
4. 为什么 \(R^{-1}=R^T\)？
5. 齐次点最后一维为什么是1，方向为什么是0？
6. 为什么矩阵连乘时右侧变换先执行？
7. `q2` 为什么出现在 \(R(q_1)R(q_2)\) 中？

