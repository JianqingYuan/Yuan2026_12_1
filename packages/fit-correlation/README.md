# Fit Correlation

给定一份已有的拟合，计算这份拟合中各个参数之间的相关系数。参数个数、模型和观测维数均由使用者决定。通用部分只依赖 NumPy，可用于直线回归、曲线拟合或自定义数值模型。使用 B4 归档的入口见文末。

## 安装

支持 Python 3.10 及以上版本。在源码目录运行 `python -m pip install .`，或安装已经构建好的 wheel。可以通过 Python 调用，也可以执行 `python -m fit_correlation --help`。

## 已有的拟合结果能提供什么？

| 已有输入 | Python 接口 | 这一步做什么 |
|---|---|---|
| 参数协方差矩阵 | `from_covariance(C, names=...)` | 把协方差标准化为相关矩阵。适用于其他统计方法给出的参数协方差。 |
| 最佳点处的白化残差雅可比 | `from_jacobian(J, names=...)` | 由最小二乘的局部曲率估计参数协方差，再归一化。 |
| 最佳点和白化残差函数 | `from_residuals(residuals, best, names=...)` | 固定观测数据，在最佳点对各个自由参数作中心差分，然后走上一条路径。 |

三种输入都返回 `result.names`、`result.covariance`、`result.standard_errors` 和 `result.correlation`。使用 `result.write_csv("correlations.csv")` 可以导出带行列名的相关矩阵。输入的参数顺序就是输出顺序。

## 一个和轨道无关的例子

用三个数据点拟合直线 $y=a+bx$，各观测的标准差为 1。下面先用 NumPy 得到最佳拟合，再把同一份数据对应的残差函数交给本包。

```python
import numpy as np
from fit_correlation import from_residuals

x = np.array([0., 1., 2.])
y = np.array([4.2, 5.7, 8.1])
design = np.column_stack([np.ones_like(x), x])
best = np.linalg.lstsq(design, y, rcond=None)[0]

def residuals(theta):
    a, b = theta
    return a + b*x - y

result = from_residuals(residuals, best, names=["intercept", "slope"])
print(result.correlation)
# [[ 1.         -0.77459667]
#  [-0.77459667  1.        ]]
```

这里截距增大时，斜率可以减小来补偿。在这个线性问题里有解析解，参数协方差是 `[[5, -3], [-3, 3]] / 6`。如果已有设计矩阵，也可以直接调用 `from_jacobian(design, names=["intercept", "slope"])` 得到同一个结果。

## 残差、权重和适用条件

给定一份数据，记白化残差为 $r(\theta)$，用 $a$ 标记标量观测分量，$i,j$ 标记自由参数。在提供的最佳点求

$$
J_{ai}=\frac{\partial r_a}{\partial\theta_i},\qquad
C\simeq (J^{\mathsf T}J)^{-1},\qquad
R_{ij}=\frac{C_{ij}}{\sqrt{C_{ii}C_{jj}}}.
$$

- 独立误差时，传入 `(预测值 - 观测值) / sigma`，每个分量可有自己的标准差。若观测误差有固定的协方差 $S=LL^{\mathsf T}$，传入 `np.linalg.solve(L, 预测值 - 观测值)`。已有白化残差或雅可比时只加权一次。每次调用都使用同一份观测，对多维观测按固定顺序展平。
- 雅可比的每一列对应一个自由参数，并对该参数的原输入坐标求导。协方差及标准误差沿用这些参数单位。使用相对权重时，所有测量共有的噪声尺度会在 $R$ 中消去；若要解释标准误差，须另行确定这个尺度。
- 残差与雅可比入口针对固定观测误差、自由参数处于边界内部的普通加权最小二乘。非线性模型所得 $C$ 是最佳点处的 Gauss–Newton 局部近似。使用稳健损失、参数依赖的噪声模型或其他似然时，可以将相应方法估计的参数协方差交给 `from_covariance`。
- 计算采用列缩放后的奇异值分解。结果中 `jacobian_rank` 给出数值秩，`scaled_jacobian_condition` 给出列缩放后的条件数。雅可比缺秩时程序报告无法确定完整参数协方差。直接提供协方差时，每个待计算相关系数的参数都需要正方差。
- `from_residuals` 可接受 `bounds=(下界向量, 上界向量)`。严格贴在边界上的自由参数不满足双侧近似，程序会指出相应参数。已经固定的参数应在回调中固定，只把其余自由参数交给接口。直接提供雅可比时，使用者负责确认它对应适合做局部估计的参数。
- 若各参数量级相差很大，可以传入 `parameter_scale=[...]` 指定各自的典型尺度，或传入 `step=[...]` 指定各自的绝对差分步长。默认的典型尺度优先用有限搜索区间的宽度，未给有限区间时用 `max(1, abs(best[i]))`。对数值积分模型可改变步长，检查相关系数是否稳定。

## CSV 输入

```text
fit-correlation jacobian J.csv -o correlations.csv
fit-correlation covariance C.csv -o correlations.csv
```

`J.csv` 首行是参数名称，后面每行是一条标量残差对这些参数的导数。`C.csv` 的首行形如 `parameter,a,b`，后面每行依次给出行参数名与对应的协方差。两种方式都可以从原拟合软件导出文件，再在另一台电脑上计算。

## 用 B4 的拟合结果

B4 用户可将 B4 发布源码加入 Python 搜索路径，然后运行

```text
fit-correlation b4 path/to/accepted_case -o correlations.csv
```

这个入口读取同一目录下的 `case.json` 和 `decision.json`，选取证书接受的最佳参数和积分设置，用归档中的观测、误差和原轨道模型重算残差。复核最佳点的卡方之后，调用通用的 `from_residuals`。Python 接口是 `from fit_correlation.b4 import from_b4`。若已从 B4 导出完整白化雅可比，直接走雅可比入口也可以。
