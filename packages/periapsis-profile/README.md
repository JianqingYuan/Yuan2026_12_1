# Periapsis Profile

给定一份已有的最佳轨道拟合，计算每个径向周期的近心点进动、左右误差，以及进动的剖面似然曲线。可以单独安装。B4 的用户可以直接把已验收的任务目录交给它。

**在本论文仓库中独立使用**：在本目录运行 `python -m pip install .`。以本文数据为例，可运行 `python -m periapsis_profile "../../data/W046/rn_fit.json" --model RN -o "W046_profile"`。完整复现论文的搜索设置请使用仓库根目录的 `reproduce.py`。下文保留独立发行版的用法，其中的 wheel 和第 36 组示例可在[独立发行档案](https://github.com/JianqingYuan/Yuan2026_10_14/releases)找到。

## 安装与运行

使用 Python 3.10 或更新版本，在发布目录中运行

```powershell
python -m pip install ./dist/periapsis_profile-0.1.1-py3-none-any.whl
python -m periapsis_profile --help
```

从源码安装可用 `python -m pip install .`。程序使用 NumPy、SciPy 和 Matplotlib。对一个已有拟合，以下三种输入任选其一。每次给输出指定一个新目录。

```powershell
python -m periapsis_profile "path/to/B4/case_with_decision" --model RN -o "report_b4"
python -m periapsis_profile "path/to/checkpoint.json" --model RN -o "report_legacy"
python -m periapsis_profile "validation/group36-input.json" --check-advance -o "report_group36"
```

第一个入口读取验收决定、所选最佳参数、原始数据、权重及搜索边界，并核对归档中可用的校验信息。使用批量作业回执时，可传入 `archives/<case_id>.json`，保留同一批作业的 `campaign_manifest.json` 和其中指向的原始输入。第二个入口读取旧实验的 checkpoint，包含多个拟合模型时用 `--model` 选择。第三个入口演示怎样使用自己的 RN 拟合。示例保留了第 36 组的 101 个观测时刻、全部 202 个位置分量和原权重。三种入口都对同一份输入数据求解。

## 使用自己的最佳拟合

**自己的 RN 最佳点**可以写成与 `validation/group36-input.json` 相同的 JSON。字段 `schema` 取 `periapsis-rn-fit-v1`。`model.family` 取 `RN`，`names` 给出参数顺序，`best` 给出该顺序上的最佳值，`bounds` 按参数名给出原拟合范围。`times` 是观测时刻，`xy_observed` 是对应的两维观测位置，`sigma` 是每分量的标准差（一个公共值或与位置等形状的数组），`chi2` 是最佳点的原始残差平方和，经同一权重标准化。`add_noise` 记录生成数据时是否加了噪声。选择原拟合里的值，尤其注意 `chi2` 与约化卡方的区别。

内置 RN 模型针对中性类时粒子、静态球对称外部、赤道面面积坐标观测和有两个不同转向点的束缚轨道。六个参数依次为 `M, q, rho0, drho_dt0, phi0, dphi_dt0`，其中 `q=|Q|/M`；角以弧度输入，初速度对坐标时求导。物理输入沿用轨道拟合采用的单位约定，即选择一致的质量、长度、时间单位，使固定参考常数 G₀ 与 c 的数值均为 1。正向轨道的进动是连续近心点间累积的方位角减去 2π。反向轨道采用相应的带符号定义。

**自己的轨道模型、天空投影或相关测量误差**可以走 Python 接口。使用者提供两个函数。一个返回与原拟合相同的白化残差，另一个返回给定参数下每径向周期的进动（弧度）。当协方差为 C=LLᵀ 时，白化残差可用 L⁻¹(预测−观测)。下面给出一个可直接运行、具有解析解的二参数例子。

```python
from math import sqrt
from periapsis_profile import FitProblem, profile_fit, write_report

fit = FitProblem(
    names=["a", "b"],
    best=[0, 0],
    bounds=[[-5, 5], [-5, 5]],
    residuals=lambda x: [x[0], (x[1] - 0.9*x[0])/sqrt(0.19)],
    advance=lambda x: x[0] - x[1],
    reference_chi2=0,
)
result = profile_fit(fit)
write_report(result, "report_external")
# 左右误差均为 sqrt(0.2) rad。
```

对一般模型，将两个示例函数换成原有的轨道函数即可。也可提供 `chi2=` 代替 `residuals=`。对于很大的基准卡方，优先提供白化残差，可逐分量稳定计算平方和的差。固定参数可以用相同的上、下界表示。已有不同搜索得到的候选参数可以通过 `profile_fit(fit, starts=[...])` 或 CLI 的 `--starts other_points.json` 传入，文件内容为与 `names` 顺序一致的向量列表。

如果数据已在兼容归档里而动力学由使用者实现，可以复用 `read_fit(...)` 与 `problem_from_observations(fit, predict=..., advance=...)`。后者为原数据恢复权重和参数范围，调用 `predict(按名字索引的参数, 时刻)` 与 `advance(按名字索引的参数)`。其他文件格式可以提供自己的读取函数 `factory(path) -> FitProblem`，通过 `--provider mymodule:factory` 调用。

## 读结果

- `profile.png` 展示横轴为每周期进动角（度）、纵轴为相对于最佳点的 Δχ²。阈值由 `--threshold` 指定，默认 1。
- `profile.csv` 保存每个固定进动角重新拟合得到的卡方、Δχ² 和其余参数的最优取值。`result.json` 保存源最佳点、两端点、可用的归档标识、两侧复核结果及数值设置。JSON 中角的单位统一为弧度。
- `lower/upper.status = crossing` 表示端点达到目标增量并已通过固定角反向拟合，`error_rad` 给出相对中心的正幅度。左右误差分别保留。参数范围先截住进动时，`boundary_limited` 记录到边界的距离；求解或复核证据不足时标记 `unresolved`。多分支计算应查看 `intervals`、`curve_segments` 和总体 `status`。CLI 返回 0 表示计算完成（可含边界截断），2 表示已写报告但仍有未验证部分，1 表示输入或执行错误。
- `coverage` 汇总搜索范围。`supplied_start_count` 统计输入的最佳点和全部附加起点。`explored_branch_count` 统计经局部优化、合并相近起点后，实际在阈值内追踪的参数分支。`complete` 的含义是这些分支的检查完成。程序将这些分支在进动轴上重叠或相接的区间合并，按弧度升序写入 `angle_intervals_rad`，其段数为 `interval_count`。总体状态为 `unresolved` 时这两项均为 `null`。参数空间其他位置仍可能有未探索的分支。

对给定角度 α，程序求所有满足 Δω(θ)=α 的候选参数中最低的 χ²。实现先在 χ²≤χ²min+c 的区域找进动的两个端点，再固定端点角度，从其他起点重新拟合全部可变参数，并在两侧取样生成曲线。雅可比只用于改善搜索坐标。所有阈值对应原始目标函数。默认数值复核容差为 0.03c，记录在报告中。对于独立的候选解盆地，可通过附加起点检查；有限的数值搜索只能验证已经探索到的分支。

内置 RN 入口用坐标时积分预测位置，并对每个候选点积分两个径向转向点之间的方位角得到进动。完成后以另一种位置积分器复算中心和端点的卡方。自定义模型可通过 `profile_fit(..., verification_problem=...)` 提供独立高精度的残差函数。程序保留原始测量权重；对采用人为参考 σ 的无噪声实验，结果应表述为该指定精度下的剖面宽度。Δχ²=1 在正则、模型与噪声设定适当的单个目标量问题中具有渐近的一标准差解释，跨理论拟合所得宽度以所用的拟合模型为条件。

需要独立核对进动角时，在命令行加 `--check-advance`，或调用 `profile_archive(..., check_advance=True)`。内置 RN 模型从同一初态积分固有时径向加速度，在连续两个近心点读取展开的方位角。只对中心和有参数解的端点作这项额外计算。角度差的容许值默认为 `1e-8` 弧度与最窄可用半宽的 1% 中的较小值。结果中 `diagnostics.independent_advance` 逐点给出有符号差和通过状态。中心复核失败使两侧误差无效，单个端点失败使相应一侧无效。外部模型可在 `FitProblem(..., independent_advance=...)` 中提供接受参数向量的独立算法，再调用 `profile_fit(..., check_advance=True)`。
