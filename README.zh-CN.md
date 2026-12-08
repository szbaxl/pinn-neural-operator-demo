# PINN 与神经算子逆问题实践 Demo

用一维非线性扩散反应方程练习 PINN、DeepONet 和条件归一化流。内容包括正向求解、稀疏观测参数识别、后验估计、源函数设计和测量点选择。当前逆问题实验支持不同数量和位置的观测。

[英文说明](README.md) · [模型与方法](docs/methods.md) · [安装与运行](docs/reproduce.md) · [实验结果](results/benchmark.md)

![正向与逆问题结果](figures/overview.png)

## 模型

在无量纲空间和时间 `x,t ∈ [0,1]` 上求解：

```math
u_t = D u_{xx} - k u^3 + s(x)\,[1+0.5\sin(2\pi t)],
\qquad u(0,t)=u(1,t)=u(x,0)=0.
```

`D` 为扩散系数，`k` 为反应系数，源函数 `s(x)` 由三个系数控制。正向任务根据参数和源函数预测场；逆问题根据少量观测和已知源函数识别 `(D,k)`。

## 内容

| 任务 | 方法 | 文档与结果 |
|---|---|---|
| 正向预测 | DeepONet，比较数据损失与附加 PDE 残差 | [方法](docs/methods.md)、[结果](results/benchmark.md) |
| 可变观测布局反演 | 掩码集合编码器与物理正则化 DeepONet 解码器 | [方法](docs/variable-sensors.md)、[三种子实验](results/variable-sensors.md) |
| 固定布局反演与逐例拟合 | 原有逆编码器或 PINN | [方法](docs/deterministic-inverse.md)、[结果](results/deterministic-inverse.md) |
| 贝叶斯反演 | 二维网格积分与数值锚点偏差校正 | [方法](docs/methods.md)、[结果](results/benchmark.md) |
| 条件后验采样 | Conditional RealNVP | [方法](docs/conditional-generation.md)、[结果](results/conditional-generation.md) |
| 逆向设计 | 通过 DeepONet 优化源函数，再回代数值求解器 | [结果](results/benchmark.md) |
| 测量点规划 | 基于参数灵敏度的贪心选择 | [方法](docs/sensor-design.md)、[结果](results/sensor-design.md) |

算子模型采用 DeepONet 的分支/主干结构，并加入 PDE 残差。原始 PINO 使用的 FNO 是另一种架构。

## 可变观测布局

集合编码器同时读取坐标和测量值，用掩码处理不同长度的观测，并以均值和最大值聚合。它估计的参数进入场解码器，PDE 损失可同时更新两部分。

实验使用三个训练种子，对照有无额外 PDE 损失，评估未见过的 8/20 点布局、两档噪声，以及 32 点和仅含后期观测的压力场景。数值最小二乘和逐例 PINN 使用相同的观测做小规模对照。具体设置、误差和适用范围见[结果报告](results/variable-sensors.md)。

在 20 点、噪声标准差 0.01 的条件下，三种子平均场误差为 2.43%，按参数区间归一化的参数 RMSE 为 14.78%。额外 PDE 损失降低了方程残差，但这组实验没有显示参数精度收益。

![可变观测布局逆问题实验](figures/variable_sensors.png)

核心代码：[集合编码器](src/opentwin/sensor_inverse.py)、[训练流程](src/opentwin/train_sensor_inverse.py)、[对照实验](src/opentwin/sensor_inverse_benchmark.py)、[不变性与梯度验证](tests/test_sensor_inverse.py)。

## 安装

建议使用 Python 3.12 和独立环境，CPU 即可运行。

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q
```

## 运行

基础实验包含正向训练、逐例 PINN、网格后验和源函数优化：

```bash
python -m opentwin.experiment --output outputs/benchmark
```

使用仓库中的权重直接预测参数，或为当前观测重新拟合一个 PINN：

```bash
python -m opentwin.solve_inverse --method operator --observations results/observations.npz --source 2.1 0.15 -0.12 --sigma 0.01 --verify --output outputs/operator_inverse.npz
python -m opentwin.solve_inverse --method pinn --observations results/observations.npz --source 2.1 0.15 -0.12 --steps 3000 --verify --output outputs/pinn_inverse.npz
```

两种方法都输出参数点估计和重建场。逆算子的离线训练使用合成参数标签；逐例 PINN 只使用当前观测和 PDE。`--verify` 会额外调用数值求解器检查估计结果。

使用十二个测量点直接预测参数：

```bash
python -m opentwin.solve_inverse --method set-operator --observations results/variable_sensors/example_observations.npz --source 2.1 0.15 -0.12 --sigma 0.01 --verify --output outputs/set_inverse.npz
```

这个接口接收任意顺序的坐标和观测值，并输出测点数量、坐标、源函数和噪声是否处于训练范围。训练测点数为 4–24；超出范围时仍可计算，但不能据此认为泛化已经得到验证。

生成条件后验样本：

```bash
python -m opentwin.sample_posterior --observations results/posterior.npz --source 2.1 0.15 -0.12 --sigma 0.01 --samples 10000 --output outputs/generated_posterior.npz
```

选择八个测量点：

```bash
python -m opentwin.plan_sensors --method neural --source 2.1 0.15 -0.12 --budget 8 --output outputs/sensor_plan.json
```

原有逆编码器和条件流要求固定的 20 点观测布局；集合编码器和逐例 PINN 可以使用其他位置的观测。详细训练命令见[复现指南](docs/reproduce.md)。

## 范围

数据全部由无量纲的一维方程生成。若用于电化学器件，需要替换物理方程，并补充单位、材料参数和实验标定。

当前源函数属于三个系数控制的子空间，后验只含两个未知量，可变观测布局实验使用三个训练种子，其他早期实验使用单个训练种子。部分测试中 PDE 残差下降但参数误差没有改善，代理误差也会影响后验和逆向设计，具体结果保留在各项报告中。

代码、模型权重、训练记录和数值数组分别位于 `src/`、`artifacts/` 和 `results/`。[开发日志](docs/development-log.md)记录功能变更。
