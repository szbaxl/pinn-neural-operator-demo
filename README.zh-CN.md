# PINN 与神经算子逆问题实践 Demo

用一维非线性扩散反应方程练习 PINN、DeepONet 和条件归一化流。内容包括正向求解、稀疏观测参数识别、后验估计、源函数设计和测量点选择。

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
| 确定性参数识别 | 逐例 PINN，或观测编码器加 DeepONet 解码器 | [方法](docs/deterministic-inverse.md)、[结果](results/deterministic-inverse.md) |
| 贝叶斯反演 | 二维网格积分与数值锚点偏差校正 | [方法](docs/methods.md)、[结果](results/benchmark.md) |
| 条件后验采样 | Conditional RealNVP | [方法](docs/conditional-generation.md)、[结果](results/conditional-generation.md) |
| 逆向设计 | 通过 DeepONet 优化源函数，再回代数值求解器 | [结果](results/benchmark.md) |
| 测量点规划 | 基于参数灵敏度的贪心选择 | [方法](docs/sensor-design.md)、[结果](results/sensor-design.md) |

算子模型采用 DeepONet 的分支/主干结构，并加入 PDE 残差。原始 PINO 使用的 FNO 是另一种架构。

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

生成条件后验样本：

```bash
python -m opentwin.sample_posterior --observations results/posterior.npz --source 2.1 0.15 -0.12 --sigma 0.01 --samples 10000 --output outputs/generated_posterior.npz
```

选择八个测量点：

```bash
python -m opentwin.plan_sensors --method neural --source 2.1 0.15 -0.12 --budget 8 --output outputs/sensor_plan.json
```

训练好的逆编码器和条件流要求固定的 20 点观测布局；逐例 PINN 可以使用其他位置的观测。详细训练命令见[复现指南](docs/reproduce.md)。

## 范围

数据全部由无量纲的一维方程生成。若用于电化学器件，需要替换物理方程，并补充单位、材料参数和实验标定。

当前源函数属于三个系数控制的子空间，后验只含两个未知量，实验使用单个训练种子。部分测试中 PDE 残差下降但参数误差没有改善，代理误差也会影响后验和逆向设计，具体结果保留在各项报告中。

代码、模型权重、训练记录和数值数组分别位于 `src/`、`artifacts/` 和 `results/`。[开发日志](docs/development-log.md)记录功能变更。
