# PINN 与神经算子逆问题实践 Demo

从稀疏观测恢复非线性扩散反应方程的物理参数。主流程包括可变长度观测编码、PDE 灵敏度方程、带边界约束的数值修正，以及独立回代和失败案例分析。

[英文说明](README.md) · [代码导读](docs/implementation.md) · [数学推导](docs/refinement.md) · [参数恢复实验](results/refinement.md)

## 先运行仓库中的案例

建议使用 Python 3.12。创建并激活独立环境后执行：

```bash
python -m pip install "torch>=2.2,<3" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
python -m opentwin.verify_release
python -m pytest -q
```

核验命令会重新加载六份集合模型，复算已记录的预测和误差，检查优化轨迹，并对仅含测量值和已知条件的案例做参数反演。它使用仓库自带的权重和数据，CPU 即可运行，报告写入 `outputs/release_audit.json`。

```bash
python scripts/check_wheel.py
```

这个检查会离线构建 wheel，在新目录安装，从空工作目录启动隔离 Python，确认导入的是安装包后再运行核验。数值依赖复用当前环境；案例与权重通过明确的仓库路径读取。

## 主要实现

| 部分 | 代码与验证 |
|---|---|
| 可变观测集合 | [共享点编码与掩码聚合](src/opentwin/sensor_inverse.py)，验证顺序不变性、填充和梯度传递 |
| PDE 参数导数 | [联立求解状态与灵敏度方程](src/opentwin/sensitivities.py)，用解析极限、网格收敛和独立差分检验 |
| 有界优化 | [活跃面枚举、SVD 最小二乘、阻尼与回溯](src/opentwin/refinement.py)，保留边界回归案例 |
| 控制变量实验 | [相同观测下比较学习初值、中点初值和 SciPy 参考](src/opentwin/refinement_study.py) |
| 可复现交付 | [数值与权重核验](src/opentwin/verify_release.py)、[安装包核验](scripts/check_wheel.py)和自动检查 |

当前未知量只有扩散系数 `D` 和反应系数 `k`，源函数及噪声水平已知。数值优化在参数区间归一化后的坐标中进行，输出停止原因、残差、局部秩和边界状态。推导、实现选择和适用范围见[代码导读](docs/implementation.md)。

## 实验能说明什么

同一批 64 个物理案例分别测试五种观测条件，共 320 次修正。自写优化器在 40 个抽样参考检查中的目标函数值与 SciPy 解一致；全部修正的拟合目标均未增加。

20 点、噪声标准差 0.01 时，归一化参数 RMSE 从 14.19% 降至 10.09%，数值回代场误差从 1.65% 降至 0.51%。8 点、噪声标准差 0.03 时，参数 RMSE 反而从 18.65% 升至 22.60%，尽管观测拟合和场误差有所改善。

报告保留了误差变差、参数触及边界和达到迭代预算的情况，并展示一个按明确规则选出的失败案例、代价曲面和迭代路径。它们帮助区分优化器错误、观测信息不足与噪声引起的估计偏差。

![参数恢复与失败案例](figures/refinement.png)

## 导出参数和场

```bash
python -m opentwin.solve_inverse --method set-operator --observations results/variable_sensors/example_observations.npz --source 2.1 0.15 -0.12 --sigma 0.01 --refine --verify --output outputs/refined_inverse.npz
```

去掉 `--refine` 可直接使用神经网络预测。加入修正时，最终场由修正后的参数重新数值求解，避免参数已更新但场仍来自旧估计。输出用 `field_backend` 区分计算方式。

## 其他实验与范围

原有项目还包括 [DeepONet 正向学习](docs/methods.md)、[逐例 PINN](docs/deterministic-inverse.md)、[条件后验生成](docs/conditional-generation.md)和[测量点规划](docs/sensor-design.md)。[三种子实验](results/variable-sensors.md)比较集合模型的训练稳定性和额外 PDE 损失。

所有数据均为无量纲一维方程的合成数据。集合编码器使用合成参数标签训练；数值修正是确定性反演，没有输出后验或校准置信区间。优化实验复用了已有案例来检查求解器，不作为全新的机器学习测试集。真实器件应用仍需替换物理模型并进行实验标定。

详细复现命令见[运行指南](docs/reproduce.md)，变更见[开发日志](docs/development-log.md)。
