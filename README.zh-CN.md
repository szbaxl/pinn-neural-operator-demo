# PINN 与神经算子逆问题实践 Demo

这是一个用于练习 PINN、DeepONet 和 PDE 逆问题方法的技术实践项目。它以非线性扩散反应方程为载体，把**数值仿真 → 算子学习 → 稀疏观测参数识别 → 后验推断 → 逆向设计**连成一套可运行、可检查的实验。

它与电化学神经形态器件课题契合的是方法链：PDE 约束、神经网络代理、稀疏测量、物理参数后验与逆向设计。没有把简化扩散方程包装成真实器件仿真。

![完整实验结果](figures/overview.png)

## 已实现的技术

- **数值参考模型**：二阶空间差分、隐式 BDF 时间积分、解析稀疏 Jacobian，并通过线性解析解与网格加密检查。
- **DeepONet 算子模型**：分支网络读取源函数采样及物理参数，主干网络读取查询坐标，可以输出不同空间、时间分辨率的场。
- **物理约束算子学习**：在数据监督之外，加入自动微分得到的 PDE 残差；与相同初始权重、相同后续训练步数的数据驱动模型比较。
- **反问题 PINN**：仅使用 20 个带噪声的时空观测点，同时学习场和两个未知物理参数。
- **贝叶斯反演与偏差校正**：计算扩散系数和反应系数的二维后验；用 81 个预先选定的数值求解点校正代理偏差，再与完整数值参考后验比较。校正拟合不使用其余参考点。
- **条件生成后验模型**：已训练 Conditional RealNVP，根据 20 个带噪观测、已知源函数和噪声水平，直接把高斯随机噪声变成 `(D,k)` 参数后验样本。包含数值后验对照、128 个留出仿真条件下的覆盖率诊断和独立 PDE 回代。
- **可微逆向设计**：优化源函数，使目标传感器响应匹配指定轨迹；把设计结果回代更细网格的数值求解器验证。

## 不使用贝叶斯推断的逆问题预测

新增了两种独立的确定性接口：

- **物理约束逆算子**：观测编码器直接预测 `(D,k)`，再由可微 DeepONet 重建场；离线训练同时使用合成参数标签、观测重建误差和 PDE 残差。新案例不需要后验采样或逐例优化。
- **逐例逆问题 PINN**：仅用当前案例的观测和 PDE，同时优化场与参数；不需要真实参数标签或生成模型，但每个新案例需要重新优化。

```bash
python -m opentwin.solve_inverse --method operator --observations results/observations.npz --source 2.1 0.15 -0.12 --sigma 0.01 --verify --output outputs/operator_inverse.npz
python -m opentwin.solve_inverse --method pinn --observations results/observations.npz --source 2.1 0.15 -0.12 --steps 3000 --verify --output outputs/pinn_inverse.npz
```

两者都输出确定性的参数估计和重建场，不输出后验区间。`--verify` 会额外调用数值求解器检查估计能否解释观测。方法、训练标签使用情况与限制见[非贝叶斯逆问题说明](docs/deterministic-inverse.md)，实际误差见[实验报告](results/deterministic-inverse.md)。

这里实现的是受 PINO 思路启发的物理约束 DeepONet，并不是原始 FNO-PINO 的复刻。DeepONet 学习一族方程的解算子；PINN 处理单个观测条件下的参数反演，两者的任务有明确区别。

## 运行

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python -m opentwin.experiment --output outputs/benchmark
```

完整安装和推理命令见 [英文说明](README.md) 与[复现指南](docs/reproduce.md)。[实验报告](results/benchmark.md)保留了实际结果和局限，不只展示最好看的指标。

条件生成部分的[方法与接口说明](docs/conditional-generation.md)、[实测结果](results/conditional-generation.md)和权重也已上传。它是实际训练的条件密度模型，生成新样本时不需要计算后验网格；目前固定观测位置，尚未实现条件扩散模型或任意观测布局。

```bash
python -m opentwin.sample_posterior --observations results/posterior.npz --source 2.1 0.15 -0.12 --sigma 0.01 --samples 10000 --output outputs/generated_posterior.npz
```

## 研究边界

项目使用无量纲的一维扩散反应模型，数据全部合成。它没有描述离子迁移、电势耦合、界面电化学或铁电极化，未通过真实实验数据验证。源函数属于三个系数控制的有限维子空间，贝叶斯后验也只包含两个未知量。

这是一套比普通教学示例更完整的研究原型，仍需要多随机种子、真实数据和更复杂的物理模型才能支持论文级结论。PDE 残差变小不等于真实系统误差被严格控制；代理预测准确也不自动保证后验和逆向设计准确。

## 测量点规划与参数可辨识性扩展

新增了基于参数灵敏度的自动布点：在采集数据前，从候选时空位置中选出固定数量的测量点，并检查这些观测能否更好地区分扩散系数与反应系数。包含独立数值灵敏度校验、216 次带噪数值反演和三种布局的 PINN 集成验证。

```bash
python -m opentwin.plan_sensors --method neural --source 2.1 0.15 -0.12 --budget 8 --output outputs/sensor_plan.json
```

在相同 8 个测量点预算下，重复数值反演中 D、k 的 RMSE 分别下降约 49% 和 54%；PINN 单次结果没有在所有指标上改善，报告保留了这一限制。[方法说明](docs/sensor-design.md)、[实测结果](results/sensor-design.md)、[开发日志](docs/development-log.md)。
