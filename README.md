# PINN & Neural Operator Demo

PINNs, DeepONet and conditional flows for a one-dimensional diffusion–reaction equation. The current inverse study learns from unordered measurements at varying locations, alongside fixed-layout inversion, posterior estimation, source design and measurement placement.

[中文](README.zh-CN.md) · [Methods](docs/methods.md) · [Setup and commands](docs/reproduce.md) · [Results](results/benchmark.md)

![Forward and inverse results](figures/overview.png)

## Problem

All variables are dimensionless, with `x,t ∈ [0,1]`:

```math
u_t = D u_{xx} - k u^3 + s(x)\,[1+0.5\sin(2\pi t)],
\qquad u(0,t)=u(1,t)=u(x,0)=0.
```

The source has three coefficients. DeepONet takes 17 source samples and `(D,k)` as inputs and predicts `u(x,t)` at query coordinates. Inverse methods use measured values of `u` and a known source to estimate `(D,k)`.

## Examples

| Task | Method | Details |
|---|---|---|
| Forward solution | DeepONet with data loss and optional PDE residual | [Model](docs/methods.md), [results](results/benchmark.md) |
| Variable-layout inversion | Masked set encoder and physics-regularized DeepONet decoder | [Methods](docs/variable-sensors.md), [three-seed study](results/variable-sensors.md) |
| Fixed-layout inversion and per-case fitting | Trained inverse encoder or PINN | [Methods](docs/deterministic-inverse.md), [results](results/deterministic-inverse.md) |
| Bayesian inversion | Grid quadrature with a numerical-anchor correction | [Methods](docs/methods.md), [results](results/benchmark.md) |
| Posterior sampling | Conditional RealNVP | [Methods](docs/conditional-generation.md), [results](results/conditional-generation.md) |
| Source design | Bounded optimization through DeepONet, checked with the PDE solver | [Methods](docs/methods.md), [results](results/benchmark.md) |
| Measurement placement | Greedy sensitivity-based selection | [Methods](docs/sensor-design.md), [results](results/sensor-design.md) |

The operator uses a branch/trunk DeepONet architecture with a physics residual. The original FNO-based PINO is a related method, rather than the architecture used here.

## Variable observation layouts

The set encoder reads `(x,t,value)` observations, a known source and noise level. It supports batches with different observation counts using masked mean/max pooling. Predicted parameters feed the field decoder; the PDE loss sends gradients through both networks.

The study compares two continuation losses over three training seeds, unseen 8/20-point layouts, two noise levels, 32-point and late-time stress cases, and matched numerical/PINN inversions. [Results and limits](results/variable-sensors.md).

At 20 points and sigma 0.01, mean field L2 error is 2.43% and normalized parameter RMSE is 14.78%. The extra PDE term lowers the residual without a parameter-accuracy gain in these runs.

![Variable-layout inverse study](figures/variable_sensors.png)

Read the [model and masking](src/opentwin/sensor_inverse.py), [data generation](src/opentwin/sensor_inverse_data.py), [training](src/opentwin/train_sensor_inverse.py), [matched benchmark](src/opentwin/sensor_inverse_benchmark.py) and [invariance/gradient tests](tests/test_sensor_inverse.py).

## Setup

Python 3.12; CPU is sufficient.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q
```

## Run

The base experiment trains the forward operators and inverse PINN, computes the grid posterior, and optimizes the source:

```bash
python -m opentwin.experiment --output outputs/benchmark
```

Saved weights are in `artifacts/`. Forward prediction:

```bash
python -m opentwin.predict --checkpoint artifacts/operator.pt --parameters 0.07 1.8 2.1 0.15 -0.12 --output outputs/prediction.npz
```

Point parameter estimates, using either the trained inverse operator or a new per-case PINN fit:

```bash
python -m opentwin.solve_inverse --method operator --observations results/observations.npz --source 2.1 0.15 -0.12 --sigma 0.01 --verify --output outputs/operator_inverse.npz
python -m opentwin.solve_inverse --method pinn --observations results/observations.npz --source 2.1 0.15 -0.12 --steps 3000 --verify --output outputs/pinn_inverse.npz
```

Use twelve observations with the variable-layout model:

```bash
python -m opentwin.solve_inverse --method set-operator --observations results/variable_sensors/example_observations.npz --source 2.1 0.15 -0.12 --sigma 0.01 --verify --output outputs/set_inverse.npz
```

Posterior samples from the conditional flow:

```bash
python -m opentwin.sample_posterior --observations results/posterior.npz --source 2.1 0.15 -0.12 --sigma 0.01 --samples 10000 --output outputs/generated_posterior.npz
```

Plan eight measurements:

```bash
python -m opentwin.plan_sensors --method neural --source 2.1 0.15 -0.12 --budget 8 --output outputs/sensor_plan.json
```

The original inverse encoder and conditional flow require the fixed 20-point layout. The set encoder is trained on 4–24 points in the declared coordinate window; inference reports domain flags. The per-case PINN accepts other point layouts. `--verify` adds a numerical replay of the estimated parameters.

## Results and scope

All datasets are synthetic. The model is a transport–reaction example; applying it to a device would require the appropriate governing equations, units and experimental calibration.

The forward comparison uses matched continuation steps, with extra derivative work in the physics branch. Tests include finer-grid evaluation, lower-diffusivity cases and numerical replay of inverse designs. The raw surrogate likelihood distorts the reference posterior; the report compares this error with numerical-anchor correction and the separately trained conditional flow.

Training covers a three-coefficient source family and two physical unknowns. The inverse encoder has bounded outputs, and the lower-D test lies outside those bounds. The variable-layout study uses three training seeds; earlier studies use one. See [scope and next steps](docs/research-scope.md) for remaining work.

## Files

- `src/opentwin/`: solvers, models, training scripts and command-line tools.
- `tests/`: numerical, autodiff and model checks.
- `artifacts/`: weights and checksums.
- `results/`: metrics, histories and numerical arrays.
- `figures/`: plots generated from the saved results.
- `docs/`: methods, reproduction steps and [development log](docs/development-log.md).

## References

[DeepONet](https://arxiv.org/abs/1910.03193) · [PINO](https://arxiv.org/abs/2111.03794) · [PINNs](https://maziarraissi.github.io/PINNs/) · [Real NVP](https://arxiv.org/abs/1605.08803)

MIT license. No external pretrained weights are included.
