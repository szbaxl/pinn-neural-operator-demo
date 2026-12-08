# PINN & Neural Operator Demo

Examples of PINNs, DeepONet and conditional flows for a one-dimensional diffusion–reaction equation. The exercises cover forward prediction, parameter identification from sparse measurements, posterior estimation, source design and measurement placement.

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
| Parameter identification | Per-case PINN or trained inverse encoder with a DeepONet decoder | [Methods](docs/deterministic-inverse.md), [results](results/deterministic-inverse.md) |
| Bayesian inversion | Grid quadrature with a numerical-anchor correction | [Methods](docs/methods.md), [results](results/benchmark.md) |
| Posterior sampling | Conditional RealNVP | [Methods](docs/conditional-generation.md), [results](results/conditional-generation.md) |
| Source design | Bounded optimization through DeepONet, checked with the PDE solver | [Methods](docs/methods.md), [results](results/benchmark.md) |
| Measurement placement | Greedy sensitivity-based selection | [Methods](docs/sensor-design.md), [results](results/sensor-design.md) |

The operator uses a branch/trunk DeepONet architecture with a physics residual. The original FNO-based PINO is a related method, rather than the architecture used here.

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

Posterior samples from the conditional flow:

```bash
python -m opentwin.sample_posterior --observations results/posterior.npz --source 2.1 0.15 -0.12 --sigma 0.01 --samples 10000 --output outputs/generated_posterior.npz
```

Plan eight measurements:

```bash
python -m opentwin.plan_sensors --method neural --source 2.1 0.15 -0.12 --budget 8 --output outputs/sensor_plan.json
```

The inverse encoder and flow require the fixed 20-point layout. The per-case PINN accepts other point layouts. `--verify` adds a numerical replay of the estimated parameters.

## Results and scope

All datasets are synthetic. The model is a transport–reaction example; applying it to a device would require the appropriate governing equations, units and experimental calibration.

The forward comparison uses matched continuation steps, with extra derivative work in the physics branch. Tests include finer-grid evaluation, lower-diffusivity cases and numerical replay of inverse designs. The raw surrogate likelihood distorts the reference posterior; the report compares this error with numerical-anchor correction and the separately trained conditional flow.

Training covers a three-coefficient source family and two physical unknowns. The inverse encoder has bounded outputs, and the lower-D test lies outside those bounds. Current experiments use one training seed. See [scope and next steps](docs/research-scope.md) for remaining work.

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
