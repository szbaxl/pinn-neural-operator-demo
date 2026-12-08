# PINN & Neural Operator Demo

Learning-assisted inverse problems for a nonlinear diffusion–reaction equation. The main workflow combines an unordered observation encoder, tangent-linear PDE sensitivities and a bounded numerical solver to recover physical parameters from sparse measurements.

[中文](README.zh-CN.md) · [Implementation guide](docs/implementation.md) · [Derivation](docs/refinement.md) · [Recovery results](results/refinement.md)

## Run and inspect

Use Python 3.12 and a virtual environment. Activate it with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in a POSIX shell after creating it:

```bash
python -m venv .venv
```

Then install and check the shipped experiment:

```bash
python -m pip install "torch>=2.2,<3" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
python -m opentwin.verify_release
python -m pytest -q
```

The audit runs on CPU using tracked weights and data. It reloads all six set-model checkpoints, recomputes their results, checks the numerical optimization histories and solves a measurement-only inverse case. Its JSON report is saved under `outputs/`.

To check the installed distribution separately:

```bash
python scripts/check_wheel.py
```

This builds a wheel offline, installs it to a fresh directory and imports it from an empty working directory under `python -I`. The check reuses installed numerical dependencies and reads tracked assets through an explicit repository path.

## Main problem

All variables are dimensionless, with `x,t ∈ [0,1]`:

```math
u_t = D u_{xx} - k u^3 + s(x)[1+0.5\sin(2\pi t)],
\qquad u(0,t)=u(1,t)=u(x,0)=0.
```

The source `s(x)` has three known coefficients. Observations contain coordinates and noisy field values. The unknowns are diffusivity `D` and reaction coefficient `k`.

```mermaid
flowchart LR
    A[Coordinates and measurements] --> B[Masked set encoder]
    B --> C[Initial D and k]
    C --> D[Bounded PDE refinement]
    D --> E[Final parameters and numerical replay]
    D --> F[Misfit, rank, bounds and stop reason]
```

The set encoder supports unordered, variable-length observation sets. Its parameters are trained using synthetic labels. Optional refinement uses the governing equation and known source/noise; generating D/k values are used only for evaluation.

## Implementation map

| Component | Code | Verification |
|---|---|---|
| Batched inverse model | [Masked set encoder and DeepONet decoder](src/opentwin/sensor_inverse.py) | [Permutation, padding, gradient and CLI tests](tests/test_sensor_inverse.py) |
| PDE derivatives | [Coupled state/tangent equations and sparse Jacobian](src/opentwin/sensitivities.py) | [Analytic limit, mesh convergence and finite differences](tests/test_refinement.py) |
| Numerical inversion | [Active-face damped Gauss–Newton, SVD solves and backtracking](src/opentwin/refinement.py) | [Independent linear-solver comparison and boundary regression](tests/test_refinement.py) |
| Controlled experiment | [Learned/midpoint starts and SciPy reference](src/opentwin/refinement_study.py) | [Per-case arrays, traces and failure analysis](results/refinement.md) |
| Distribution check | [Artifact audit](src/opentwin/verify_release.py), [wheel check](scripts/check_wheel.py) | [GitHub Actions](.github/workflows/tests.yml) |

The numerical decisions and their limits are explained in the [implementation guide](docs/implementation.md). The bounded solver is intended for 1–4 unknowns; the PDE wrapper currently infers two.

## Measured behavior

The recovery study uses 64 physical cases under five observation conditions. The selected neural checkpoint is fixed by validation. Parameter RMSE is normalized by the physical parameter interval widths. Both field columns use the same finer numerical model.

| Observation condition | Parameter RMSE, initial → refined | Numerical field L2, initial → refined |
|---|---:|---:|
| 20 points, sigma 0.01 | 14.19% → 10.09% | 1.65% → 0.51% |
| 8 points, sigma 0.03 | 18.65% → 22.60% | 2.88% → 2.42% |

The custom optimizer agrees with SciPy's reference objective on all 40 sampled reference checks. The fitting objective decreases or stays unchanged in all 320 refinements. Higher-noise cases show why a better measurement fit can still worsen parameter recovery. The [report](results/refinement.md) retains those cases, active-bound diagnostics and the budget-limited run.

![Parameter recovery and failure analysis](figures/refinement.png)

## Export a solution

The shipped [case manifest](examples/sparse_inverse.json) points to twelve observations and records the known source/noise. It contains no physical-parameter labels.

```bash
python -m opentwin.solve_inverse --method set-operator --observations results/variable_sensors/example_observations.npz --source 2.1 0.15 -0.12 --sigma 0.01 --refine --verify --output outputs/refined_inverse.npz
```

Remove `--refine` for direct neural prediction. Refinement writes initial/final parameters, a numerically reconstructed field, accepted iterates, work counts and local rank/bound diagnostics. `field_backend` identifies how the exported field was computed.

## Reproduce the comparisons

```bash
python -m opentwin.refinement_study --output outputs/refinement
python -m opentwin.refinement_report --results outputs/refinement
```

The separate neural study compares extra PDE regularization across three training seeds, observation counts, noise levels and layout changes. [Methods](docs/variable-sensors.md), [results](results/variable-sensors.md) and [commands](docs/reproduce.md) include its full training protocol.

## Other experiments

| Task | Method | Details |
|---|---|---|
| Forward prediction | DeepONet with optional PDE residual | [Methods](docs/methods.md), [results](results/benchmark.md) |
| Fixed-layout inversion and per-case fitting | Observation encoder or PINN | [Methods](docs/deterministic-inverse.md), [results](results/deterministic-inverse.md) |
| Posterior estimation | Grid quadrature, numerical-anchor correction and conditional RealNVP | [Methods](docs/conditional-generation.md), [results](results/conditional-generation.md) |
| Source design | Optimization through DeepONet and numerical replay | [Results](results/benchmark.md) |
| Measurement placement | Greedy selection using parameter sensitivities | [Methods](docs/sensor-design.md), [results](results/sensor-design.md) |

The original inverse encoder and flow require their fixed 20-point layout. The set encoder is trained on 4–24 points in a declared coordinate window and reports domain flags. Neither those flags nor numerical refinement provide uncertainty intervals. The architecture uses DeepONet; the original FNO-based PINO is a related architecture.

## Scope and files

All data is synthetic and the source/noise family is known. A device application requires its own governing equations, dimensional parameters and experimental validation. The refinement cases were reused for solver development, so they are descriptive comparisons rather than a new untouched ML benchmark. See [scope](docs/research-scope.md).

Code is under `src/opentwin/`, checks under `tests/`, weights under `artifacts/`, and metrics/arrays under `results/`. Generated runs are ignored under `outputs/`. [Methods and reproduction](docs/reproduce.md) and the [changelog](docs/development-log.md) record the implementation.

[DeepONet](https://arxiv.org/abs/1910.03193) · [Deep Sets](https://arxiv.org/abs/1703.06114) · [PINO](https://arxiv.org/abs/2111.03794) · [PINNs](https://maziarraissi.github.io/PINNs/) · [Real NVP](https://arxiv.org/abs/1605.08803)

MIT license. No external pretrained weights are included.
