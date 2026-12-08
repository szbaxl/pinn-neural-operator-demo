# Setup and reproduction

## Environment

Use Python 3.12 and a virtual environment. Scripts use CPU and two PyTorch threads.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
python -m pytest -q
```

The recorded runs used NumPy 1.26.4, SciPy 1.13.1, PyTorch 2.12.0 CPU and Matplotlib 3.9.2. If a mixed Conda environment reports duplicate OpenMP runtimes, use a clean environment with pip NumPy/SciPy wheels instead of setting `KMP_DUPLICATE_LIB_OK`.

## Release and recovery checks

```bash
python -m opentwin.verify_release
python scripts/check_wheel.py
python -m opentwin.refinement_study --output outputs/refinement
python -m opentwin.refinement_report --results outputs/refinement
```

The audit checks tracked artifacts and recomputes results with the shipped models. The wheel check imports an installed distribution from an empty working directory. The recovery study compares learned and midpoint starts with the same numerical solver and a separate SciPy reference. See [implementation](implementation.md), [derivation](refinement.md) and [results](../results/refinement.md).

## Base experiment

```bash
python -m opentwin.experiment --output outputs/benchmark
```

| Setting | Value |
|---|---:|
| Seed | 42 |
| Train / validation / test / OOD cases | 96 / 12 / 24 / 24 |
| Training field grid | 33 space × 21 time |
| Test field grid | 65 space × 41 time |
| Generating observation grid | 129 space nodes |
| Shared data fit | 1,500 optimizer steps |
| Each continuation | 2,000 steps |
| Physics weight | 0.02 |
| Inverse PINN | 3,000 steps, 20 observations |
| Observation noise standard deviation | 0.01 |
| Bayesian grid | 41 × 41 |

A short pipeline check:

```bash
python -m opentwin.experiment --train 8 --shared-steps 10 --steps 10 --pinn-steps 10 --posterior-grid 5 --output outputs/smoke
```

Those short training budgets test the workflow only. Dataset splits use separate seeds and Latin-hypercube sampling. The reference posterior evaluates a numerical solve at each grid point and prints progress.

## Saved forward model

```bash
python -m opentwin.predict --checkpoint artifacts/operator.pt --parameters 0.07 1.8 2.1 0.15 -0.12 --nx 129 --nt 81 --output outputs/prediction.npz
```

Output is `x`, `t`, `u[time,space]` and `parameters`. The command reports whether parameters fall within training bounds. It evaluates the neural operator without calling the numerical solver.

## Deterministic inverse models

```bash
python -m opentwin.train_inverse_operator --output outputs/inverse_operator
python -m opentwin.solve_inverse --method operator --observations results/observations.npz --source 2.1 0.15 -0.12 --sigma 0.01 --verify --output outputs/operator_inverse.npz
python -m opentwin.solve_inverse --method pinn --observations results/observations.npz --source 2.1 0.15 -0.12 --steps 3000 --verify --output outputs/pinn_inverse.npz
```

The operator loads `artifacts/inverse_operator.pt`. The PINN fits a new case. `results/observations.npz` contains coordinates and measurements; `--verify` adds numerical replay. See [deterministic methods](deterministic-inverse.md) for input ranges and loss functions.

## Variable-layout inverse study

```bash
python -m opentwin.train_sensor_inverse --output outputs/variable_sensors
python -m opentwin.sensor_inverse_report --results outputs/variable_sensors
python -m opentwin.solve_inverse --method set-operator --observations results/variable_sensors/example_observations.npz --source 2.1 0.15 -0.12 --sigma 0.01 --verify --output outputs/set_inverse.npz
```

The full run trains three seeds and both continuation branches, then evaluates matched numerical/PINN baselines. The cache rejects configuration changes; use a new output directory when changing case counts or data seed. [Methods](variable-sensors.md) include the short workflow command and the input contract. [Results](../results/variable-sensors.md) contain the measured comparison. Report generation also computes local numerical sensitivity and interpolation checks.

## Conditional flow

```bash
python -m opentwin.train_posterior --output outputs/conditional
python -m opentwin.sample_posterior --observations results/posterior.npz --source 2.1 0.15 -0.12 --sigma 0.01 --samples 10000 --output outputs/generated_posterior.npz
```

Training reuses a simulation cache if dataset sizes and seed match. Sampling loads `artifacts/conditional_flow.pt`. See [conditional estimation](conditional-generation.md) for layout and noise requirements.

## Measurement placement

```bash
python -m opentwin.plan_sensors --method neural --source 2.1 0.15 -0.12 --budget 8 --output outputs/sensor_plan.json
python -m opentwin.sensor_experiment --output outputs/sensor_design
```

The full comparison includes 216 numerical inverse fits and three PINN optimizations. Selected eight-point layouts feed the per-case PINN; learned encoders retain their 20-point contract. See [measurement placement](sensor-design.md).

## Output files

The base run writes `operator.pt`, `inverse_pinn.pt`, `training_data.npz`, `fields.npz`, `posterior.npz`, `design.npz`, `history.json`, `metrics.json` and figures. The NPZ files hold simulation parameters/fields, predictions, posterior grids, design responses and observations. Metrics include the configuration, versions, timings and training-file hash.

Weights and selected results are tracked in `artifacts/` and `results/`; environments and temporary outputs are ignored. Hashes identify saved files. Retraining may produce small differences across libraries or hardware.

## Checks

Tests cover the analytic linear limit, second-order spatial convergence, exact boundary/initial values, observation interpolation, autodiff PDE residuals, finite-difference sensitivities, flow Jacobians and inversion, posterior normalization, inverse-model gradients, rank deficiency and sensor selection. The correction test perturbs non-anchor reference rows to check that they do not enter the fit. CI runs these tests without retraining the experiments.
