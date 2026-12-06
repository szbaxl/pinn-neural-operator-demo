# Reproduction and saved-model use

## Installation

Use Python 3.12 in a clean virtual environment. The benchmark uses CPU and two PyTorch threads. No account, GPU, external dataset, model download or paid API is needed for training/inference.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS instead: source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
python -m pytest -q
```

If a mixed Windows/Conda environment reports duplicate OpenMP runtimes, use a clean environment with pip NumPy/SciPy wheels. Do not suppress a runtime conflict with `KMP_DUPLICATE_LIB_OK`. The local benchmark was run in an isolated project environment with NumPy 1.26.4, SciPy 1.13.1, PyTorch 2.12.0 CPU and Matplotlib 3.9.2.

## Full benchmark

```bash
python -m opentwin.experiment --output outputs/benchmark
```

Default configuration:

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

For a pipeline smoke run (its learned predictions are not a quality benchmark):

```bash
python -m opentwin.experiment --train 8 --shared-steps 10 --steps 10 --pinn-steps 10 --posterior-grid 5 --output outputs/smoke
```

Every split has an independent RNG seed. Latin-hypercube marginal stratification is implemented locally using shuffled strata; no overlapping windows or shared simulation cases cross splits. The train data is synthetic and generated afresh. The numerical reference posterior is the most expensive evaluation stage and emits progress messages.

## Artifacts

The full run produces:

- `operator.pt`: physics-informed operator weights, architecture dimensions and ordered parameter schema.
- `inverse_pinn.pt`: inverse PINN field/parameter weights and known source coefficients.
- `training_data.npz`: parameters, coordinates and full training fields.
- `fields.npz`: held-out reference/predicted fields and casewise errors.
- `posterior.npz`: parameter axes, four posterior masses, observation coordinates and measurements.
- `design.npz`: target, initial, predicted and independently replayed responses.
- `history.json`: optimizer-step histories for both operators and the PINN.
- `metrics.json`: configuration, package versions, numerical metrics, timings and training-file checksum.
- `overview.png`, `overview.svg`, `diagnostics.png`: generated figures.

Models and curated numeric results are versioned under `artifacts/` and `results/`. Download caches and Python environments are excluded. Hashes identify actual saved binary artifacts; they are not promises of bitwise-identical retraining across machines. Compare metrics within reasonable numerical tolerances when the BLAS backend or PyTorch version differs.

## Inference without retraining

```bash
python -m opentwin.predict --checkpoint artifacts/operator.pt --parameters 0.07 1.8 2.1 0.15 -0.12 --nx 129 --nt 81 --output outputs/prediction.npz
```

The `.npz` contains `x`, `t`, `u[time,space]` and `parameters`. The prediction command does not call the numerical solver. It reports whether parameters lie inside the training bounds; extrapolation can be evaluated but is not certified.

## Conditional generative model

The separately trained posterior generator is documented in [conditional-generation.md](conditional-generation.md). Reproduce its complete simulator/training/evaluation run with:

```bash
python -m opentwin.train_posterior --output outputs/conditional
```

Use the ready-to-load generator without retraining:

```bash
python -m opentwin.sample_posterior --observations results/posterior.npz --source 2.1 0.15 -0.12 --sigma 0.01 --samples 10000 --output outputs/generated_posterior.npz
```

## Deterministic inverse prediction

```bash
python -m opentwin.train_inverse_operator --output outputs/inverse_operator
python -m opentwin.solve_inverse --method operator --observations results/observations.npz --source 2.1 0.15 -0.12 --sigma 0.01 --verify --output outputs/operator_inverse.npz
python -m opentwin.solve_inverse --method pinn --observations results/observations.npz --source 2.1 0.15 -0.12 --steps 3000 --verify --output outputs/pinn_inverse.npz
```

The operator uses the included `artifacts/inverse_operator.pt`; the PINN fits a new case without loading it. `results/observations.npz` contains measurement coordinates and values only. Neither command calls a posterior estimator. See [non-Bayesian methods](deterministic-inverse.md) for the distinction between offline synthetic labels and per-case optimization.

## Tests

Tests cover the analytic linear limit, second-order spatial convergence, exact initial/boundary values, nonlinear solver observation consistency, declared source bounds, disjoint OOD diffusivity range, a manufactured autograd PDE residual, operator parameter sensitivities against finite differences, paired/shared forward consistency and posterior quadrature normalization. CI runs these invariants on CPU; it does not silently retrain the entire experiment.

The discrepancy-correction test also changes every non-anchor reference row and verifies that the correction prediction is unchanged, checking that benchmark-only reference data does not enter the fit.

## Sensor design and identifiability

```bash
python -m opentwin.plan_sensors --method neural --source 2.1 0.15 -0.12 --budget 8 --output outputs/sensor_plan.json
python -m opentwin.sensor_experiment --output outputs/sensor_design
```

The full study generates 216 numerical inverse fits and three PINN optimizations. See [sensor-design.md](sensor-design.md) for protocols and runtime scope. Eight-point layouts connect to the per-case PINN, not the fixed-20-point inverse encoder or conditional flow.
