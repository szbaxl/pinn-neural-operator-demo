# OpenTwin · Operator Learning & Physics-Informed Inference

**Learn a solution operator. Infer hidden physics. Verify an inverse design.**

A reproducible scientific machine-learning project combining **DeepONet**, **physics-informed operator training**, an **inverse PINN**, **Bayesian parameter inference** and **conditional generative posterior estimation**. A nonlinear diffusion-reaction system makes every result independently checkable without proprietary device data.

[中文](README.zh-CN.md) · [Methods](docs/methods.md) · [Reproduce](docs/reproduce.md) · [Measured benchmark](results/benchmark.md) · [Research scope](docs/research-scope.md)

**Conditional generation is implemented:** a trained conditional RealNVP maps noisy measurements, known source and known noise to posterior samples of `(D,k)`. See [method and sampling commands](docs/conditional-generation.md) and [measured generative results](results/conditional-generation.md).

**Deterministic inverse prediction is also implemented:** a trained physics-informed inverse operator predicts `(D,k)` directly, and a standalone inverse PINN solves a new measurement case through PDE-constrained optimization. Both operate without Bayesian inference. See [non-Bayesian methods and commands](docs/deterministic-inverse.md) and [measured point-inversion results](results/deterministic-inverse.md).

![Measured forward, inverse and design experiments](figures/overview.png)

## Measurement planning extension

Use parameter sensitivities to select informative observation coordinates before collecting data. The extension compares uniform, neural-sensitivity and numerical-sensitivity layouts at equal budgets, checks local identifiability, repeats deterministic inverse fits under noise, and runs selected layouts through the existing inverse PINN.

```bash
python -m opentwin.plan_sensors --method neural --source 2.1 0.15 -0.12 --budget 8 --output outputs/sensor_plan.json
```

[Method and CLI](docs/sensor-design.md) · [Measured study](results/sensor-design.md) · [Development log](docs/development-log.md)

## A complete experiment, with independent checks

| Component | Implemented method | Evidence |
|---|---|---|
| Numerical twin | Method of lines, second-order space stencil, implicit BDF, sparse Jacobian | Analytic linear limit and mesh refinement |
| Solution operator | Branch/trunk DeepONet maps a sampled source and physical parameters to a continuous field | Independent held-out parameter/source families |
| Physics-informed operator | Data loss plus autodifferentiated PDE residual at off-grid points | Matched-step data-only ablation; residual and field errors |
| Sparse parameter discovery | Inverse PINN jointly trains the field and bounded diffusivity/reaction parameters | 20 noisy point observations; known generating parameters |
| Deterministic inverse prediction | Observation encoder + differentiable DeepONet decoder + PDE loss | 128 unseen cases, matched continuation and independent numerical replay |
| Bayesian inverse problem | Two-dimensional quadrature + 81-anchor multi-fidelity correction | Corrected posterior checked against numerical-solver posterior |
| Conditional generative inference | Six-layer conditional RealNVP trained on numerical simulations | Numerical posterior comparison, 128-case coverage diagnostics and physical replay |
| Inverse source design | Autograd sensitivities and bounded L-BFGS-B | Optimized response replayed with a finer numerical solver |

**The distinction matters:** DeepONet learns a family of PDE solutions; the inverse PINN solves a single observation-conditioned problem. This is a physics-regularized DeepONet inspired by PINO, not a reproduction of the original FNO-based PINO architecture. No pretrained external weights are used.

## Physical problem

On dimensionless space and time `x,t ∈ [0,1]`:

```math
\partial_t u = D\,\partial_{xx}u - k u^3 + s(x)\,[1+0.5\sin(2\pi t)],
\qquad u(0,t)=u(1,t)=u(x,0)=0.
```

The source is a smooth positive three-coefficient function. Training varies both that source and `(D,k)`. The operator receives 17 samples of the source plus the two physical parameters, rather than a source-function identifier. Boundary and initial conditions are enforced by construction.

The system is a transport/reaction testbed. It does **not** represent a calibrated ionic transistor, Poisson–Nernst–Planck model, electrochemical interface or ferroelectric device. It exercises the transferable learning/inference workflow without inventing device fidelity.

## Run it

Use Python 3.12 and a clean environment; CPU is sufficient.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q
python -m opentwin.experiment --output outputs/benchmark
```

The full benchmark trains both operator branches and the inverse PINN, evaluates the numerical posterior, performs inverse design, and creates figures. Defaults are intentionally moderate: 96 training cases, 1,500 shared pretraining steps, 2,000 continuation steps per operator branch, 3,000 inverse PINN steps and a 41×41 posterior grid. See [reproduction details](docs/reproduce.md) for shorter runs and saved-model inference.

```bash
python -m opentwin.predict --checkpoint artifacts/operator.pt --parameters 0.07 1.8 2.1 0.15 -0.12 --output outputs/prediction.npz
```

## What makes the evaluation useful

- **Matched optimizer steps:** both operator variants begin from the same fitted weights and receive the same number of continuation steps. Physics training uses extra derivative computation; this is not equal wall-clock compute.
- **Unseen cases and a finer grid:** train labels use 33×21 space/time samples; evaluation uses 65×41, with independent parameter and source draws. OOD diffusivities lie strictly below the training range.
- **Posterior bias is visible:** a small forward error can still distort a sharp likelihood. Raw, error-inflated, anchor-corrected and numerical posteriors are compared. The anchor fit uses only preselected numerical rows; held-out reference rows are evaluation-only.
- **Designs are checked outside the neural network:** a 129-node numerical replay measures how much of a surrogate's claimed improvement survives.
- **No hidden datasets:** all fields and observations are synthetic; seeds, configurations, histories, model weights and numerical metrics are available.

## Predict inverse parameters without Bayesian inference

```bash
python -m opentwin.solve_inverse --method operator --observations results/observations.npz --source 2.1 0.15 -0.12 --sigma 0.01 --verify --output outputs/operator_inverse.npz
python -m opentwin.solve_inverse --method pinn --observations results/observations.npz --source 2.1 0.15 -0.12 --steps 3000 --verify --output outputs/pinn_inverse.npz
```

The first command uses the saved deterministic inverse operator; the second fits a per-case inverse PINN without physical-parameter labels. Both output point parameters and reconstructed fields. `--verify` explicitly adds a numerical replay; omit it for neural/PINN-only inference. Synthetic parameter labels are used in the inverse operator's offline training, not in the per-case PINN solve.

## Generate a posterior without a new PDE solve

```bash
python -m opentwin.sample_posterior --observations results/posterior.npz --source 2.1 0.15 -0.12 --sigma 0.01 --samples 10000 --output outputs/generated_posterior.npz
```

This loads the bundled learned generator. It does not sample a stored grid or perturb a point estimate. The supported geometry is the fixed 20-sensor layout; known noise is in `[0.01,0.03]`. Offline training required 6,728 simulation cases including validation/evaluation data. The generator and the numerical-anchor method are separate inference routes.

![Learning curves and sparse inverse PINN diagnostics](figures/diagnostics.png)

## Repository map

```text
src/opentwin/
  physics.py       Reference solver, source family and observation operator
  models.py        DeepONet, exact constraints, PDE autodiff, inverse PINN
  learning.py      Paired operator training and sparse PINN optimization
  inverse.py       Posterior quadrature and differentiable inverse design
  experiment.py    Reproducible end-to-end benchmark
  figures.py       Figures built from saved numerical artifacts
  predict.py       Saved-model inference at arbitrary query resolution
  conditional_flow.py   Invertible conditional density and bounded sampling
  train_posterior.py    Simulation-based training and posterior diagnostics
  sample_posterior.py   Trained conditional generator inference
  deterministic_inverse.py   Deterministic inverse encoder and field decoder
  train_inverse_operator.py  Supervised + PDE inverse-operator training
  solve_inverse.py     Standalone inverse operator or per-case PINN
tests/             Analytic, numerical and autodiff invariants
artifacts/         Ready-to-load learned weights
results/           Measured metrics and interpretation
figures/           Generated PNG/SVG figures
docs/              Methods, reproduction and scope
```

## Limits and next experiments

This is an intermediate research prototype, not a paper-level validation. The source family is three-dimensional, the PDE is one-dimensional, and the posterior has only two unknowns. One seed does not establish statistical robustness; a residual penalty is not an error certificate; interpolating a field on a finer query grid is not proof of general discretization convergence. All uncertainty statements condition on a correct PDE and known observation noise.

Useful next steps are multi-seed studies, richer source functions, unknown boundary conditions, heteroscedastic/correlated discrepancy models, adaptive sensing, and a verified multiphysics simulator adapter. The conditional posterior estimator currently supports a fixed observation layout; conditional diffusion and arbitrary-layout inference remain unimplemented.

## Primary references

[DeepONet](https://arxiv.org/abs/1910.03193) · [Physics-informed neural operators](https://arxiv.org/abs/2111.03794) · [PINNs: solution and discovery](https://maziarraissi.github.io/PINNs/)

The implementation is independent. References provide method context, not affiliation or benchmark equivalence. Code, original figures and learned project weights are MIT licensed.
