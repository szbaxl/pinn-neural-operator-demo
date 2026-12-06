# Measurement planning and local identifiability

This extension asks a deterministic inverse-problem question: **which measurement coordinates are useful for distinguishing diffusivity and reaction strength?** It adds sensitivity-based sensor selection, independent numerical sensitivity checks, repeated noisy inverse solves, and an actual connection to the per-case inverse PINN.

## Planning before seeing the answer

The default candidate set contains 90 space/time points: nine spatial coordinates from 0.1 to 0.9 and ten times from 0.1 to 1.0. Select eight distinct coordinates using a fixed nominal `(D,k) = (0.105,1.4)` and known source `[2.1,0.15,-0.12]`. The nominal point is the midpoint of the declared inversion intervals, not a hidden generating answer.

Two planners are implemented:

- **Neural:** differentiate the saved forward DeepONet with respect to `D,k` using automatic differentiation.
- **Numerical:** independently central-difference the reference PDE observations at 129 spatial nodes. This requires four numerical solves for the two nominal parameter derivatives.

Both planners scale derivative columns by the declared parameter interval widths and measurement noise standard deviation. Scaling makes the two parameter coordinates dimensionless; it is not a Bayesian prior.

## Selection criterion and diagnostics

Greedily add a distinct candidate that maximizes `logdet(J_selected.T @ J_selected + 1e-6 I)`, where `J` is the noise/parameter-scaled local sensitivity matrix. The tiny ridge makes early rank-deficient selections numerically evaluable. It is not counted as measured information or represented as a posterior precision.

Diagnostics use the **unregularized** selected sensitivity matrix: singular values, rank, condition number, and the correlation shape of a local linear least-squares error approximation. Rank-deficient cases report missing/infinite-conditioning information explicitly rather than producing fictitious finite precision. These are local linear diagnostics, not credible intervals or global identifiability guarantees.

The benchmark checks neural derivatives against the independent numerical derivatives and checks finite-difference stability after halving the step. A forward surrogate can have useful field accuracy while having imperfect parameter derivatives; neural selection is therefore validated rather than presumed reliable.

## Equal measurement-budget experiment

Three eight-point layouts are compared: a uniform subset, a neural-sensitivity design, and a numerical-sensitivity design. Every layout is fixed **before** generating measurements. Three generating parameter pairs are then tested: `(0.07,1.8)`, `(0.045,2.2)`, `(0.15,0.6)`. They share the known source but differ from the nominal design point.

Each case receives 24 Gaussian noise realizations at standard deviation 0.01. The full candidate-noise array is generated once: overlapping selected coordinates share the same realization, allowing paired comparisons. A bounded deterministic numerical least-squares inversion starts from the same nominal parameters for all layouts. Synthetic measurements use 129 spatial nodes; inverse fitting uses 65 nodes. No true parameter label enters an inverse fit.

The benchmark records 216 fits, actual numerical solver-call counts, optimization status, pooled/per-case parameter errors and raw arrays. It then fits a per-case inverse PINN for each layout at one shared noise realization. These PINNs receive only the selected observations, known source and PDE. Predictions are checked at 20 additional coordinates that are absent from the candidate grid, and parameters are independently replayed through the finer solver.

One PINN run per layout is a practical integration check, not a multi-seed PINN comparison. Repeated least-squares results and single-PINN results must not be conflated.

## Use the planner

```bash
python -m opentwin.plan_sensors --method neural --source 2.1 0.15 -0.12 --budget 8 --output outputs/sensor_plan.json
python -m opentwin.plan_sensors --method numerical --source 2.1 0.15 -0.12 --budget 8 --output outputs/numerical_plan.json
```

The JSON contains suggested coordinates and diagnostics, **not measured values**. Supply `--candidates custom.npy` for a unique finite `[candidates,2]` array inside the modeled space/time domain. A plan requires at least two selected points. Once measurements are collected, save `coordinates` and `measurements` as a NumPy archive and use the standalone PINN.

The benchmark includes simulated selected observations that can be used directly:

```bash
python -m opentwin.solve_inverse --method pinn --observations results/sensor_design/neural_design_observations.npz --source 2.1 0.15 -0.12 --steps 3000 --seed 20261206 --verify --output outputs/designed_sensor_pinn.npz
```

The learned fixed-20-point inverse encoder and conditional flow **do not support these eight-point layouts**; their observation-contract checks remain unchanged. This extension connects to the arbitrary-point per-case PINN instead.

## Reproduce the measured study

```bash
python -m opentwin.sensor_experiment --output outputs/sensor_design
```

Raw results are stored under `results/sensor_design/`; interpretation is in [the measured report](../results/sensor-design.md). The experiment is dimensionless, one-dimensional and fully synthetic. Design quality depends on the nominal point, scaling, source family, noise assumptions, eligible coordinates and measurement budget. Costs of sensor relocation, correlated noise, global optimality, online adaptive redesign and experimental hardware are not modeled.

Method context: [SciPy bounded nonlinear least squares](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html) and [optimal experimental design for inverse problems](https://doi.org/10.1137/21M1418666). This implementation uses a deterministic local log-determinant criterion; it does not reproduce a Bayesian design algorithm or claim novelty.
