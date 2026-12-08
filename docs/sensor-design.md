# Measurement placement

The planner selects space/time observations that help distinguish `D` from `k`, using local parameter sensitivities.

## Sensitivities and selection

The default set has 90 candidate coordinates: nine positions from 0.1 to 0.9 and ten times from 0.1 to 1.0. The eight-point example uses nominal parameters `(0.105,1.4)` and known source `[2.1,0.15,-0.12]`.

The neural planner differentiates the forward DeepONet with respect to `D,k`. The numerical planner uses central differences of 129-node PDE observations, requiring four solves for the two derivatives. Columns are scaled by the parameter interval widths and divided by the noise standard deviation.

Greedy selection adds the distinct candidate maximizing `logdet(J_selected.T @ J_selected + 1e-6 I)`. The ridge stabilizes early rank-deficient selections. Diagnostics use the unregularized matrix: singular values, rank, condition number and a local linear least-squares error correlation. Rank-deficient cases return `None` for finite-conditioning quantities.

These diagnostics are local. They depend on the nominal parameters, scaling and noise assumptions. The benchmark compares neural derivatives with numerical derivatives and repeats the numerical calculation at half the difference step.

## Comparison

Uniform, neural-selected and numerical-selected eight-point layouts are fixed before measurements are generated. Tests use `(D,k)` pairs `(0.07,1.8)`, `(0.045,2.2)` and `(0.15,0.6)` with the same source.

Each case has 24 Gaussian noise draws at standard deviation 0.01. A full candidate-noise array is shared across layouts, so overlapping coordinates have identical noise. Bounded numerical least squares starts from the same nominal parameters. Data use 129 nodes; fitting uses 65 nodes. All 216 fits, solver-call counts and optimizer statuses are saved.

One PINN per layout is also fitted to the first noise draw of the first case, using only selected observations, the source and PDE. Evaluation uses 20 new coordinates absent from the candidate grid. Estimated parameters are replayed with the finer solver. These three fits test integration with the PINN; they are separate from the repeated least-squares comparison.

## Commands

```bash
python -m opentwin.plan_sensors --method neural --source 2.1 0.15 -0.12 --budget 8 --output outputs/sensor_plan.json
python -m opentwin.plan_sensors --method numerical --source 2.1 0.15 -0.12 --budget 8 --output outputs/numerical_plan.json
```

The JSON contains suggested coordinates and diagnostics. Supply `--candidates custom.npy` for unique finite `[candidates,2]` coordinates in `[0,1]²`; select at least two. Collect values at those coordinates and save `coordinates` and `measurements` in a NumPy archive for PINN fitting.

The simulated eight-point observations in the study can be used directly:

```bash
python -m opentwin.solve_inverse --method pinn --observations results/sensor_design/neural_design_observations.npz --source 2.1 0.15 -0.12 --steps 3000 --seed 20261206 --verify --output outputs/designed_sensor_pinn.npz
```

Eight-point layouts work with the per-case PINN. The inverse encoder and flow still require their fixed 20-point layout.

```bash
python -m opentwin.sensor_experiment --output outputs/sensor_design
```

Arrays are under `results/sensor_design/`; see the [results](../results/sensor-design.md) for numerical and PINN comparisons. Greedy selection is local, and this study omits hardware costs, correlated noise and iterative redesign.

References: [SciPy least squares](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html) and [experimental design for inverse problems](https://doi.org/10.1137/21M1418666).
