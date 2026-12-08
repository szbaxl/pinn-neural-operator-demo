# Implementation guide

The main example follows sparse measurements through a learned initializer, a numerical inverse solver and independent replay. The code is organized so each part can be checked separately.

## Run the shipped case

After installing the project, from the repository root:

```bash
python -m opentwin.verify_release
```

This needs the tracked weights and evaluation arrays, but no training cache, API key, GPU or external dataset. It checks binary hashes, reloads all six set-model checkpoints, recomputes their parameter/field results over the recorded layouts, validates model selection and solves a measurement-only inverse case. The JSON report is written under `outputs/`.

The input [case manifest](../examples/sparse_inverse.json) contains an observation archive, source coefficients, sigma and checkpoint path. It contains no generating D/k values. To inspect the exported field and solver trace:

```bash
python -m opentwin.solve_inverse --method set-operator --observations results/variable_sensors/example_observations.npz --source 2.1 0.15 -0.12 --sigma 0.01 --refine --verify --output outputs/refined_inverse.npz
```

## Code path

| Component | Implementation | Check |
|---|---|---|
| Variable observation sets | [sensor_inverse.py](../src/opentwin/sensor_inverse.py): shared point MLP, masked mean/max pooling, bounded parameter head | [Permutation/padding, gradient and CLI tests](../tests/test_sensor_inverse.py) |
| Reference derivatives | [sensitivities.py](../src/opentwin/sensitivities.py): coupled state/tangent equations, sparse augmented-state Jacobian, interpolation | [Analytic diffusion limit, directional and parameter differences](../tests/test_refinement.py) |
| Bounded inverse solve | [refinement.py](../src/opentwin/refinement.py): active-face quadratic subproblems, SVD least squares, damping, backtracking and stop reasons | [Box-subproblem comparison, boundary regression and noiseless recovery](../tests/test_refinement.py) |
| Controlled evaluation | [refinement_study.py](../src/opentwin/refinement_study.py): identical measurements/budgets, learned/midpoint starts, separate SciPy reference | [Per-case estimates, objective histories and reference costs](../results/refinement.md) |
| Reproducible release | [verify_release.py](../src/opentwin/verify_release.py) and [check_wheel.py](../scripts/check_wheel.py) | Installed-wheel audit and [GitHub Actions](../.github/workflows/tests.yml) |

## Numerical decisions

Physical parameters are scaled by their intervals before optimization. This keeps diffusivity and reaction updates comparable without hiding their units. Tangent fields differentiate the discretized PDE directly; they do not differentiate through the adaptive integrator or use a neural Jacobian.

The linearized update is solved under its box constraints. With two parameters, its nine active-face patterns are inexpensive to enumerate. Free variables use an augmented least-squares solve, avoiding the squared conditioning of normal equations. Armijo backtracking verifies actual nonlinear misfit decrease. The implementation is deliberately limited to small parameter counts.

Fields exported after refinement are recomputed using the final parameters and the finer numerical model. They do not reuse a neural field decoded from the old parameters. This is checked end to end.

## What to inspect in the results

[Parameter-recovery results](../results/refinement.md) separate parameter error, numerical field error, noisy-data fit, computational work and optimizer termination. Lower data misfit is not treated as proof of correct parameters.

The selected failure case shows a noisy observation set for which optimization moves farther from the generating parameters. Its selection rule, inputs, cost surface and accepted iterates are saved. A separate zero-time test gives rank-zero parameter sensitivities and verifies that the code reports a missing-information problem rather than a finite condition number.

The original [three-seed study](../results/variable-sensors.md) evaluates the neural initializer and the effect of adding a PDE loss. The numerical-refinement study reuses its cases for solver development; it is not presented as a fresh ML generalization benchmark.

## Check installation independently

```bash
python scripts/check_wheel.py
```

The script builds a wheel offline, installs it into a fresh target directory, starts Python with `-I` from an empty working directory, checks the imported package location, and runs the same audit. Asset paths are supplied explicitly from the repository; the code is imported from the installed wheel. `outputs/wheel_check/verification.json` records the result. The development dependencies include the build tools required for this command. The isolated process reuses installed numerical dependencies; it does not install a new dependency environment.

## Remaining work

The equation is a synthetic one-dimensional model, source/noise are known, and only D/k are inferred. Real measurements, model discrepancy and larger coupled PDEs require further validation. The neural initializer is supervised; numerical refinement is deterministic and provides no posterior or calibrated confidence interval.
