# Changelog

## 2026-12-08

- Implemented tangent-linear PDE sensitivities with an analytic sparse augmented-state Jacobian.
- Added bounded damped Gauss–Newton refinement, active-face linear subproblems, explicit stopping criteria and a coupled-boundary regression case.
- Compared learned/midpoint initialization on 64 physical cases under five observation conditions, with 40 SciPy reference solves. Retained high-noise parameter failures and the budget-limited run.
- Added a release audit, an offline installed-wheel check and a code-to-verification guide.

- Added an unordered observation-set encoder, masked variable-length batching and a `set-operator` inference route.
- Added a three-seed PDE-loss comparison with independent physical cases, random/count/late-time layout tests and matched numerical/PINN baselines.
- Added permutation, padding, physics-gradient and data-cache checks. Methods and measured results are linked from the README.

- Shortened README and method descriptions; removed repeated feature announcements and commentary.
- Revised docstrings and comments to focus on inputs, numerical choices and data splits.

## 2026-12-06

- Added neural and numerical parameter sensitivities, greedy measurement selection and rank/conditioning diagnostics.
- Added the measurement-planning CLI and a 216-fit noisy inverse comparison across three physical cases.
- Tested three selected layouts with the per-case inverse PINN. Numerical-fit RMSE improved; PINN metrics were mixed. See [results](../results/sensor-design.md).
- Renamed the project to PINN & Neural Operator Demo and updated its documentation and figure headings.
