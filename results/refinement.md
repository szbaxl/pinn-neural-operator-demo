# Learning-assisted parameter recovery

The set encoder supplies an initial estimate; a bounded numerical solver refines it using tangent-linear PDE derivatives. [Derivation and implementation](../docs/refinement.md) link the governing equations to the code.

![Parameter recovery and failure analysis](../figures/refinement.png)

## Protocol

The selected seed-29 model is evaluated on 64 physical cases under five observation conditions. Both learned and midpoint starts use the same 65-node tangent solver, at most 20 iterations and 50 model evaluations. No true D/k values enter fitting. All parameters and observations are reused from the earlier study; these are solver-development and descriptive comparisons.

The neural column uses one validation-selected checkpoint, whereas the earlier variable-layout report averages three seeds. All field errors here use independent 129-node numerical replay of the estimated parameters, with the same output grid and reference for both columns.

## Recovery and data fit

Parameter RMSE is normalized by the D/k interval widths. The improvement count compares each case's normalized two-parameter error before and after refinement.

| Condition | Parameter RMSE, initial / refined (%) | PDE replay field L2, initial / refined (%) | Replay RMSE, initial / refined | Parameter error improved |
|---|---:|---:|---:|---:|
| 8 points, sigma 0.01 | 15.93 / 12.06 | 2.20 / 0.95 | 0.02002 / 0.00848 | 45 / 64 |
| 8 points, sigma 0.03 | 18.65 / 22.60 | 2.88 / 2.42 | 0.03196 / 0.02585 | 32 / 64 |
| 20 points, sigma 0.01 | 14.19 / 10.09 | 1.65 / 0.51 | 0.01822 / 0.00923 | 44 / 64 |
| 20 points, sigma 0.03 | 16.77 / 19.77 | 2.12 / 1.40 | 0.03192 / 0.02775 | 34 / 64 |
| 20 points, sigma 0.01, late | 15.16 / 9.94 | 1.93 / 0.45 | 0.02292 / 0.00929 | 49 / 64 |

At higher noise, least-squares refinement lowers measurement misfit while increasing aggregate parameter error. The trained initial estimate carries information from the training distribution; optimization of one noisy measurement set can move away from the generating parameters. Refinement is therefore an explicit option, not a guaranteed accuracy improvement.

## Optimizer checks and initialization cost

SciPy TRF uses the same tangent residual/Jacobian backend on the first eight cases per condition, with the learned start. This checks the optimization implementation, separately from derivative checks against finite differences and the analytic PDE limit.

| Condition | Mean augmented evaluations, learned / midpoint | Mean fit seconds, learned / midpoint | SciPy cost agreement | Budget stops |
|---|---:|---:|---:|---:|
| random_8_sigma010 | 6.14 / 6.72 | 0.166 / 0.181 | 8 / 8 | 0 |
| random_8_sigma030 | 6.86 / 7.42 | 0.190 / 0.207 | 8 / 8 | 0 |
| random_20_sigma010 | 5.67 / 6.47 | 0.161 / 0.184 | 8 / 8 | 0 |
| random_20_sigma030 | 6.53 / 7.20 | 0.195 / 0.213 | 8 / 8 | 1 |
| late_20_sigma010 | 5.33 / 6.28 | 0.160 / 0.183 | 8 / 8 | 0 |

Reference objectives agree within `1e-5 * (1 + reference_cost)` on 40/40 checks; maximum relative discrepancy is `2.19e-12`. The 65-node fitting objective is nonincreasing on 320/320 refinements. Stop reasons, active bounds and local rank are retained for every case, including budget-limited runs.

The comparison took 135.0 seconds locally. One augmented evaluation integrates the state and two sensitivity fields, so its count is not equivalent to an ordinary forward solve. Fit times exclude prior neural training, loading and fine-grid export. A smaller per-query solve count does not establish a full-workflow speedup.

## A selected failure

Selection rule: the largest increase in normalized parameter error across the reported cases. The chosen observation condition is `random_8_sigma030`, case `30`. Its weighted data misfit falls from 2.3604 to 1.3777, while normalized parameter error rises from 10.17% to 59.92%.

The cost surface and iterate path use the observed values only. The generating parameters appear as an evaluation marker. This deliberately selected example illustrates an estimation failure; it is not a representative sample of all cases. Local full rank and optimizer convergence do not imply recovery of the generating parameters.

## Files and reproduction

[metrics.json](refinement/metrics.json) records configuration, source/checkpoint hashes and aggregate scores. `evaluation.npz` contains all per-case estimates and errors. `traces.json` contains accepted iterates, stop reasons, work counts and reference solves. `failure_case.json` and `failure_surface.npz` record the selected example and its numerical cost grid.

```bash
python -m opentwin.refinement_study --output outputs/refinement
python -m opentwin.refinement_report --results outputs/refinement
```

Known source, known Gaussian noise and the same synthetic PDE are assumed throughout. The refinement supplies a point estimate, not posterior samples or calibrated uncertainty intervals.
