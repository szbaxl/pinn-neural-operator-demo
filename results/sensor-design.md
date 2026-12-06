# Measured sensor-design and identifiability study

This study extends deterministic inverse prediction to **measurement selection**. Results come from a completed local CPU run; exact settings and raw statistics are in [sensor_design/metrics.json](sensor_design/metrics.json). All observations are synthetic and dimensionless.

![Measurement layouts and independent inverse validation](../figures/sensor_design.png)

## Protocol

Choose eight distinct space/time measurements from 90 candidates. All layouts use the same known source and are selected at the fixed nominal parameters `(0.105,1.4)` before looking at generating parameters or noise. Compare a uniform subset, a DeepONet-sensitivity greedy design, and a numerical-sensitivity greedy design.

Then evaluate three different physical cases with 24 independent noise realizations each: **216 deterministic least-squares fits** in total. The same full candidate-noise realization is shared wherever layouts overlap. Measurements use a 129-node reference solver; inverse fitting uses 65 nodes. Each fit starts from the same nominal point and receives no true parameter label. Observation noise standard deviation is 0.01.

## Check the sensitivities, not only the forward fields

The DeepONet parameter-sensitivity matrix differs from independent numerical central differences by **7.73%** in relative L2 norm at the nominal point. Halving the numerical difference step changes the numerical matrix by only `2.26e-7` relatively. Neural sensitivities are useful here but are not treated as exact physical derivatives.

The following diagnostics use the independent numerical sensitivity matrix, not the matrix that selected the neural layout:

| Nominal local diagnostic | Uniform | Neural design | Numerical design |
|---|---:|---:|---:|
| Smallest singular value of scaled J/noise | 5.04 | **10.56** | 11.54 |
| Condition number | 15.41 | **9.52** | 8.47 |
| Rank | 2 | 2 | 2 |
| Local linear error correlation | -0.991 | -0.978 | -0.972 |

The weaker parameter direction becomes more informative, but strong parameter trade-offs remain. Full local rank and a better condition number do not establish globally unique inversion.

## Repeated non-Bayesian inverse results

| Pooled over three cases and 24 noise draws per case | Uniform | Neural design | Numerical design |
|---|---:|---:|---:|
| D RMSE | 0.016245 | **0.008270** | 0.008524 |
| k RMSE | 0.309946 | **0.141984** | 0.146935 |
| Mean absolute relative D error | 19.39% | **7.15%** | 7.41% |
| Mean absolute relative k error | 22.24% | **12.36%** | 12.64% |
| Optimizer success fraction | 100% | 100% | 100% |
| Numerical fitting calls, including finite-difference Jacobians | 3,350 | 2,884 | 2,800 |

Against the uniform comparison, neural-selected sensors reduce D and k RMSE by about **49.1% and 54.2%** at the same eight-measurement budget. These improvements concern repeated numerical least-squares inversions, not neural-parameter prediction accuracy or repeated PINN fits.

Neural and numerical selections are similar but not identical. The neural design's slightly smaller pooled RMSE is not evidence that approximate derivatives are generally better: the design criterion is local, evaluation is finite-sample and the true cases differ from the nominal point. Greedy selection also does not certify a globally optimal layout.

## PINN integration: useful layouts do not guarantee optimization success

One inverse PINN is fitted for each layout using the first common noise realization of the `(0.07,1.8)` case, identical initial parameters, seed and 3,000-step optimization budget. Validation uses 20 new coordinates absent from the candidate grid.

| Single-case PINN metric | Uniform | Neural design | Numerical design |
|---|---:|---:|---:|
| Estimated D | 0.085775 | 0.085130 | 0.086232 |
| Estimated k | 1.516824 | 1.554660 | 1.510692 |
| Relative D error | 22.54% | 21.61% | 23.19% |
| Relative k error | 15.73% | 13.63% | 16.07% |
| Unseen-point neural field RMSE | 0.00623 | 0.00767 | 0.00817 |
| Unseen-point numerical replay RMSE | 0.00625 | 0.00632 | 0.00642 |

The selected layouts run through the existing PINN interface, but the limited-budget PINN comparison does **not** show consistent gains across metrics. The numerical-sensitivity layout even has slightly worse parameter errors in this one fit. Measurement informativeness, noisy inverse ambiguity and neural optimization error are separate issues; the repeated least-squares gains should not be presented as a PINN accuracy gain.

## Delivered artifacts and scope

- A standalone planner that outputs coordinates before any measurement is collected.
- Raw candidate sensitivities, selected indices, noise arrays and all repeated-fit estimates.
- Simulated eight-point observation archives accepted by the existing per-case PINN CLI.
- Three case-specific fitted PINN checkpoints, clearly separated from amortized models.
- Five new scientific tests; **22 tests passed** locally across the repository.

The full benchmark took about 191 seconds on the local CPU. It includes 9,034 numerical fitting calls, numerical design checks, data generation and three PINN optimizations; it is not a claim of end-to-end acceleration. Device sensor costs, correlated observation errors, multiple sources, repeated PINN seeds, iterative adaptive redesign and real experiments remain outside this study.

Methods, equations and runnable commands are in [sensor-design.md](../docs/sensor-design.md).
