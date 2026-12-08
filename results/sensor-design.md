# Measurement-placement results

Three eight-point layouts are compared on a dimensionless diffusion-reaction problem. Settings and raw statistics are in [sensor_design/metrics.json](sensor_design/metrics.json).

![Measurement layouts and inverse-fit results](../figures/sensor_design.png)

## Setup

The planner chooses eight distinct coordinates from 90 candidates. Layouts use the same known source and nominal parameters `(0.105,1.4)`, fixed before generating test measurements. The comparison uses a uniform subset, greedy selection from DeepONet sensitivities, and greedy selection from numerical sensitivities.

Three physical cases and 24 noise realizations per case give 216 least-squares fits across the layouts. Overlapping coordinates share the same candidate-noise realization. Measurement generation uses 129 spatial nodes; fitting uses 65 nodes and starts from the nominal point. Independent Gaussian noise has standard deviation 0.01.

## Sensitivities

At the nominal point, DeepONet sensitivities differ from numerical central differences by 7.73% in relative L2 norm. Halving the difference step changes the numerical matrix by `2.26e-7`. The diagnostics below use numerical sensitivities for all three layouts.

| Nominal local diagnostic | Uniform | Neural design | Numerical design |
|---|---:|---:|---:|
| Smallest singular value of scaled J/noise | 5.04 | **10.56** | 11.54 |
| Condition number | 15.41 | **9.52** | 8.47 |
| Rank | 2 | 2 | 2 |
| Local linear error correlation | -0.991 | -0.978 | -0.972 |

Selected layouts improve the weaker parameter direction. Strong local error correlation remains, and local rank alone cannot resolve global parameter ambiguity.

## Repeated numerical fits

| Pooled over three cases and 24 noise draws per case | Uniform | Neural design | Numerical design |
|---|---:|---:|---:|
| D RMSE | 0.016245 | **0.008270** | 0.008524 |
| k RMSE | 0.309946 | **0.141984** | 0.146935 |
| Mean absolute relative D error | 19.39% | **7.15%** | 7.41% |
| Mean absolute relative k error | 22.24% | **12.36%** | 12.64% |
| Optimizer success fraction | 100% | 100% | 100% |
| Numerical fitting calls, including finite-difference Jacobians | 3,350 | 2,884 | 2,800 |

Relative to uniform placement, neural selection lowers D RMSE by 49.1% and k RMSE by 54.2% at the same measurement budget. These are repeated numerical least-squares results.

Neural and numerical designs give similar pooled errors on these cases. Their small difference depends on the finite sample and local selection criterion. Greedy selection is approximate, and the test cases differ from the nominal point.

## Per-case PINN

Each layout is also used in one PINN fit for `(D,k)=(0.07,1.8)`. The fits share the first noise realization, initialization, seed and 3,000-step budget. Field validation uses 20 new coordinates outside the candidate set.

| Single-case PINN metric | Uniform | Neural design | Numerical design |
|---|---:|---:|---:|
| Estimated D | 0.085775 | 0.085130 | 0.086232 |
| Estimated k | 1.516824 | 1.554660 | 1.510692 |
| Relative D error | 22.54% | 21.61% | 23.19% |
| Relative k error | 15.73% | 13.63% | 16.07% |
| Unseen-point neural field RMSE | 0.00623 | 0.00767 | 0.00817 |
| Unseen-point numerical replay RMSE | 0.00625 | 0.00632 | 0.00642 |

Neural selection slightly improves parameter errors in this fit but raises field RMSE. Numerical selection also gives mixed results. The repeated least-squares improvement therefore does not carry over consistently to the limited-budget PINN runs.

## Files and runtime

Saved files include candidate sensitivities, selected indices, noise arrays, repeated parameter fits, eight-point observation archives and three case-specific PINN checkpoints. Commands and file formats are documented in [sensor-design.md](../docs/sensor-design.md).

The benchmark takes about 191 seconds on the local CPU, including 9,034 fitting-model calls, numerical design checks, data generation and three PINN fits. The results cover one known source and independent synthetic noise. Sensor cost, correlated errors, repeated PINN seeds, adaptive redesign and real measurements remain to be tested.
