# Forward, inverse and source-design results

Configuration, package versions, timings and the data hash are in [metrics.json](metrics.json). The separate conditional-flow experiment is reported in [conditional-generation.md](conditional-generation.md).

The forward study uses 96 training, 12 validation, 24 test and 24 lower-diffusivity cases, with seed 42. Data is synthetic and dimensionless. The 14,209-parameter operator is trained on a 33×21 grid and evaluated on a 65×41 grid. Both continuations run for 2,000 steps from a shared 1,500-step initialization.

![Forward, inverse and design results](../figures/overview.png)

## Forward operator

| Metric | Data only | Physics informed |
|---|---:|---:|
| Test mean relative field L2 error | 2.598% | **2.462%** |
| Test 90th-percentile relative error | 3.889% | **3.747%** |
| Test absolute field RMSE | 0.01335 | **0.01276** |
| Test PDE residual RMS | 0.1394 | **0.0996** |
| OOD mean relative field L2 error | **4.559%** | 4.617% |
| OOD PDE residual RMS | 0.1770 | **0.1697** |

The physics penalty lowers test PDE residual RMS by 28.5%, with a small field-error improvement. On the lower-diffusivity test, mean field error is slightly higher despite the lower residual.

A 65-versus-129-node refinement check gives a relative L2 difference of `6.65e-5` on one held-out case. Warm single-case evaluation on the same 65×41 output grid takes about 0.91 ms for the operator and 11.22 ms for the solver. These timings exclude loading, training, numerical anchors, posterior calculations and design.

## Inverse PINN

The PINN fits 20 noisy measurements at four positions and five times, using a known source. Parameters start at the physical midpoint. Observation noise is independent Gaussian with standard deviation 0.01.

| Unknown | Generating value | PINN estimate | Relative error |
|---|---:|---:|---:|
| Diffusivity D | 0.070000 | 0.069922 | **0.111%** |
| Cubic reaction k | 1.800000 | 1.808692 | **0.483%** |

These estimates come from one synthetic case. The PINN produces a regularized point estimate; the numerical posterior below instead averages over uncertainty conditioned on the measurements.

## Grid posterior

| Likelihood model | Posterior mean D | Posterior mean k | Total variation from numerical posterior |
|---|---:|---:|---:|
| Numerical reference | 0.075656 | 1.725023 | 0 |
| Raw operator | 0.085028 | 1.628666 | **0.7907** |
| Validation-error inflation | 0.083139 | 1.659762 | 0.7417 |
| Operator + 81 numerical anchors | **0.075654** | **1.725067** | **0.00158** |

The raw operator gives a large posterior discrepancy despite its 2.46% average forward-field error. Scalar variance inflation reduces total variation only from 0.7907 to 0.7417.

Fitting the observation discrepancy at 81 fixed parameter points reduces total variation to 0.00158. Non-anchor observation RMSE is `6.95e-4`, compared with observation noise of 0.01. The correction is specific to this source and measurement layout; repeated-experiment accuracy and higher-dimensional cases remain untested.

The full 41×41 reference uses 1,681 numerical solves, including the 81 anchors. Other rows are held out from fitting the correction. Comparing the nested 21×21 and 41×41 rules shifts posterior means by about `0.00019` in D and `−0.00592` in k, indicating the remaining quadrature sensitivity.

## Source design

Three bounded source coefficients are optimized through the learned operator. The target and the final response check use the 129-node solver.

| Response error at target sensors | RMSE |
|---|---:|
| Initial source, numerical solver | 0.18040 |
| Optimized source, surrogate prediction | 0.01016 |
| Optimized source, independent numerical replay | **0.00849** |

Numerical response RMSE falls by 95.3% from the initial source. The optimized coefficients `[2.1236, 0.2840, −0.1972]` differ from the target's generating coefficients `[2.2, 0.25, −0.1]`. The objective matches the response at selected points, so coefficient recovery can remain ambiguous. L-BFGS-B converges to a local solution.

All results use synthetic data and one training seed. Tests with real measurements, broader source families and repeated inverse cases are still needed.
