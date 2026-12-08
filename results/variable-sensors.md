# Variable-sensor inverse results

A set encoder estimates diffusion and reaction parameters from unordered point measurements. It is coupled to a DeepONet field decoder. [Methods](../docs/variable-sensors.md) describe the input contract and loss.

![Variable-layout inverse comparison](../figures/variable_sensors.png)

## Protocol

The study uses 1536 training cases, 192 validation cases and 64 separate physical test cases. Training seeds are `[17, 29, 43]`. Each encoder warms up for 2500 steps, then both continuations run for 1500 steps. The model has 32,003 parameters including the field decoder.

Training uses 4–24 continuously sampled observations, known source coefficients and known Gaussian noise. Test observations come from the 129-node solver. Each random-layout condition shares nested coordinates and standardized noise draws across budgets and noise scales. All methods receive the same measured values.

Both branches start from the same warm-up for each seed and inherit the same physics-pretrained decoder. They differ by the extra PDE term during continuation. Parameter labels are used offline. Test cases never select checkpoints.

## Held-out random layouts

Values are means ± sample standard deviations over training seeds. Parameter RMSE is normalized by the declared D/k interval widths; it is not relative error against the true parameter. Field L2 is calculated per case before averaging.

| Points | Noise sigma | Parameter RMSE, no extra PDE (%) | Parameter RMSE, +PDE (%) | Field L2, +PDE (%) | Residual RMS, no extra PDE / +PDE |
|---|---:|---:|---:|---:|---:|
| 8 | 0.01 | 16.88 ± 0.86 | 16.90 ± 0.87 | 2.81 ± 0.18 | 0.1121 / 0.1057 |
| 8 | 0.03 | 19.52 ± 0.78 | 19.53 ± 0.78 | 3.46 ± 0.13 | 0.1135 / 0.1065 |
| 20 | 0.01 | 14.78 ± 0.51 | 14.78 ± 0.53 | 2.43 ± 0.19 | 0.1086 / 0.1025 |
| 20 | 0.03 | 17.33 ± 0.49 | 17.34 ± 0.50 | 2.84 ± 0.11 | 0.1091 / 0.1027 |

At 20 points and sigma 0.01, the extra PDE term lowers residual RMS by 5.7%. Normalized parameter RMSE changes from 14.78% to 14.78%, well within the seed spread. Parameter recovery remains less accurate than field reconstruction, consistent with parameter/response trade-offs in this inverse problem.

Seed variation measures training sensitivity; the three runs do not provide a real-data coverage guarantee.

## Count and layout stress

The 32-point condition exceeds the 24-point training maximum. The late-time condition uses only times in `[0.7,1]`. Both use sigma 0.01 and the same physical test cases.

| Condition | Parameter RMSE, +PDE (%) | Field L2, +PDE (%) | Median local condition number |
|---|---:|---:|---:|
| random_20_sigma010 | 14.78 | 2.43 | 8.81 |
| random_32_sigma010 | 13.33 | 2.49 | 8.70 |
| late_20_sigma010 | 15.80 | 2.74 | 11.13 |

Local conditioning is computed from numerical parameter sensitivities at `(0.105,1.4)`, using the first 4 layouts and their known sources. Derivatives use normalized parameter intervals and are divided by noise sigma. These are local diagnostics, separate from checkpoint selection.

On 4 cases, interpolation of 65-node training-style fields differs from direct 129-node observations by mean RMSE `0.000262`, compared with minimum observation sigma 0.01. This small check covers interpolation and spatial-discretization error together.

## Matched iterative baselines

The first 4 physical test cases are reused under all four random-layout/noise settings. Numerical least squares uses 65 nodes; per-case PINNs use 3000 steps from the physical midpoint. Each PINN has one initialization per case. The table averages the four setting-level scores, with each setting weighted equally.

| Method | Normalized parameter RMSE (%) | Mean field L2 (%) | Finer-solver replay RMSE |
|---|---:|---:|---:|
| No extra PDE | 16.84 | 2.55 | 0.02171 |
| + PDE | 16.86 | 2.50 | 0.02169 |
| Numerical LS | 16.58 | 1.26 | 0.01813 |
| Per-case PINN | 15.82 | 2.09 | 0.01941 |

The small matched subset checks solver consistency and exposes parameter/response trade-offs. Its ranking should not be generalized to the full parameter domain or repeated PINN initializations.

## Runtime and files

Field-cache preparation took 21.9 seconds (generated: `True`). Warm-ups and both continuation branches across all seeds took 151.7 seconds. Evaluation, including iterative baselines, took 220.4 seconds.

Warm single-case neural parameter evaluation averaged 0.341 ms across the main settings. This excludes loading, simulation, training, field decoding and numerical replay. Iterative fitting times and solver-call diagnostics are recorded separately in `metrics.json`.

The bundled model uses seed `29`, selected by validation parameter MSE. `evaluation.npz` contains observation sets, physical parameters, fine-grid reference fields and per-case errors/estimates for every neural run. `history.json` records training curves; `sensitivity_diagnostics.json` contains the local derivative checks. Per-seed weights are included with the results.

## Scope

This is a supervised inverse operator for one synthetic PDE and a bounded two-parameter problem. Source and noise are known. Symmetric aggregation handles different sensor arrangements but does not establish physical generalization. Neither the encoder nor its domain flags quantify uncertainty. The existing conditional flow remains a separate, fixed-layout model.

Reproduce with `python -m opentwin.train_sensor_inverse --output outputs/variable_sensors`, then regenerate this report and figure using `python -m opentwin.sensor_inverse_report --results outputs/variable_sensors`. Exact settings and environment versions are in [metrics.json](variable_sensors/metrics.json).
