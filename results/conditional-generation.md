# Conditional posterior results

A conditional RealNVP estimates the two-parameter posterior from noisy observations. Settings and arrays are recorded in [conditional/metrics.json](conditional/metrics.json).

![Conditional posterior comparison and response check](../figures/conditional_posterior.png)

## Training

The model has 125,196 parameters and six affine-coupling layers. Inputs are 20 fixed-layout measurements, three known source coefficients and a known noise scale. A bounded output transform constrains the sampled physical parameters.

Training uses 6,000 PDE cases, 600 validation cases and fresh Gaussian noise augmentation. Validation selects step 7,300 of 8,000. A separate set of 128 cases is reserved for evaluation. Training pairs come from prior simulations; the main-case numerical posterior is used only for comparison.

## Main case

The condition uses the original 20 measurements, source `[2.1,0.15,−0.12]` and noise standard deviation 0.01. The trained flow generates 10,000 parameter samples.

| Quantity | Conditional flow samples | Numerical grid reference |
|---|---:|---:|
| Posterior mean D | 0.076138 | 0.075656 |
| Posterior mean k | 1.717466 | 1.725023 |
| 95% interval D | [0.06460, 0.08821] | [0.06295, 0.08558] |
| 95% interval k | [1.49367, 1.94290] | [1.47659, 1.90151] |

Total variation between the normalized flow and reference masses on the 41×41 grid is 0.05477. Trapezoidal integration of the continuous flow density on that grid gives 1.00008. Sample-based intervals and discrete grid intervals have different numerical errors.

For comparison, the raw DeepONet likelihood has total variation 0.7907 and the 81-anchor correction has 0.00158. The flow uses more offline simulations and requires no anchor solves for each query; the anchor correction is more accurate on this case.

## Held-out coverage

For each of 128 new parameter/source cases, noise is drawn with standard deviation in `[0.01,0.03]` and the flow generates 1,024 posterior samples. This set is used to evaluate coverage, without fitting an interval correction.

| Nominal central marginal interval | Empirical D coverage | Empirical k coverage |
|---|---:|---:|
| 50% | 54.7% | 53.9% |
| 80% | 80.5% | 83.6% |
| 90% | 89.8% | 94.5% |
| 95% | **93.0%** | **96.9%** |

Mean posterior truth ranks are 0.537 for D and 0.459 for k. The rank histograms show the remaining marginal bias and dispersion errors. Coverage estimates are limited by the sample count and the chosen prior-predictive distribution.

![Prior-predictive rank histograms](../figures/conditional_ranks.png)

## Response check and runtime

Replaying 64 main-case draws with the 129-node PDE solver gives a posterior-mean response RMSE of 0.00837 against the noisy measurements. The plotted band shows latent-response variation across draws and excludes new observation noise.

On the local CPU, generating 6,728 training/validation/evaluation simulations takes about 70.5 seconds and flow optimization takes 50.4 seconds. Warm generation of 10,000 samples takes 25.6 ms, including array conversion. Startup, model loading, condition construction and numerical replay are excluded from that sampling time.

The study uses synthetic data, two unknown parameters and one training seed. Sensor positions, source and noise scale are fixed or supplied. Other sensor layouts, unknown noise and higher-dimensional parameterizations require new training and validation.
