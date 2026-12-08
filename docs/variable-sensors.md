# Inversion from variable observation sets

The sensor-set inverse operator estimates `D,k` from unordered measurements at supplied space/time coordinates. The known source and observation-noise scale remain inputs. It shares the diffusion-reaction equation and DeepONet field decoder with the fixed-layout experiments.

## Input and architecture

A case contains `coordinates[N,2]`, `measurements[N]`, three source coefficients and a positive noise standard deviation. `make_sensor_batch` packs cases with different lengths into a padded batch and an explicit boolean mask. Only valid observations contribute to pooling and observation losses.

Each point is encoded using six coordinate features, its measured value, three scaled source coefficients and `log(sigma/0.02)`. A shared two-layer width-64 SiLU MLP produces point embeddings. Masked mean and maximum pooling are concatenated with source/noise context and `log(1+N)/log(25)`. A width-64 parameter head predicts two logits, mapped to the physical intervals by sigmoid.

Shared point encoding and symmetric aggregation follow the set-learning approach of [Deep Sets](https://arxiv.org/abs/1703.06114). Observation order does not affect the mathematical estimator. Floating-point reductions can differ by round-off. Padding is sanitized before feature evaluation, including masked NaNs, and excluded from both reductions.

The estimated parameters and known source feed a forward DeepONet. Its envelope enforces zero boundary and initial values. Parameter intervals and those conditions are hard constraints; the PDE residual remains a soft loss. This is supervised deterministic inversion with a physics-regularized decoder.

## Data

Separate seeded Latin-hypercube samples produce 1,536 training cases, 192 validation cases and 64 test cases. Training/validation fields use 65 spatial nodes and 41 times. Test references use 129 nodes. New layouts and Gaussian noise are sampled during training; bilinear interpolation supplies values from the cached training fields.

Training layouts contain 4–24 points with `x` uniform on `[0.1,0.9]` and `t` uniform on `[0.1,1]`. Each case has known, independent Gaussian noise, with sigma sampled log-uniformly in `[0.01,0.03]`. Source and parameter ranges match [the base model](methods.md). Fixed physical scales are used for inputs, without fitting normalization on validation or test cases.

The cache records grid sizes, case counts and seed, and rejects a mismatched configuration. Training caches are excluded from Git. Evaluation arrays and the generating parameters are saved for inspection.

## Training and ablation

Seeds `17,29,43` each begin from a new set encoder and the same saved forward decoder. The decoder has already been physics-regularized in the original forward experiment; its hash is recorded.

An encoder warm-up uses 2,500 steps with the decoder fixed. Two 1,500-step continuations start from that seed's selected warm-up weights. They use matching supervised batches, observation counts, coordinates and noise; PDE collocation uses a separate generator. Both continuations optimize encoder and decoder.

```text
parameter_loss = mean(((predicted_Dk - labels) / parameter_interval_width)^2)
observation_loss = mean_over_cases(mean_over_valid_points((decoded_u - measured_u)^2))
loss = parameter_loss + 10 * observation_loss + physics_weight * mean(PDE_residual^2)
```

`physics_weight` is 0 or 0.02. The comparison measures the effect of adding a PDE term during joint continuation. Both branches inherit a physics-pretrained decoder. Matched steps are used; the PDE branch incurs extra derivative computation.

Checkpoint selection minimizes parameter MSE on fixed 8- and 20-point validation sets at sigma 0.02. The bundled model uses the physics branch and the best validation seed, with no test-based selection. Synthetic physical-parameter labels are required offline.

## Evaluation

The 64 independent physical cases are tested at 8 and 20 points, each with sigma 0.01 and 0.03. Coordinates are continuous and were not seen in training. Counts share nested coordinate subsets and a common standard noise draw, scaled for each sigma. Scores are reported across all three training seeds.

Stress checks use 32 points, beyond the training count range, and 20 observations restricted to late times `[0.7,1]`. Numerical least squares and 3,000-step per-case PINNs are also run on the same first four cases in each main setting. Those baselines therefore cover four physical cases under four observation conditions; they are a small matched comparison. The PINN uses the existing fixed loss weight `100 * observation_MSE + PDE_MSE`; its loss is not rescaled by the supplied noise sigma.

Normalized parameter RMSE divides errors by interval widths before pooling. Field relative L2 is computed per case against the 129-node reference sampled on 65 nodes, then averaged. Fresh collocation points assess PDE residuals. Numerical replay checks estimates against the finer solver. Training-seed standard deviation describes training variation, not a confidence interval for real-data performance.

Neural timing covers warm, single-case parameter evaluation only. Baseline times cover fitting. Offline simulation, neural training, model loading and replay are reported separately or excluded as specified; the times measure different operations.

## Commands

Train the full study:

```bash
python -m opentwin.train_sensor_inverse --output outputs/variable_sensors
```

A short workflow check, with no iterative baselines:

```bash
python -m opentwin.train_sensor_inverse --train 16 --validation 8 --test 4 --warm-steps 10 --steps 10 --seeds 7 --baseline-cases 0 --output outputs/sensor_smoke
```

Use the bundled model on twelve observations:

```bash
python -m opentwin.solve_inverse --method set-operator --observations results/variable_sensors/example_observations.npz --source 2.1 0.15 -0.12 --sigma 0.01 --verify --output outputs/set_inverse.npz
```

The input archive contains only coordinates and measured values. Outputs contain point parameters, the reconstructed field, predicted measurements and training-domain flags. Counts or conditions outside the declared training domain are reported without implying validated extrapolation. The original fixed-layout operator and per-case PINN commands remain available.

## Limits

All data comes from the same dimensionless equation, with known source and noise scale. Variable sensor geometry does not extend the physical parameter bounds or the source family. More observations can still leave the inverse problem poorly conditioned. The model supplies point estimates, with no uncertainty intervals or posterior samples. The conditional flow elsewhere in the repository retains its fixed 20-point contract.
