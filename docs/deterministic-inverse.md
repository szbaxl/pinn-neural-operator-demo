# Deterministic inverse methods

The fixed-layout inverse operator and per-case PINN estimate `(D,k)` and reconstruct the field from measured values and a known source. The separate [sensor-set encoder](variable-sensors.md) adds variable-layout amortized inversion.

| Method | New measurement set | Training labels |
|---|---|---|
| Trained inverse operator | One neural evaluation | Synthetic parameter labels offline |
| Per-case PINN | Optimize a field network and two parameters | Observed field values for that case |

The inverse operator uses a DeepONet decoder. The PINN fits a separate solution for each case. Both return point estimates; the [conditional flow](conditional-generation.md) provides a separate posterior-sampling route.

## Trained inverse operator

A width-96, two-hidden-layer SiLU encoder takes 20 measurements, three source coefficients and `log(sigma)`. Two sigmoid outputs map into the physical parameter ranges. A forward DeepONet decodes those parameters and the known source into `u(x,t)`.

Training minimizes:

```text
mean(((predicted_parameters - labels) / parameter_range)^2)
  + 10 * mean((decoded_sensor_values - noisy_measurements)^2)
  + 0.02 * mean(PDE_residual^2)
```

The residual uses the predicted parameters. Its gradient updates both the encoder and decoder. The decoder's envelope enforces zero initial and boundary values; the PDE is a soft penalty.

Training uses the cached numerical simulation pairs: 6,000 training cases, 600 validation cases and 128 held-out test cases. Normalization is fitted on training inputs. Noise augmentation uses known `sigma ∈ [0.01,0.03]`. Parameter labels are used offline, so this operator is supervised.

A 3,000-step encoder warm-up leaves the pretrained decoder fixed. Two 2,500-step continuations then update both networks from the same weights, using identical supervised batches and noise. A separate RNG generates collocation points. The `data_only` branch omits the extra PDE term during continuation; both branches already share the physics-pretrained forward decoder. Step counts are matched, but compute differs. Validation parameter MSE selects checkpoints.

### Inference

```bash
python -m opentwin.solve_inverse --method operator --observations results/observations.npz --source 2.1 0.15 -0.12 --sigma 0.01 --output outputs/operator_inverse.npz
```

Input contains `coordinates[20,2]` and `measurements[20]` in the fixed layout. Source and noise must be within the training domain. The command saves point parameters, a field queried on 129 spatial points and 81 times, sensor predictions and JSON diagnostics. `--verify` adds a 129-node numerical replay.

```bash
python -m opentwin.train_inverse_operator --output outputs/inverse_operator
```

The default training input, `results/conditional/simulations.npz`, stores physical parameters, noiseless observations and noise scales. Posterior samples and densities are not used.

## Per-case inverse PINN

```bash
python -m opentwin.solve_inverse --method pinn --observations results/observations.npz --source 2.1 0.15 -0.12 --steps 3000 --verify --output outputs/pinn_inverse.npz
```

The loss is `100 * observation_MSE + PDE_residual_MSE`. Each case starts with a new coordinate MLP and trainable parameters at `(0.105,1.4)`. Use `--initial D k` to supply a different interior starting point. Optimization uses observations and the PDE, without physical-parameter labels or inverse-operator weights.

This route accepts finite point coordinates in `[0,1]²`, including layouts different from the learned encoder's 20-point grid. Each case requires optimization. The `--sigma` option does not enter the PINN's fixed-weight loss.

Outputs include a field/parameter archive, JSON diagnostics and a fitted `.pt` checkpoint. Optional numerical replay uses the known source and estimated parameters.

## Interpreting estimates

The source is assumed known and all experiments are synthetic. Neither method returns uncertainty intervals. Noise and parameter trade-offs can give similar observed values for different `(D,k)` pairs.

The learned encoder is bounded to `D ∈ [0.03,0.18]` and `k ∈ [0.3,2.5]`. Its lower-D test is outside its output range and fails by construction; the encoder has no automatic out-of-domain detector. A smaller PDE residual also need not improve parameter estimates, as the [results](../results/deterministic-inverse.md) show.

References: [PINNs](https://maziarraissi.github.io/PINNs/) and [physics-informed inverse operators](https://arxiv.org/abs/2412.03161). The latter studies label-free training; the inverse encoder here uses synthetic labels.
