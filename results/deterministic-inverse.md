# Deterministic inverse results

The trained inverse operator and per-case PINN both estimate parameters from measured values and a known source. Settings are in the [inverse-operator metrics](deterministic_inverse/metrics.json), [PINN metrics](deterministic_inverse/pinn_cli.json) and [method notes](../docs/deterministic-inverse.md).

![Inverse estimates and numerical response checks](../figures/deterministic_inverse.png)

## Trained inverse operator

The 26,115-parameter model combines an observation encoder with a DeepONet field decoder. Training uses 6,000 parameter/observation pairs, 600 validation cases, a 3,000-step encoder warm-up and two matched 2,500-step joint continuations. Evaluation uses 128 held-out cases with independent noise in `[0.01,0.03]`.

Both branches share initialization, supervised minibatches, step counts and a physics-pretrained forward decoder. The comparison adds a PDE residual during one joint continuation. Synthetic parameter labels are used during offline training.

| Held-out metric | No extra PDE continuation | PDE-regularized continuation |
|---|---:|---:|
| D RMSE | 0.009334 | 0.009331 |
| k RMSE | 0.26290 | 0.26288 |
| Mean absolute relative D error | 8.952% | 8.950% |
| Mean absolute relative k error | 19.279% | 19.285% |
| PDE residual RMS | 0.09903 | **0.09033** |
| Neural observation-fit RMSE | 0.02198 | 0.02197 |

The added PDE term lowers residual RMS by 8.8%; parameter errors change little. This run gives no parameter-accuracy benefit from the extra regularization.

A separate 32-case test uses `D ∈ [0.012,0.027]`, below the encoder's output interval `[0.03,0.18]`. Mean relative D error reaches about 113%. The hard output bounds prevent the model from representing those cases.

## Original measurement case

The file [observations.npz](observations.npz) contains coordinates and noisy measured values. Source coefficients are `[2.1,0.15,−0.12]`. Generating values `(0.07,1.8)` are used to score the estimates.

| Quantity | Direct inverse operator | Per-case inverse PINN |
|---|---:|---:|
| Estimated D | 0.077703 | 0.069922 |
| Estimated k | 1.717884 | 1.808692 |
| Relative D error on this case | 11.005% | 0.111% |
| Relative k error on this case | 4.562% | 0.483% |
| Neural observation-fit RMSE | 0.01256 | 0.00365 |
| Independent numerical replay RMSE | **0.00870** | **0.00879** |

The per-case PINN starts from `(0.105,1.4)` and runs for 3,000 steps using observed values and the PDE, without parameter labels or the trained inverse encoder. Its small parameter error here is a single-case result.

The two methods give similar numerical response RMSE despite different parameter errors. Observation fit alone leaves parameter trade-offs unresolved.

Warm direct parameter prediction averages 0.039 ms on the local CPU, excluding startup, loading, field decoding and numerical replay. The PINN takes about 11.0 seconds for fitting and field-export preparation, excluding replay and file writing. These timings describe different operations.

## Commands

```bash
python -m opentwin.solve_inverse --method operator --observations results/observations.npz --source 2.1 0.15 -0.12 --sigma 0.01 --verify --output outputs/operator_inverse.npz
python -m opentwin.solve_inverse --method pinn --observations results/observations.npz --source 2.1 0.15 -0.12 --steps 3000 --verify --output outputs/pinn_inverse.npz
```

Outputs contain point parameters, reconstructed fields and diagnostics. `--verify` adds a numerical response check on a finer grid. The trained operator requires its fixed observation layout; the per-case PINN accepts other point layouts in the same domain.

All measurements are synthetic. Multiple training seeds, real-device data and inverse operators trained without parameter labels remain future work.
