# Conditional posterior estimation

A conditional RealNVP estimates `q(D,k | measurements, source, noise)` from numerical simulations. Sampling reverses the learned invertible map from a standard Gaussian to bounded physical parameters.

## Inputs

The condition has 24 entries: 20 observed values, `(a0,a1,a2)` and `log(sigma)`. Measurements are ordered by time, with positions `[0.2,0.4,0.6,0.8]` at times `[0.15,0.3,0.5,0.75,1.0]`. The CLI checks this layout against the checkpoint.

Source bounds match the PDE model. Noise is independent Gaussian with known standard deviation in `[0.01,0.03]`. Only `D,k` are inferred. A different layout, missing values or unknown noise requires changes to the model and training data.

## Network and loss

The condition encoder has two width-96 SiLU layers. Six alternating affine coupling layers each use two width-96 hidden layers. Couplings start at the identity; a tanh bounds their log scales. The model has 125,196 parameters.

A logit maps bounded physical parameters to real coordinates. The flow maps these to a standard Gaussian, with analytic log determinants for both transformations. Training minimizes negative log density in physical parameter coordinates. Sampling reverses both maps; a `1e-7` unit-interval clamp avoids rounded samples at the bounds.

## Training

The dataset contains 6,000 training, 600 validation and 128 evaluation cases from separate seeded Latin-hypercube designs. Each case contains parameters, the source and 20 numerical observations on a 65-node spatial grid. Noise scales are log-uniform on the range above, with fresh Gaussian noise added at each training step.

Training pairs use the generating `D,k` as targets. They contain no posterior-grid labels, correction anchors or DeepONet predictions. Normalization is fitted on training conditions. Validation uses fixed noisy observations and selects the checkpoint.

Optimization uses 8,000 steps, batch size 256, Adam, gradient clipping and cosine decay from `5e-4` to `5e-5`, with seed 20261202. The saved checkpoint is from step 7,300. This objective learns a conditional density from simulator pairs; it has no additional PDE-residual term.

## Evaluation

- Flow density is compared with the 41×41 numerical reference posterior. The grid integral is also recorded to check resolution.
- The original inverse case uses 10,000 generated samples for means, intervals and distribution plots.
- The 128 held-out cases use 1,024 draws each for marginal interval coverage and truth-rank histograms. This set is used only for evaluation.
- Sixty-four main-case draws are replayed on the 129-node solver. The plotted band describes latent response variation, excluding new measurement noise.

The reference case checks one source and observation layout. The coverage study is small and uses the same simulator and noise family as training. Multimodal posterior recovery and real-data calibration have not been tested.

## Commands

Sample with the included weights:

```bash
python -m opentwin.sample_posterior --checkpoint artifacts/conditional_flow.pt --observations results/posterior.npz --source 2.1 0.15 -0.12 --sigma 0.01 --samples 10000 --output outputs/generated_posterior.npz
```

Input is a NumPy archive with `coordinates[20,2]` and `measurements[20]`. Output contains `samples[count,2]` and the supplied conditions.

Train and evaluate:

```bash
python -m opentwin.train_posterior --output outputs/conditional
```

A matching simulation cache is reused on later runs. Change the output directory when changing dataset sizes or seed. Data, samples, metrics and histories are under `results/conditional/`; weights are under `artifacts/`. See [results](../results/conditional-generation.md).

Training required 6,728 simulation cases including validation/evaluation data. New conditions can be sampled without further solver calls, but the numerical reference and predictive checks add evaluation work. Flexible sensor sets, correlated or unknown noise, more unknown parameters and conditional diffusion are possible extensions.

## References

[Real NVP](https://arxiv.org/abs/1605.08803) · [Simulation-based inference benchmark](https://proceedings.mlr.press/v130/lueckmann21a.html) · [Conditional diffusion alternative](https://proceedings.mlr.press/v258/chen25d.html)
