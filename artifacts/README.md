# Checkpoints

All weights were trained on this project's synthetic data. Parameters and fields are dimensionless.

| File | Contents | Command |
|---|---|---|
| `operator.pt` | 14,209-parameter forward DeepONet; width, rank and `D,k,a0,a1,a2` schema | `python -m opentwin.predict` |
| `inverse_pinn.pt` | Field network and fitted parameters for the original observation case | Load with `InversePINN` |
| `inverse_operator.pt` | Deterministic inverse encoder, field decoder, normalization and observation layout | `python -m opentwin.solve_inverse --method operator` |
| `sensor_inverse.pt` | Variable-layout set encoder and DeepONet decoder; validation-selected seed | `python -m opentwin.solve_inverse --method set-operator` |
| `conditional_flow.pt` | 125,196-parameter RealNVP, normalization, bounds, layout and noise range | `python -m opentwin.sample_posterior` |
| `sensor_design/*_pinn.pt` | Three per-case PINN fits for eight-point layouts | [Measurement study](../results/sensor-design.md) |

Load checkpoints with `torch.load(path, map_location="cpu", weights_only=True)`. `manifest.json` lists weight and result-array hashes. These hashes identify the saved files; a new training run may differ across library versions or hardware.

Both inverse encoders use synthetic parameter labels during training. The set encoder supports masked, variable-length batches; its declared training range is 4–24 observations. [Three-seed weights and results](../results/variable-sensors.md) document its selection. Per-case PINNs use the observed values and PDE. The flow learns from simulator pairs. Input ranges and layouts are documented in [methods](../docs/methods.md), [deterministic inversion](../docs/deterministic-inverse.md) and [conditional generation](../docs/conditional-generation.md).

MIT license.
