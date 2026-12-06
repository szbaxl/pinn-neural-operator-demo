# Connection to physics-informed device digital twins

The motivating research combines a physical simulator, uncertain parameter inference, a neural surrogate and inverse design from sparse measurements. This demo implements those transferable methods in a simpler transport-reaction domain so that every stage has a numerical reference.

| Research requirement | Implemented here | Not yet established |
|---|---|---|
| Predictive physical twin | Nonlinear PDE reference and a reusable operator surrogate | A calibrated physical device twin |
| Sparse measurements + PDE | Single-instance inverse PINN, bounded physical parameters | Robust identification across experimental campaigns |
| Non-Bayesian inverse prediction | Trained deterministic inverse encoder/field decoder with PDE residual, plus standalone per-case PINN | Certified identification, arbitrary-layout encoder generalization |
| Operator learning | Source-function sensor branch, coordinate trunk and physics residual | Broad arbitrary-function/topology generalization |
| Posterior approximation | Conditional generative flow plus operator-based likelihood, checked against a numerical posterior | High-dimensional and variable-geometry posterior estimation |
| Uncertainty quantification | Explicit noise likelihood, posterior marginals, discrepancy sensitivity | Empirical coverage across repeated real experiments |
| Inverse design | Differentiable source optimization and independent replay | Manufactured device geometries and hardware performance |

## Deliberate choices

DeepONet gives continuous coordinate derivatives directly, which makes PDE residual verification and arbitrary point observations easy to inspect. A two-parameter quadrature posterior supplies a transparent reference for the implemented conditional normalizing-flow generator. A simple source-design problem lets us verify a proposed decision with a finer solver. The generative model uses numerical simulation pairs and known-noise conditioning; it does not add a PDE-residual loss or implement conditional diffusion.

The cubic reaction term tests nonlinear behavior while retaining a tractable forward simulator. It does not stand in for Poisson electrostatics, ion drift, Butler–Volmer interfaces or hysteretic polarization dynamics. There are no transistor conductance measurements, geometry-calibrated material parameters or fabricated devices in this repository.

## Remaining work before a paper-level study

1. Multi-seed ablations with matched wall-clock budgets and uncertainty on reported improvements.
2. Broader source ensembles, unknown boundaries, observation-noise sensitivity and identifiability maps.
3. Posterior predictive checks across many generating parameters and repeated noisy experiments.
4. Correlated, parameter-dependent surrogate-discrepancy models, plus posterior sensitivity to grid resolution.
5. A verified multiphysics simulator adapter with documented units, discretization and experimental provenance.
6. Extend the implemented conditional flow to more unknowns, unknown noise and flexible sensor sets; compare alternative conditional generative architectures against independently validated references.

This scope is suitable for demonstrating serious implementation and research judgment while avoiding unsupported claims of publication novelty or device readiness.
