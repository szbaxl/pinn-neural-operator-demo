# Scope and next steps

The examples use a one-dimensional diffusion–reaction equation with a cubic sink and a three-coefficient source. They cover forward learning, sparse inverse problems, posterior estimation and input design. All data is synthetic.

## Assumptions

- The governing equation, boundary values and source are known for parameter identification.
- Only `D,k` are unknown. The flow also receives a known observation-noise scale.
- The original inverse encoder and conditional flow use a fixed 20-point layout. The set encoder is trained on 4–24 variable points. Per-case PINNs accept other point layouts.
- Training sources belong to a finite-dimensional family. Generalization to arbitrary source functions has not been tested.
- The variable-layout comparison uses three training seeds and 64 physical test cases; earlier studies use one seed. Reported coverage is empirical, conditional on the simulator and noise assumptions.

This equation omits electrostatic drift, interface reactions and polarization dynamics. A device application would need the corresponding multiphysics model, dimensional quantities and experimental data.

## Numerical recovery

The learning-assisted recovery study adds tangent-linear derivatives, bounded numerical refinement and installed-wheel verification. It reuses the earlier cases for solver development and reports both improvements and noise-driven estimation failures. Source/noise remain known, and numerical convergence does not establish physical-parameter accuracy. [Methods](refinement.md) and [results](../results/refinement.md).

## Next steps

1. Repeat ablations over several seeds and compare at matched wall-clock budgets.
2. Vary source families, boundaries and noise; map parameter identifiability over the domain.
3. Evaluate posterior coverage on repeated experiments at fixed physical conditions.
4. Model correlated and parameter-dependent surrogate discrepancy.
5. Extend the set encoder to unknown noise, correlated errors and more physical unknowns.
6. Add a dimensional simulator and document its experimental calibration.

Methods and current results are linked from the [README](../README.md).
