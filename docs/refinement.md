# Learning-assisted PDE parameter recovery

The observation-set network supplies an initial `(D,k)` estimate. A numerical refinement then minimizes measurement misfit with the PDE model, using tangent-linear derivatives and bounded Gauss–Newton steps. Refinement is optional: fitting noisy observations more closely can increase parameter error.

## Tangent equations

Let `L` be the discrete Dirichlet Laplacian and let `z` denote parameters scaled to `[0,1]`. With interval widths `w_D=0.15`, `w_k=2.2`, define `v_D = du/dz_D`, `v_k = du/dz_k`:

```math
\dot u = DLu-ku^3+f(t), \qquad A = DL-\operatorname{diag}(3ku^2),
```

```math
\dot v_D = A v_D+w_D Lu, \qquad
\dot v_k = A v_k-w_k u^3.
```

Initial and boundary sensitivities are zero. A single sparse BDF integration evolves all three fields. The analytic Jacobian with respect to the augmented state is block lower triangular:

```math
\begin{bmatrix}
A & 0 & 0 \\
 w_D L-\operatorname{diag}(6kuv_D) & A & 0 \\
 -\operatorname{diag}(6kuv_k+3w_k u^2) & 0 & A
\end{bmatrix}.
```

[`sensitivities.py`](../src/opentwin/sensitivities.py) implements these equations, the sparse state Jacobian and observation interpolation. Tests compare the state Jacobian with a directional finite difference, parameter derivatives with independent PDE differences, and diffusion sensitivity with an analytic linear-limit solution under mesh refinement.

## Bounded Gauss–Newton

The scaled residual is `r=(predicted-measured)/sigma`, with Jacobian `J=dr/dz`. Each step solves:

```math
\min_{-z \leq d \leq 1-z} \|Jd+r\|^2+\lambda\|d\|^2.
```

For this small inverse problem, the implementation enumerates the active faces of the box. Free variables on each face are solved through the augmented least-squares system `[J; sqrt(lambda) I]`, using `numpy.linalg.lstsq`. It avoids forming the normal equations. The feasible face with the lowest quadratic objective supplies the trial direction.

This handles coupled bounds directly. Clipping an unconstrained step can leave the other parameter far from its conditional optimum. The [boundary regression fixture](../tests/fixtures/coupled_boundary_case.json) records a noisy eight-point case and a SciPy reference cost; its test guards against that failure.

Armijo backtracking accepts only data-misfit decreases, while damping increases after rejected trials and decreases after accepted steps. The algorithm supports 1–4 parameters because face enumeration grows as `3^p`; it is not intended for high-dimensional inversion. The PDE wrapper infers two parameters.

Stop reasons are explicit: projected-gradient, step or cost tolerance, iteration/evaluation limit, or line-search failure. All accepted iterates and work counts are recorded. Numerical Jacobian rank, singular values, condition number and active bounds are reported separately from optimizer termination. Rank deficiency never produces a finite condition number.

## Inference

```bash
python -m opentwin.solve_inverse --method set-operator --observations results/variable_sensors/example_observations.npz --source 2.1 0.15 -0.12 --sigma 0.01 --refine --verify --output outputs/refined_inverse.npz
```

The initial network receives only coordinates, measured values and known source/noise. Refinement uses the same information and the PDE; it receives no physical-parameter labels. The fit uses 65 spatial nodes. After refinement, the command rebuilds the output field with 129 nodes and the final parameters. `field_backend` identifies this numerical field so it cannot be confused with the original neural decoder output. Initial parameters remain in the archive.

A PINN checkpoint exported by the same command stores the PINN before numerical refinement. Its metadata identifies those pre-refinement parameters; the NPZ contains the final numerical estimate and field.

## Controlled comparison

```bash
python -m opentwin.refinement_study --output outputs/refinement
python -m opentwin.refinement_report --results outputs/refinement
```

The comparison reuses 64 physical cases from the variable-layout study under five observation conditions. Each condition runs the same bounded solver from the learned estimate and the physical midpoint. The first eight cases also use SciPy's trust-region reflective solver with the same tangent derivative backend. This isolates optimizer behavior; it is not an independent physical simulator.

The study records parameter errors, fine-grid replay errors, objective decrease, active bounds, stop reasons, augmented solves and wall time. An augmented solve evolves three fields and should not be counted as an ordinary single-field PDE solve. Timing comparisons between the two starts use this same augmented solver. Neural model loading and previous training are excluded from fit time.

Both initial and refined field scores use numerical replay on 129 nodes, compared on a common 65-node output grid. They therefore measure parameter consistency under the same physical model, rather than mixing a neural field with a numerical field. Physical parameters are used only for evaluation and post-hoc case selection.

The evaluation cases have also been used to diagnose optimizer regressions. Results are descriptive solver comparisons, not a new untouched ML test set. The failure-case figure selects the largest parameter-error increase after fitting and labels that selection explicitly.

## Scope

The governing equation, source and noise scale are assumed known. Fitting the correct synthetic PDE cannot validate a device model. A decreasing objective does not establish unique parameter identification, and local full rank does not establish useful uncertainty bounds. High-noise measurements can favor a least-squares solution farther from the generating parameters than the learned initial estimate. Parameter-MSE warm-up favors a conditional mean under the training distribution, whereas least squares fits one noisy observation set. The deployed network also has joint reconstruction/PDE losses, so it is not treated as an exact posterior-mean estimator.

Recorded local dependencies are NumPy 1.26.4, SciPy 1.13.1 and CPU PyTorch 2.12.0. The [SciPy least-squares documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html) describes the separate trust-region reference implementation.
