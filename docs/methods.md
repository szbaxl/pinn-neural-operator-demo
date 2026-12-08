# Model and methods

## Reference equation

All variables are dimensionless:

```math
u_t-Du_{xx}+ku^3-s(x)h(t)=0,\quad
s(x)=\sin(\pi x)[a_0+a_1\cos(\pi x)+a_2\cos(2\pi x)],\quad
h(t)=1+0.5\sin(2\pi t).
```

Initial and Dirichlet boundary values are zero. Parameter ranges are `D ∈ [0.03,0.18]`, `k ∈ [0.3,2.5]`, `a0 ∈ [1,3]`, and `a1,a2 ∈ [-0.35,0.35]`. The sampled source is nonnegative. The lower-diffusivity test uses `D ∈ [0.012,0.027]`.

Spatial derivatives use a centered second-order Laplacian. SciPy BDF integrates the interior nodes with sparse Jacobian `D L − diag(3 k u²)`, `rtol=1e-7`, and `atol=1e-9`. The `k=0` sinusoidal solution provides an analytic test. Observations are generated on 129 nodes; posterior likelihoods use 65 nodes, with a separate refinement check.

## Forward DeepONet

The branch input contains 17 source samples divided by 2 and two linearly scaled physical parameters. Branch and trunk are width-64 tanh MLPs with two hidden layers and rank-32 outputs. Trunk features are `(2x−1, 2t−1, sin πx, cos πx, sin 2πt, cos 2πt)`.

The scaled branch/trunk inner product plus a bias is multiplied by `4x(1−x)t`, enforcing the boundary and initial conditions. Field positivity is not enforced, and the PDE enters as a soft loss. Source variation is restricted to the three-coefficient family above.

The data loss is field MSE. The physics branch adds `0.02 * mean(PDE_residual²)`, evaluated by coordinate autodiff. Each step samples 16 cases and 192 supervised coordinates; the physics branch adds 128 continuous collocation pairs. Residual derivatives use one coordinate per parameter row to keep case gradients separate.

Both continuations start from the same data fit and use the same schedule and step count. Their minibatch streams differ once physics sampling consumes random draws. The extra derivatives also increase compute. Validation MSE selects each checkpoint; test and OOD cases are reserved for evaluation.

## Inverse PINN

A width-64 coordinate MLP reconstructs the field using the same constraint envelope. Two trainable logits map into the physical parameter ranges. Initial values are `(0.105,1.4)`. The loss is `100 * observation_MSE + PDE_residual_MSE`, using 256 fresh collocation points per step. Network and parameter-logit learning rates are 0.002 and 0.005. Fitting uses the known source and observed values, without physical-parameter or full-field labels.

This gives a regularized point estimate. The observation weight is fixed and can affect the recovered parameters. The trained inverse encoder is described separately in [deterministic-inverse.md](deterministic-inverse.md).

## Grid posterior and discrepancy correction

Twenty observations at four positions and five times have independent Gaussian noise with known standard deviation 0.01. The source is known; `D,k` have bounded uniform priors. Log likelihood is `−0.5 * sum((predicted−measured)² / sigma²)`.

A 41×41 grid uses trapezoidal endpoint weights and log-sum-exp normalization. Outputs include marginal means, discrete equal-tail 95% intervals, a grid MAP and a nested 21×21 rule check. Four likelihoods are compared: numerical, raw DeepONet, DeepONet with variance inflation, and anchor-corrected DeepONet.

Variance inflation uses `sigma_eff = sqrt(sigma² + validation_RMSE²)`, with RMSE measured at the observation coordinates on validation cases. This scalar correction assumes zero-mean, uncorrelated discrepancy and misses systematic or parameter-dependent bias.

The anchor method fits numerical-minus-surrogate observations on a fixed 9×9 parameter grid using a thin-plate RBF interpolator. The other reference rows are held out from that fit. Anchors depend on the known source, observation positions and parameter range. Changing those conditions requires new numerical evaluations.

The full reference posterior costs 1,681 solves in this benchmark. Of those, 81 rows fit the correction and the remainder check it. The [conditional flow](conditional-generation.md) is a separate learned posterior estimator.

## Source design and evaluation

With `D,k` fixed, bounded L-BFGS-B optimizes the three source coefficients using autograd through DeepONet. Targets come from the 129-node solver. The optimized source is checked with that solver, recording initial, neural and numerical response RMSE plus optimizer status. L-BFGS-B provides a local solution.

Relative field L2 is calculated per case and then averaged; absolute RMSE pools field values. PDE residual RMS uses new continuous points. Warm forward timing compares a single 65×41 output field with the solver; it excludes loading, training, posterior inference and design.
