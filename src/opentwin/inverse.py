"""Grid posterior calculation and source optimization."""
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.interpolate import RBFInterpolator
from .physics import BOUNDS, observe


def parameter_grid(size=41):
    if size < 3:
        raise ValueError("Quadrature needs at least 3 points per parameter")
    d, k = [np.linspace(*interval, size) for interval in BOUNDS[:2]]
    dd, kk = np.meshgrid(d, k, indexing="ij")
    return d, k, np.column_stack([dd.ravel(), kk.ravel()])


def posterior(predictions, measurements, sigma, d, k):
    """Uniform bounded prior, known independent Gaussian observation noise.

    Trapezoidal endpoint weights are included; returned mass sums to one.
    """
    if sigma <= 0 or not np.isfinite(sigma):
        raise ValueError("Observation standard deviation must be positive")
    log_likelihood = -.5*np.sum(((predictions-measurements)/sigma)**2, axis=-1)
    weights = np.ones((len(d), len(k)))
    weights[[0, -1], :] *= .5
    weights[:, [0, -1]] *= .5
    logs = log_likelihood.reshape(len(d), len(k))+np.log(weights)
    mass = np.exp(logs-logsumexp(logs))
    marginals = (mass.sum(1), mass.sum(0))
    means = [float(m@axis) for m, axis in zip(marginals, (d, k))]
    intervals = [[float(np.interp(q, np.cumsum(m), axis)) for q in (.025, .975)]
                 for m, axis in zip(marginals, (d, k))]
    map_index = np.unravel_index(log_likelihood.argmax(), mass.shape)
    return mass, {"mean": means, "interval_95": intervals,
                  "map": [float(d[map_index[0]]), float(k[map_index[1]])]}


def operator_observations(model, theta, coordinates):
    with torch.no_grad():
        values = model(torch.tensor(theta, dtype=torch.float32), torch.tensor(coordinates, dtype=torch.float32))
    return values.numpy()


def correct_surrogate(surrogate, numerical, d, k):
    """Fit observation discrepancy on fixed numerical anchors.

    Other reference rows are held out for evaluation.
    """
    size = len(d)
    indices = np.unique(np.linspace(0, size-1, min(9, size)).astype(int))
    ii, jj = np.meshgrid(indices, indices, indexing="ij")
    anchors = (ii*len(k)+jj).ravel()
    dd, kk = np.meshgrid(d, k, indexing="ij")
    unit = np.c_[((dd-d[0])/(d[-1]-d[0])).ravel(), ((kk-k[0])/(k[-1]-k[0])).ravel()]
    delta = numerical[anchors]-surrogate[anchors]
    interpolator = RBFInterpolator(unit[anchors], delta, kernel="thin_plate_spline", smoothing=1e-8)
    corrected = surrogate+interpolator(unit)
    held_out = np.ones(len(unit), dtype=bool)
    held_out[anchors] = False
    validation_rmse = float(np.mean((corrected[held_out]-numerical[held_out])**2)**.5) if held_out.any() else None
    return corrected, {"anchor_solver_calls": len(anchors),
                       "anchor_selection": "Fixed uniform parameter grid, independent of measurements and posterior values",
                       "non_anchor_observation_prediction_rmse": validation_rmse}


def infer(model, coefficients, coordinates, measurements, sigma=.01, size=41, discrepancy=0.):
    d, k, grid = parameter_grid(size)
    theta = np.c_[grid, np.tile(coefficients, (len(grid), 1))]
    surrogate = operator_observations(model, theta, coordinates)
    numerical = []
    for i, parameters in enumerate(theta):
        numerical.append(observe(parameters, coordinates))
        if (i+1) % 400 == 0:
            print(f"Reference posterior: {i+1}/{len(theta)} PDE solves", flush=True)
    numerical = np.stack(numerical)
    raw_mass, raw_summary = posterior(surrogate, measurements, sigma, d, k)
    inflated_mass, inflated_summary = posterior(surrogate, measurements, np.hypot(sigma, discrepancy), d, k)
    reference_mass, reference_summary = posterior(numerical, measurements, sigma, d, k)
    corrected_values, correction_info = correct_surrogate(surrogate, numerical, d, k)
    corrected_mass, corrected_summary = posterior(corrected_values, measurements, sigma, d, k)
    # Compare with the nested coarse quadrature rule.
    _, coarse = posterior(numerical.reshape(size, size, -1)[::2, ::2].reshape(-1, len(measurements)),
                          measurements, sigma, d[::2], k[::2])
    report = {"noise_std": sigma, "validation_discrepancy_rms": discrepancy,
              "raw_surrogate": raw_summary, "inflated_likelihood": inflated_summary,
              "numerical_reference": reference_summary,
              "anchor_corrected": corrected_summary, "anchor_correction": correction_info,
              "total_variation_raw_vs_reference": float(.5*np.abs(raw_mass-reference_mass).sum()),
              "total_variation_inflated_vs_reference": float(.5*np.abs(inflated_mass-reference_mass).sum()),
              "total_variation_anchor_corrected_vs_reference": float(.5*np.abs(corrected_mass-reference_mass).sum()),
              "coarse_vs_fine_reference_mean_shift": (np.array(coarse["mean"])-reference_summary["mean"]).tolist(),
              "grid_size": size, "reference_solver_calls": len(theta)}
    return report, {"d": d, "k": k, "raw": raw_mass, "inflated": inflated_mass, "corrected": corrected_mass,
                    "reference": reference_mass, "coordinates": coordinates,
                    "measurements": measurements, "surrogate_values": surrogate,
                    "reference_values": numerical}


def design(model, physical, coordinates, target, initial=(1.5, 0., 0.)):
    """Optimize bounded source coefficients through DeepONet."""
    coords = torch.tensor(coordinates, dtype=torch.float32)
    target_t = torch.tensor(target, dtype=torch.float32)
    physical_t = torch.tensor(physical, dtype=torch.float32)
    history = []
    def objective(coefficients):
        c = torch.tensor(coefficients, dtype=torch.float32, requires_grad=True)
        theta = torch.cat([physical_t, c])[None, :]
        prediction = model(theta, coords)[0]
        loss = (prediction-target_t).square().mean()
        gradient = torch.autograd.grad(loss, c)[0]
        history.append(float(loss.detach()))
        return float(loss.detach()), gradient.detach().numpy().astype(float)
    result = minimize(objective, initial, method="L-BFGS-B", jac=True,
                      bounds=BOUNDS[2:].tolist(), options={"maxiter": 120, "ftol": 1e-12, "gtol": 1e-8})
    optimized = np.r_[physical, result.x]
    prediction = operator_observations(model, optimized[None, :], coordinates)[0]
    replay = observe(optimized, coordinates, nx=129)
    initial_replay = observe(np.r_[physical, initial], coordinates, nx=129)
    report = {"source_coefficients": result.x.tolist(), "optimizer_success": bool(result.success),
              "optimizer_message": str(result.message), "objective_evaluations": result.nfev,
              "surrogate_target_rmse": float(np.mean((prediction-target)**2)**.5),
              "numerical_replay_target_rmse": float(np.mean((replay-target)**2)**.5),
              "initial_numerical_target_rmse": float(np.mean((initial_replay-target)**2)**.5)}
    return report, {"coordinates": coordinates, "target": target, "surrogate": prediction,
                    "replay": replay, "initial": initial_replay, "loss_history": np.array(history)}
