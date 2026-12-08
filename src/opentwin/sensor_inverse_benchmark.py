"""Matched observation sets for neural, numerical and per-case PINN inversion."""
import time
import numpy as np
import torch
from .learning import fit_pinn
from .models import pde_residual
from .physics import BOUNDS, observe, solve
from .sensor_design import fit_numerical
from .sensor_inverse import make_sensor_batch


def parameter_metrics(prediction, truth):
    error = prediction-truth
    return {"D_rmse": float(np.mean(error[:, 0]**2)**.5),
            "k_rmse": float(np.mean(error[:, 1]**2)**.5),
            "normalized_parameter_rmse": float(np.mean((error/np.diff(BOUNDS[:2], axis=1).ravel())**2)**.5)}


def summarize(runs):
    keys = runs[0].keys()
    return {"mean": {key: float(np.mean([run[key] for run in runs])) for key in keys},
            "std": {key: float(np.std([run[key] for run in runs], ddof=1)) if len(runs) > 1 else 0. for key in keys}}


def evaluation_sets(theta, seed):
    rng = np.random.default_rng(seed)
    coordinates = rng.uniform([.1, .1], [.9, 1.], (len(theta), 32, 2))
    standard_noise = rng.normal(size=(len(theta), 32))
    clean = np.stack([observe(row, points, nx=129) for row, points in zip(theta, coordinates)])
    sets = {}
    for count in (8, 20):
        for sigma in (.01, .03):
            label = f"random_{count}_sigma{int(1000*sigma):03d}"
            sets[label] = make_sensor_batch(coordinates[:, :count], clean[:, :count]+sigma*standard_noise[:, :count], theta[:, 2:], sigma)
    sets["random_32_sigma010"] = make_sensor_batch(coordinates, clean+.01*standard_noise, theta[:, 2:], .01)
    late = coordinates[:, :20].copy()
    late[..., 1] = .7+(late[..., 1]-.1)/.9*.3
    late_clean = np.stack([observe(row, points, nx=129) for row, points in zip(theta, late)])
    sets["late_20_sigma010"] = make_sensor_batch(late, late_clean+.01*standard_noise[:, :20], theta[:, 2:], .01)
    return sets


def neural_metrics(model, batch, truth, query, reference, baseline_cases):
    model.eval()
    with torch.no_grad():
        parameters = model.parameters_from_observations(batch).numpy()
        fields = model(batch, query).numpy()
        observed = model.at_observations(batch).numpy()
    relative = np.linalg.norm(fields-reference, axis=1)/np.linalg.norm(reference, axis=1)
    error = np.sqrt(np.mean((observed-batch.measurements.numpy())**2, axis=1))
    metrics = parameter_metrics(parameters, truth[:, :2])
    metrics.update(field_relative_l2=float(relative.mean()), observation_rmse=float(np.mean(error**2)**.5))
    collocation = torch.rand(len(truth)*4, 2, generator=torch.Generator().manual_seed(81), requires_grad=True)
    value, physical = model.paired(batch.repeat_interleave(4), collocation)
    metrics["pde_residual_rms"] = float(pde_residual(value, collocation, physical).detach().square().mean().sqrt())
    single = batch.select(slice(0, 1))
    with torch.no_grad():
        model.parameters_from_observations(single)
        start = time.perf_counter()
        for _ in range(100):
            model.parameters_from_observations(single)
    metrics["warm_point_prediction_ms"] = (time.perf_counter()-start)*10
    paired = None
    if baseline_cases:
        replay = [observe(np.r_[parameters[i], truth[i, 2:]], batch.coordinates[i].numpy(), nx=129)
                  for i in range(baseline_cases)]
        paired = parameter_metrics(parameters[:baseline_cases], truth[:baseline_cases, :2])
        paired.update(field_relative_l2=float(relative[:baseline_cases].mean()),
                      numerical_replay_rmse=float(np.mean((np.asarray(replay)-batch.measurements[:baseline_cases].numpy())**2)**.5))
    return metrics, paired, {"parameters": parameters, "field_relative_l2": relative, "observation_rmse": error}


def benchmark(models, data, seed, baseline_cases=4, pinn_steps=3000):
    theta = data["theta"].numpy()
    xx, tt = np.meshgrid(np.linspace(0, 1, 65), np.linspace(0, 1, 41))
    query = torch.tensor(np.c_[xx.ravel(), tt.ravel()], dtype=torch.float32)
    reference = data["fields"][:, :, ::2].numpy().reshape(len(theta), -1)
    sets = evaluation_sets(theta, seed)
    report, arrays = {}, {"truth": theta, "reference_fields": data["fields"].numpy()}
    for label, batch in sets.items():
        matched = baseline_cases if label.startswith(("random_8_", "random_20_")) else 0
        report[label] = {"observations": batch.mask.shape[1], "sigma": float(batch.sigma[0]), "neural": {}, "paired": {}}
        arrays[label+"_coordinates"] = batch.coordinates.numpy()
        arrays[label+"_measurements"] = batch.measurements.numpy()
        for method, runs in models.items():
            metrics, paired = [], []
            for training_seed, model in runs:
                score, pair_score, prediction = neural_metrics(model, batch, theta, query, reference, matched)
                metrics.append(score)
                if pair_score is not None:
                    paired.append(pair_score)
                for name, value in prediction.items():
                    arrays[f"{label}_{method}_{training_seed}_{name}"] = value
            report[label]["neural"][method] = {"runs": metrics, **summarize(metrics)}
            if paired:
                report[label]["paired"][method] = {"runs": paired, **summarize(paired)}
        if matched:
            for method in ("numerical", "pinn"):
                estimates, relative, replay_errors, seconds, diagnostics = [], [], [], [], []
                for i in range(matched):
                    coordinates, measured = batch.coordinates[i].numpy(), batch.measurements[i].numpy()
                    start = time.perf_counter()
                    if method == "numerical":
                        dk, diagnostic = fit_numerical(coordinates, measured, theta[i, 2:], sigma=float(batch.sigma[i]))
                        elapsed = time.perf_counter()-start
                        field = solve(np.r_[dk, theta[i, 2:]], nx=129)[2][:, ::2].ravel()
                    else:
                        fitted, history = fit_pinn(coordinates, measured, theta[i, 2:], steps=pinn_steps, seed=seed+i)
                        elapsed = time.perf_counter()-start
                        with torch.no_grad():
                            dk, field = fitted.theta()[:2].numpy(), fitted(query).numpy()
                        diagnostic = {"last_loss": history[-1]}
                    replay = observe(np.r_[dk, theta[i, 2:]], coordinates, nx=129)
                    estimates.append(dk)
                    relative.append(np.linalg.norm(field-reference[i])/np.linalg.norm(reference[i]))
                    replay_errors.append(np.mean((replay-measured)**2))
                    seconds.append(elapsed)
                    diagnostics.append(diagnostic)
                score = parameter_metrics(np.asarray(estimates), theta[:matched, :2])
                score.update(field_relative_l2=float(np.mean(relative)), numerical_replay_rmse=float(np.mean(replay_errors)**.5))
                report[label]["paired"][method] = {"metrics": score, "mean_fit_seconds": float(np.mean(seconds)), "diagnostics": diagnostics}
                arrays[label+"_"+method+"_parameters"] = np.asarray(estimates)
                arrays[label+"_"+method+"_field_relative_l2"] = np.asarray(relative)
        print(f"Evaluated {label}; matched baseline cases={matched}", flush=True)
    return report, arrays
