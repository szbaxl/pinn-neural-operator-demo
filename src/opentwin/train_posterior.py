"""Train a conditional flow on noisy PDE observations."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from scipy.special import logsumexp

from .physics import sample_parameters, observe, BOUNDS
from .conditional_flow import ConditionalPosterior, conditions, observation_layout


def simulate(count, seed):
    parameters = sample_parameters(count, seed)
    coordinates = observation_layout()
    clean = []
    start = time.perf_counter()
    for i, theta in enumerate(parameters):
        clean.append(observe(theta, coordinates))
        if (i+1) % 1000 == 0:
            print(f"Simulation seed={seed}: {i+1}/{count}", flush=True)
    rng = np.random.default_rng(seed+100)
    sigma = np.exp(rng.uniform(np.log(.01), np.log(.03), count))
    return {"theta": parameters.astype(np.float32), "clean": np.asarray(clean, dtype=np.float32),
            "sigma": sigma.astype(np.float32), "seconds": time.perf_counter()-start}


def fit(train, validation, steps, seed):
    torch.manual_seed(seed)
    model = ConditionalPosterior()
    rng = np.random.default_rng(seed+200)
    val_noisy = validation["clean"]+rng.normal(size=validation["clean"].shape)*validation["sigma"][:, None]
    val_c = torch.tensor(conditions(val_noisy, validation["theta"][:, 2:], validation["sigma"]))
    val_theta = torch.tensor(validation["theta"][:, :2])
    clean = torch.tensor(train["clean"])
    source = train["theta"][:, 2:]
    sigma = torch.tensor(train["sigma"])
    theta = torch.tensor(train["theta"][:, :2])
    training_condition = torch.tensor(conditions(train["clean"], source, train["sigma"]))
    with torch.no_grad():
        model.condition_mean.copy_(training_condition.mean(0))
        model.condition_std.copy_(training_condition.std(0).clamp(min=1e-4))
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=5e-5)
    best_loss, best_state, best_step = float("inf"), None, 0
    history = []
    start = time.perf_counter()
    for step in range(steps):
        indices = torch.randint(len(theta), (256,))
        batch = training_condition[indices].clone()
        batch[:, :20] = clean[indices]+torch.randn_like(clean[indices])*sigma[indices, None]
        loss = -model.log_prob(theta[indices], batch).mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
        optimizer.step()
        scheduler.step()
        if (step+1) % 100 == 0 or step == steps-1:
            with torch.no_grad():
                validation_loss = float(-model.log_prob(val_theta, val_c).mean())
            history.append({"step": step+1, "train_nll": float(loss.detach()), "validation_nll": validation_loss})
            if validation_loss < best_loss:
                best_loss, best_step, best_state = validation_loss, step+1, copy.deepcopy(model.state_dict())
            if (step+1) % 1000 == 0:
                print(f"Conditional flow step={step+1}: validation NLL={validation_loss:.4f}", flush=True)
    model.load_state_dict(best_state)
    model.eval()
    return model, history, {"training_seconds": time.perf_counter()-start, "best_validation_nll": best_loss,
                             "best_step": best_step, "parameters": sum(p.numel() for p in model.parameters())}


def grid_comparison(model, posterior_file, main_condition, samples):
    reference = np.load(posterior_file, allow_pickle=False)
    d, k = reference["d"], reference["k"]
    dd, kk = np.meshgrid(d, k, indexing="ij")
    grid = torch.tensor(np.c_[dd.ravel(), kk.ravel()], dtype=torch.float32)
    c = main_condition.expand(len(grid), -1)
    with torch.no_grad():
        log_density = model.log_prob(grid, c).numpy().astype(float).reshape(len(d), len(k))
    weights = np.ones_like(log_density)
    weights[[0, -1]] *= .5
    weights[:, [0, -1]] *= .5
    log_mass = log_density+np.log(weights)
    mass = np.exp(log_mass-logsumexp(log_mass))
    area = (d[1]-d[0])*(k[1]-k[0])
    integral = float(np.exp(logsumexp(log_mass))*area)
    truth = reference["reference"]
    means = samples.mean(0)
    intervals = np.quantile(samples, [.025, .975], axis=0).T
    ref_means = np.array([truth.sum(1)@d, truth.sum(0)@k])
    return {"mean": means.tolist(), "interval_95": intervals.tolist(),
            "reference_mean": ref_means.tolist(),
            "absolute_mean_error": np.abs(means-ref_means).tolist(),
            "total_variation_on_reference_grid": float(.5*np.abs(mass-truth).sum()),
            "flow_density_integral_on_reference_grid": integral,
            "reference_grid_size": len(d)}, mass


def calibration(model, data, seed, count=1024):
    rng = np.random.default_rng(seed)
    noisy = data["clean"]+rng.normal(size=data["clean"].shape)*data["sigma"][:, None]
    c = torch.tensor(conditions(noisy, data["theta"][:, 2:], data["sigma"]))
    draws = model.sample(c, count, generator=torch.Generator().manual_seed(seed)).numpy()
    truth = data["theta"][:, :2]
    metrics = {"cases": len(truth), "samples_per_case": count, "known_noise_range": [.01, .03]}
    for probability in (.5, .8, .9, .95):
        lower, upper = np.quantile(draws, [(1-probability)/2, (1+probability)/2], axis=1)
        metrics[f"coverage_{probability:g}"] = ((truth >= lower) & (truth <= upper)).mean(0).tolist()
    ranks = (draws < truth[:, None]).mean(1)
    metrics["rank_mean"] = ranks.mean(0).tolist()
    metrics["posterior_mean_rmse"] = np.sqrt(np.mean((draws.mean(1)-truth)**2, axis=0)).tolist()
    return metrics, {"truth": truth, "ranks": ranks, "samples": draws, "noisy": noisy,
                     "source": data["theta"][:, 2:], "sigma": data["sigma"]}


def run(args):
    if min(args.train, args.validation, args.calibration, args.steps, args.samples) < 1:
        raise ValueError("All experiment sizes must be positive")
    torch.set_num_threads(2)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    cache = out/"simulations.npz"
    signature = [args.train, args.validation, args.calibration, args.seed]
    if cache.exists():
        saved = np.load(cache, allow_pickle=False)
        if saved["signature"].tolist() != signature:
            raise ValueError("Simulation cache configuration differs; choose a new output directory")
        data = {split: {name: saved[f"{split}_{name}"] for name in ("theta", "clean", "sigma", "seconds")}
                for split in ("train", "validation", "calibration")}
    else:
        data = {split: simulate(n, args.seed+i) for i, (split, n) in enumerate(
            [("train", args.train), ("validation", args.validation), ("calibration", args.calibration)])}
        np.savez_compressed(cache, signature=signature,
                            **{f"{split}_{name}": value for split, values in data.items() for name, value in values.items()})
    model, history, metrics = fit(data["train"], data["validation"], args.steps, args.seed)
    reference = np.load(args.reference, allow_pickle=False)
    if not np.allclose(reference["coordinates"], observation_layout()):
        raise ValueError("Reference observations do not match fixed sensor layout")
    main_c = torch.tensor(conditions(reference["measurements"][None], args.source, args.sigma))
    model.sample(main_c, 32)  # Warm up before timing.
    start = time.perf_counter()
    samples = model.sample(main_c, args.samples, generator=torch.Generator().manual_seed(args.seed+300)).numpy()[0]
    metrics["main_sampling_seconds"] = time.perf_counter()-start
    metrics["main"], mass = grid_comparison(model, args.reference, main_c, samples)
    metrics["calibration"], calibration_data = calibration(model, data["calibration"], args.seed+400)
    # Replay posterior draws with the finer PDE solver.
    subset = samples[np.linspace(0, len(samples)-1, 64).astype(int)]
    predicted = np.stack([observe(np.r_[p, args.source], observation_layout(), nx=129) for p in subset])
    metrics["posterior_predictive_mean_rmse"] = float(np.mean((predicted.mean(0)-reference["measurements"])**2)**.5)
    metrics["posterior_predictive_solver_calls"] = 64
    metrics.update(configuration=vars(args), torch=str(torch.__version__),
                   simulation_generation_seconds=float(sum(float(v["seconds"]) for v in data.values())),
                   simulation_solver_calls=args.train+args.validation+args.calibration,
                   simulator="65-node numerical PDE, fixed 20-sensor geometry, independent known source/noise",
                   simulations_sha256=hashlib.sha256(cache.read_bytes()).hexdigest())
    torch.save({"state_dict": model.state_dict(), "width": model.width, "layers": model.layer_count,
                "schema": "20 observations, a0,a1,a2, log(sigma) -> D,k",
                "coordinates": torch.tensor(observation_layout()), "noise_range": [.01, .03]}, out/"conditional_flow.pt")
    np.savez_compressed(out/"posterior_samples.npz", samples=samples, grid_mass=mass, d=reference["d"], k=reference["k"],
                        reference=reference["reference"], observations=reference["measurements"], predictive=predicted)
    np.savez_compressed(out/"calibration.npz", **calibration_data)
    (out/"history.json").write_text(json.dumps(history), encoding="utf-8")
    (out/"metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
    from .posterior_figures import create_figures
    create_figures(out)
    print(json.dumps(metrics, indent=2), flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=int, default=6000)
    parser.add_argument("--validation", type=int, default=600)
    parser.add_argument("--calibration", type=int, default=128)
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--reference", default="results/posterior.npz")
    parser.add_argument("--source", type=float, nargs=3, default=[2.1, .15, -.12])
    parser.add_argument("--sigma", type=float, default=.01)
    parser.add_argument("--output", default="outputs/conditional")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
