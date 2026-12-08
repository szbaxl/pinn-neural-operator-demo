"""Train an observation encoder and a PDE-constrained field decoder."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from .deterministic_inverse import InverseOperator, make_inputs
from .models import pde_residual
from .physics import observe, observation_layout, sample_parameters


def warm_start(data, validation, checkpoint, steps, seed):
    torch.manual_seed(seed)
    model = InverseOperator()
    forward = torch.load(checkpoint, weights_only=True, map_location="cpu")
    model.decoder.load_state_dict(forward["state_dict"])
    clean = torch.tensor(data["clean"])
    sigma = torch.tensor(data["sigma"])
    inputs = torch.tensor(make_inputs(data["clean"], data["theta"][:, 2:], data["sigma"]))
    targets = torch.tensor(data["theta"][:, :2])
    with torch.no_grad():
        model.input_mean.copy_(inputs.mean(0))
        model.input_std.copy_(inputs.std(0).clamp(min=1e-4))
    optimizer = torch.optim.Adam(model.encoder.parameters(), lr=1e-3)
    width = model.bounds[:, 1]-model.bounds[:, 0]
    vx, vy = validation
    best, best_loss, history = None, float("inf"), []
    start = time.perf_counter()
    for step in range(steps):
        idx = torch.randint(len(inputs), (256,))
        batch = inputs[idx].clone()
        batch[:, :20] = clean[idx]+torch.randn_like(clean[idx])*sigma[idx, None]
        loss = ((model.parameters_from_observations(batch)-targets[idx])/width).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if (step+1) % 100 == 0 or step == steps-1:
            with torch.no_grad():
                val = float(((model.parameters_from_observations(vx)-vy)/width).square().mean())
            history.append({"step": step+1, "parameter_mse": float(loss.detach()), "validation_mse": val})
            if val < best_loss:
                best_loss, best = val, copy.deepcopy(model.state_dict())
            if (step+1) % 1000 == 0:
                print(f"Point inverse warm-up {step+1}: validation={val:.6f}", flush=True)
    model.load_state_dict(best)
    return model, history, time.perf_counter()-start


def fit(initial, data, validation, steps, physics_weight, seed):
    torch.manual_seed(seed)
    # A separate RNG keeps supervised batches matched between branches.
    collocation_rng = torch.Generator().manual_seed(seed+100)
    model = InverseOperator()
    model.load_state_dict(initial)
    optimizer = torch.optim.Adam([{"params": model.encoder.parameters(), "lr": 3e-4},
                                  {"params": model.decoder.parameters(), "lr": 2e-4}])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=2e-5)
    clean = torch.tensor(data["clean"])
    sigma = torch.tensor(data["sigma"])
    x = torch.tensor(make_inputs(data["clean"], data["theta"][:, 2:], data["sigma"]))
    y = torch.tensor(data["theta"][:, :2])
    coords = torch.tensor(observation_layout(), dtype=torch.float32)
    width = model.bounds[:, 1]-model.bounds[:, 0]
    vx, vy = validation
    history, best, best_score = [], None, float("inf")
    start = time.perf_counter()
    for step in range(steps):
        idx = torch.randint(len(x), (64,))
        inputs = x[idx].clone()
        inputs[:, :20] = clean[idx]+torch.randn_like(clean[idx])*sigma[idx, None]
        parameter_loss = ((model.parameters_from_observations(inputs)-y[idx])/width).square().mean()
        observation_loss = (model(inputs, coords)-inputs[:, :20]).square().mean()
        residual_loss = parameter_loss.new_zeros(())
        if physics_weight:
            physics_inputs = inputs.repeat_interleave(2, dim=0)
            xt = torch.rand(len(physics_inputs), 2, generator=collocation_rng, requires_grad=True)
            pred, theta = model.paired(physics_inputs, xt)
            residual_loss = pde_residual(pred, xt, theta).square().mean()
        loss = parameter_loss+10*observation_loss+physics_weight*residual_loss
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        scheduler.step()
        if (step+1) % 100 == 0 or step == steps-1:
            with torch.no_grad():
                score = float(((model.parameters_from_observations(vx)-vy)/width).square().mean())
            history.append({"step": step+1, "parameter_mse": float(parameter_loss.detach()),
                            "observation_mse": float(observation_loss.detach()), "pde_mse": float(residual_loss.detach()),
                            "validation_parameter_mse": score})
            if score < best_score:
                best_score, best = score, copy.deepcopy(model.state_dict())
            if (step+1) % 1000 == 0:
                print(f"Inverse operator PDE weight={physics_weight:g}, step={step+1}: validation={score:.6f}", flush=True)
    model.load_state_dict(best)
    model.eval()
    return model, history, time.perf_counter()-start


def evaluate(model, inputs, truth, seed=42):
    tensor = torch.tensor(inputs)
    with torch.no_grad():
        prediction = model.parameters_from_observations(tensor).numpy()
    error = prediction-truth[:, :2]
    # Use the same evaluation points for both models.
    idx = np.arange(512) % len(inputs)
    xt = torch.rand(512, 2, generator=torch.Generator().manual_seed(seed), requires_grad=True)
    value, theta = model.paired(tensor[idx], xt)
    residual = pde_residual(value, xt, theta).detach().numpy()
    with torch.no_grad():
        observed = model(tensor, torch.tensor(observation_layout(), dtype=torch.float32)).numpy()
    return {"parameter_rmse": np.sqrt(np.mean(error**2, axis=0)).tolist(),
            "parameter_mae": np.mean(np.abs(error), axis=0).tolist(),
            "mean_relative_parameter_error_pct": (100*np.mean(np.abs(error)/truth[:, :2], axis=0)).tolist(),
            "p90_relative_parameter_error_pct": (100*np.quantile(np.abs(error)/truth[:, :2], .9, axis=0)).tolist(),
            "pde_residual_rms": float(np.mean(residual**2)**.5),
            "observation_fit_rmse": float(np.mean((observed-inputs[:, :20])**2)**.5)}, prediction


def run(args):
    if min(args.warm_steps, args.steps) < 1:
        raise ValueError("Training steps must be positive")
    torch.set_num_threads(2)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    # Load cached PDE parameter/observation pairs.
    saved = np.load(args.simulations, allow_pickle=False)
    data = {split: {name: saved[f"{split}_{name}"] for name in ("theta", "clean", "sigma")}
            for split in ("train", "validation", "calibration")}
    rng = np.random.default_rng(args.seed)
    validation = data["validation"]
    val_noisy = validation["clean"]+rng.normal(size=validation["clean"].shape)*validation["sigma"][:, None]
    val = (torch.tensor(make_inputs(val_noisy, validation["theta"][:, 2:], validation["sigma"])),
           torch.tensor(validation["theta"][:, :2]))
    initial, warm_history, warm_seconds = warm_start(data["train"], val, args.forward_checkpoint, args.warm_steps, args.seed)
    models, histories, seconds = {}, {"warm_start": warm_history}, {"warm_start": warm_seconds}
    for label, weight in (("data_only", 0.), ("physics_informed", args.physics_weight)):
        models[label], histories[label], seconds[label] = fit(copy.deepcopy(initial.state_dict()), data["train"],
                                                              val, args.steps, weight, args.seed+1)
    test = data["calibration"]  # Held-out simulation cases.
    noisy = test["clean"]+rng.normal(size=test["clean"].shape)*test["sigma"][:, None]
    test_x = make_inputs(noisy, test["theta"][:, 2:], test["sigma"])
    # Evaluate lower-D cases separately from model selection.
    ood_theta = sample_parameters(32, args.seed+2, stress=True).astype(np.float32)
    ood_clean = np.stack([observe(p, observation_layout()) for p in ood_theta]).astype(np.float32)
    ood_x = make_inputs(ood_clean+rng.normal(0, .02, ood_clean.shape), ood_theta[:, 2:], .02)
    report = {"configuration": vars(args), "training_seconds": seconds, "torch": str(torch.__version__),
              "parameters": sum(p.numel() for p in models["physics_informed"].parameters()),
              "method": "Deterministic supervised inverse encoder + joint DeepONet decoder, soft PDE regularization",
              "baseline": "Same physics-pretrained forward decoder and supervised warm start, no additional PDE loss during continuation",
              "ood_is_outside_parameter_output_bounds": True,
              "parameter_labels_used_in_training": True, "posterior_or_sampling_used": False,
              "training_cases": len(data["train"]["theta"]), "validation_cases": len(validation["theta"]),
              "test_cases": len(test_x), "ood_cases": len(ood_x), "test": {}, "ood": {}, "main": {}}
    arrays = {"test_truth": test["theta"][:, :2], "test_inputs": test_x, "ood_truth": ood_theta[:, :2], "ood_inputs": ood_x}
    reference = np.load(args.observations, allow_pickle=False)
    if not np.allclose(reference["coordinates"], observation_layout()):
        raise ValueError("Main observation layout differs from training")
    main_x = torch.tensor(make_inputs(reference["measurements"], [2.1, .15, -.12], .01))
    for label, model in models.items():
        report["test"][label], arrays[f"test_{label}"] = evaluate(model, test_x, test["theta"])
        report["ood"][label], arrays[f"ood_{label}"] = evaluate(model, ood_x, ood_theta)
        model(main_x, torch.tensor(observation_layout(), dtype=torch.float32))
        with torch.no_grad():
            tic = time.perf_counter()
            for _ in range(100):
                model.parameters_from_observations(main_x)
            latency = (time.perf_counter()-tic)/100
            dk = model.parameters_from_observations(main_x).numpy()[0]
            fields = model(main_x, torch.tensor(observation_layout(), dtype=torch.float32)).numpy()[0]
        replay = observe(np.r_[dk, [2.1, .15, -.12]], observation_layout(), nx=129)
        report["main"][label] = {"parameters": dk.tolist(), "true_parameters": [.07, 1.8],
            "relative_parameter_error_pct": (100*np.abs(dk-[.07, 1.8])/[.07, 1.8]).tolist(),
            "neural_observation_rmse": float(np.mean((fields-reference["measurements"])**2)**.5),
            "numerical_replay_observation_rmse": float(np.mean((replay-reference["measurements"])**2)**.5),
            "point_prediction_ms": latency*1000}
        arrays[f"main_{label}_field"] = fields
        arrays[f"main_{label}_replay"] = replay
    arrays["main_observations"] = reference["measurements"]
    arrays["coordinates"] = observation_layout()
    model = models["physics_informed"]
    torch.save({"state_dict": model.state_dict(), "width": model.width,
                "schema": "deterministic: 20 observations,a0,a1,a2,log(sigma) -> D,k,u(x,t)",
                "coordinates": torch.tensor(observation_layout()), "noise_range": [.01, .03]}, out/"inverse_operator.pt")
    np.savez_compressed(out/"predictions.npz", **arrays)
    report["simulations_sha256"] = hashlib.sha256(Path(args.simulations).read_bytes()).hexdigest()
    report["forward_checkpoint_sha256"] = hashlib.sha256(Path(args.forward_checkpoint).read_bytes()).hexdigest()
    (out/"metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    (out/"history.json").write_text(json.dumps(histories), encoding="utf-8")
    from .inverse_operator_figures import create_figures
    create_figures(out)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulations", default="results/conditional/simulations.npz")
    parser.add_argument("--forward-checkpoint", default="artifacts/operator.pt")
    parser.add_argument("--observations", default="results/observations.npz")
    parser.add_argument("--warm-steps", type=int, default=3000)
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--physics-weight", type=float, default=.02)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--output", default="outputs/inverse_operator")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
