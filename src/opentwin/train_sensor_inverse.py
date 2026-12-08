"""Train and compare inverse operators for variable observation layouts."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import platform
import time
import numpy as np
import torch
from .models import pde_residual
from .physics import observe
from .sensor_inverse import SensorInverse, save_sensor_inverse
from .sensor_inverse_data import field_dataset, sample_batch
from .sensor_inverse_benchmark import benchmark


def validation_score(model, batches, targets):
    width = model.bounds[:2, 1]-model.bounds[:2, 0]
    with torch.no_grad():
        return float(torch.stack([((model.parameters_from_observations(batch)-targets)/width).square().mean()
                                  for batch in batches]).mean())


def train(model, data, validation, targets, steps, seed, physics_weight=None):
    warm = physics_weight is None
    model.decoder.requires_grad_(not warm)
    optimizer = torch.optim.Adam(model.encoder_parameters() if warm else [
        {"params": list(model.encoder_parameters()), "lr": 3e-4},
        {"params": model.decoder.parameters(), "lr": 2e-4}], lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=2e-5)
    generator = torch.Generator().manual_seed(seed)
    collocation_rng = torch.Generator().manual_seed(seed+10000)
    width = model.bounds[:2, 1]-model.bounds[:2, 0]
    best_score = validation_score(model, validation, targets)
    best, selected_step, history = copy.deepcopy(model.state_dict()), 0, []
    start = time.perf_counter()
    model.train()
    for step in range(steps):
        index = torch.randint(len(data["theta"]), (128 if warm else 64,), generator=generator)
        batch = sample_batch(data, index, generator)
        parameters = model.parameters_from_observations(batch)
        parameter_loss = ((parameters-data["theta"][index, :2])/width).square().mean()
        observation_loss, residual_loss = parameter_loss.new_zeros(()), parameter_loss.new_zeros(())
        if not warm:
            observation_loss = model.observation_loss(batch)
            if physics_weight:
                points = torch.rand(len(index)*2, 2, generator=collocation_rng, requires_grad=True)
                value, theta = model.paired(batch.repeat_interleave(2), points)
                residual_loss = pde_residual(value, points, theta).square().mean()
        loss = parameter_loss if warm else parameter_loss+10*observation_loss+physics_weight*residual_loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss at step {step+1}")
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if (step+1) % 100 == 0 or step == steps-1:
            score = validation_score(model, validation, targets)
            history.append({"step": step+1, "parameter_mse": float(parameter_loss.detach()),
                            "observation_mse": float(observation_loss.detach()), "pde_mse": float(residual_loss.detach()),
                            "validation_parameter_mse": score})
            if score < best_score:
                best_score, best, selected_step = score, copy.deepcopy(model.state_dict()), step+1
        if (step+1) % 500 == 0 or step == steps-1:
            print(f"seed={seed}, {'warm' if warm else f'PDE={physics_weight:g}'}, step={step+1}: val={score:.6f}", flush=True)
    model.load_state_dict(best)
    model.eval()
    return model, {"seconds": time.perf_counter()-start, "selected_step": selected_step,
                   "validation_parameter_mse": best_score, "history": history}


def run(args):
    if min(args.train, args.validation, args.test, args.warm_steps, args.steps, args.pinn_steps) < 1:
        raise ValueError("Dataset sizes and step budgets must be positive")
    if not 0 <= args.baseline_cases <= args.test or args.physics_weight < 0 or not np.isfinite(args.physics_weight):
        raise ValueError("Invalid baseline size or PDE weight")
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Training seeds must be distinct")
    torch.set_num_threads(2)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    data, provenance = field_dataset(out/"fields.npz", (args.train, args.validation, args.test), args.data_seed)
    generator = torch.Generator().manual_seed(args.data_seed+20)
    validation = [sample_batch(data["validation"], torch.arange(args.validation), generator, n, n, .02) for n in (8, 20)]
    forward = torch.load(args.forward_checkpoint, weights_only=True, map_location="cpu")
    models, training = {"data_only": [], "physics_informed": []}, {}
    for seed in args.seeds:
        torch.manual_seed(seed)
        initial = SensorInverse(args.width)
        initial.decoder.load_state_dict(forward["state_dict"])
        initial, warm = train(initial, data["train"], validation, data["validation"]["theta"][:, :2],
                              args.warm_steps, seed+100)
        training[str(seed)] = {"warm": warm}
        for label, weight in (("data_only", 0.), ("physics_informed", args.physics_weight)):
            model = SensorInverse(args.width)
            model.load_state_dict(initial.state_dict())
            model, trace = train(model, data["train"], validation, data["validation"]["theta"][:, :2], args.steps, seed+200, weight)
            training[str(seed)][label] = trace
            models[label].append((seed, model))
            save_sensor_inverse(model, out/f"{label}_seed{seed}.pt", seed=seed, validation_parameter_mse=trace["validation_parameter_mse"])
    start = time.perf_counter()
    results, arrays = benchmark(models, data["test"], args.data_seed+30, args.baseline_cases, args.pinn_steps)
    evaluation_seconds = time.perf_counter()-start
    selected_seed, selected = min(models["physics_informed"], key=lambda item: training[str(item[0])]["physics_informed"]["validation_parameter_mse"])
    save_sensor_inverse(selected, out/"sensor_inverse.pt", seed=selected_seed,
                        validation_parameter_mse=training[str(selected_seed)]["physics_informed"]["validation_parameter_mse"])
    example = np.array([[.12, .2], [.28, .25], [.46, .3], [.7, .35], [.88, .45], [.18, .55],
                        [.38, .6], [.6, .65], [.82, .7], [.23, .82], [.53, .9], [.76, 1.]])
    measured = observe([.07, 1.8, 2.1, .15, -.12], example, nx=129)+np.random.default_rng(902).normal(0, .01, len(example))
    np.savez_compressed(out/"example_observations.npz", coordinates=example, measurements=measured)
    for split in ("train", "validation"):
        arrays[split+"_theta"] = data[split]["theta"].numpy()
    np.savez_compressed(out/"evaluation.npz", **arrays)
    report = {"configuration": vars(args), "environment": {"python": platform.python_version(), "numpy": np.__version__, "torch": str(torch.__version__)},
              "dataset": provenance, "forward_checkpoint_sha256": hashlib.sha256(Path(args.forward_checkpoint).read_bytes()).hexdigest(),
              "parameters": sum(p.numel() for p in selected.parameters()), "selected_seed": selected_seed,
              "selection": "Minimum validation parameter MSE over 8/20-point sets at sigma=0.02; test never selects weights",
              "training": {seed: {label: {k: v for k, v in trace.items() if k != "history"} for label, trace in runs.items()}
                           for seed, runs in training.items()}, "evaluation_seconds": evaluation_seconds,
              "parameter_labels_used_offline": True, "training_point_count": [4, 24], "results": results}
    (out/"metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    (out/"history.json").write_text(json.dumps(training, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved variable-sensor study to {out}; selected seed={selected_seed}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=int, default=1536)
    parser.add_argument("--validation", type=int, default=192)
    parser.add_argument("--test", type=int, default=64)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--warm-steps", type=int, default=2500)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--physics-weight", type=float, default=.02)
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    parser.add_argument("--data-seed", type=int, default=20261208)
    parser.add_argument("--forward-checkpoint", default="artifacts/operator.pt")
    parser.add_argument("--baseline-cases", type=int, default=4)
    parser.add_argument("--pinn-steps", type=int, default=3000)
    parser.add_argument("--output", default="outputs/variable_sensors")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
