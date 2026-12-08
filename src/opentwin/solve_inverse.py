"""Estimate PDE parameters with an inverse operator or per-case PINN."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from .deterministic_inverse import make_inputs, load_inverse_operator
from .sensor_inverse import make_sensor_batch, load_sensor_inverse, training_domain
from .learning import fit_pinn
from .physics import BOUNDS, observation_layout, observe, solve
from .refinement import refine_parameters


def read_measurements(path):
    data = np.load(path, allow_pickle=False)
    coordinates, measured = data["coordinates"], data["measurements"]
    if coordinates.ndim != 2 or coordinates.shape[1] != 2 or measured.shape != (len(coordinates),):
        raise ValueError("Expected coordinates[points,2] and measurements[points]")
    if not np.isfinite(coordinates).all() or not np.isfinite(measured).all() or np.any(coordinates < 0) or np.any(coordinates > 1):
        raise ValueError("Finite coordinates must lie in [0,1] x [0,1]")
    if not len(coordinates):
        raise ValueError("At least one measurement is required")
    return coordinates, measured


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["operator", "set-operator", "pinn"], default="operator")
    parser.add_argument("--observations", required=True, help=".npz coordinates[points,2], measurements[points]")
    parser.add_argument("--source", nargs=3, type=float, required=True, metavar=("a0", "a1", "a2"))
    parser.add_argument("--sigma", type=float, default=.01)
    parser.add_argument("--checkpoint", help="Defaults to the bundled checkpoint for the selected operator")
    parser.add_argument("--steps", type=int, default=3000, help="Optimization steps for per-case PINN")
    parser.add_argument("--initial", nargs=2, type=float, default=None, metavar=("D", "k"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verify", action="store_true", help="Independently replay the point estimate with the PDE solver")
    parser.add_argument("--refine", action="store_true", help="Refine the initial estimate with tangent-linear PDE derivatives")
    parser.add_argument("--refine-steps", type=int, default=20)
    parser.add_argument("--output", default="outputs/point_inverse.npz")
    args = parser.parse_args()
    if not np.isfinite(args.source).all() or not np.isfinite(args.sigma) or args.sigma <= 0 or min(args.steps, args.refine_steps) < 1:
        raise ValueError("Expected finite source, positive noise scale and positive PINN step budget")
    if args.initial is not None and (not np.isfinite(args.initial).all() or
        np.any(np.asarray(args.initial) <= BOUNDS[:2, 0]) or np.any(np.asarray(args.initial) >= BOUNDS[:2, 1])):
        raise ValueError("PINN initial parameters must lie strictly inside the inversion bounds")
    coordinates, measurements = read_measurements(args.observations)
    torch.set_num_threads(2)
    x, t = np.linspace(0, 1, 129), np.linspace(0, 1, 81)
    xx, tt = np.meshgrid(x, t)
    query = torch.tensor(np.c_[xx.ravel(), tt.ravel()], dtype=torch.float32)
    coords = torch.tensor(coordinates, dtype=torch.float32)
    start = time.perf_counter()
    if args.method == "operator":
        if coordinates.shape != (20, 2) or not np.allclose(coordinates, observation_layout(), atol=1e-8):
            raise ValueError("Trained inverse operator requires its fixed 20-sensor geometry")
        if not .01 <= args.sigma <= .03 or np.any(np.asarray(args.source) < BOUNDS[2:, 0]) or np.any(np.asarray(args.source) > BOUNDS[2:, 1]):
            raise ValueError("Known source/noise conditions lie outside the operator training range")
        model, _ = load_inverse_operator(args.checkpoint or "artifacts/inverse_operator.pt")
        inputs = torch.tensor(make_inputs(measurements, args.source, args.sigma))
        with torch.no_grad():
            parameters = model.parameters_from_observations(inputs).numpy()[0]
            field = model(inputs, query).numpy().reshape(len(t), len(x))
            predicted = model(inputs, coords).numpy()[0]
    elif args.method == "set-operator":
        model, checkpoint = load_sensor_inverse(args.checkpoint or "artifacts/sensor_inverse.pt")
        batch = make_sensor_batch(coordinates, measurements, args.source, args.sigma)
        domain = training_domain(batch, checkpoint)
        with torch.no_grad():
            parameters = model.parameters_from_observations(batch).numpy()[0]
            field = model(batch, query).numpy().reshape(len(t), len(x))
            predicted = model(batch, coords).numpy()[0]
    else:
        model, history = fit_pinn(coordinates, measurements, args.source, args.steps, args.seed, initial=args.initial)
        with torch.no_grad():
            parameters = model.theta()[:2].numpy()
            field = model(query).numpy().reshape(len(t), len(x))
            predicted = model(coords).numpy()
    initial_parameters = parameters.copy()
    refinement = None
    if args.refine:
        parameters, refinement = refine_parameters(coordinates, measurements, args.source, parameters,
                                                    sigma=args.sigma, max_iterations=args.refine_steps)
        _, _, field = solve(np.r_[parameters, args.source], nx=len(x), times=t)
        predicted = observe(np.r_[parameters, args.source], coordinates, nx=len(x))
    report = {"method": args.method, "parameters": parameters.tolist(), "source": args.source,
              "observation_rmse": float(np.mean((predicted-measurements)**2)**.5),
              "elapsed_seconds_including_loading_or_fitting": time.perf_counter()-start,
              "bayesian_inference": False, "pde_replay_performed": args.verify or args.refine,
              "field_backend": "numerical_129_nodes" if args.refine else "neural"}
    if refinement is not None:
        report["refinement"] = refinement
    if args.method == "set-operator":
        report["training_domain_checks"] = domain
        report["within_declared_training_domain"] = all(domain.values())
        report["measurement_count"] = len(measurements)
    arrays = {"parameters": parameters, "x": x, "t": t, "field": field,
              "coordinates": coordinates, "measurements": measurements, "predicted_measurements": predicted}
    if args.refine:
        arrays["initial_parameters"] = initial_parameters
    if args.verify:
        replay = observe(np.r_[parameters, args.source], coordinates, nx=129)
        arrays["numerical_replay"] = replay
        report["numerical_replay_rmse"] = float(np.mean((replay-measurements)**2)**.5)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays)
    output.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    if args.method == "pinn":
        torch.save({"state_dict": model.state_dict(), "coefficients": args.source,
                    "parameters_before_numerical_refinement": initial_parameters.tolist()}, output.with_suffix(".pt"))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
