"""Evaluate learned initialization, PDE refinement and an independent optimizer."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import time
import numpy as np
import torch
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import least_squares
from .physics import BOUNDS, solve
from .sensitivities import observe_with_sensitivities
from .refinement import refine_parameters
from .sensor_inverse import load_sensor_inverse, make_sensor_batch
from .sensor_inverse_benchmark import parameter_metrics

SCENARIOS = ("random_8_sigma010", "random_8_sigma030", "random_20_sigma010", "random_20_sigma030", "late_20_sigma010")


def replay(parameters, source, coordinates, reference):
    standard_times = np.linspace(0, 1, 41)
    times = np.unique(np.r_[standard_times, coordinates[:, 1]])
    x, t, field = solve(np.r_[parameters, source], nx=129, times=times)
    predictions = RegularGridInterpolator((t, x), field)(coordinates[:, ::-1])
    sampled = field[np.searchsorted(t, standard_times), ::2]
    relative = float(np.linalg.norm(sampled-reference[:, ::2])/np.linalg.norm(reference[:, ::2]))
    return relative, predictions


def scipy_reference(points, measured, source, initial, sigma, nx):
    lower, width = BOUNDS[:2, 0], BOUNDS[:2, 1]-BOUNDS[:2, 0]
    cached_point, cached_values, calls = None, None, 0

    def evaluate(unit):
        nonlocal cached_point, cached_values, calls
        if cached_point is None or not np.array_equal(unit, cached_point):
            prediction, jacobian, _ = observe_with_sensitivities(np.r_[lower+unit*width, source], points, nx=nx)
            cached_point, cached_values = unit.copy(), ((prediction-measured)/sigma, jacobian/sigma)
            calls += 1
        return cached_values

    result = least_squares(lambda z: evaluate(z)[0], (initial-lower)/width,
                           jac=lambda z: evaluate(z)[1], bounds=(0., 1.), method="trf",
                           ftol=1e-10, xtol=1e-10, gtol=1e-8, max_nfev=50)
    return {"parameters": (lower+result.x*width).tolist(), "cost": float(result.cost),
            "success": bool(result.success), "status": int(result.status), "augmented_solves": calls}


def run(args):
    if min(args.cases, args.iterations) < 1 or args.reference_cases < 0 or args.nx < 5:
        raise ValueError("Use positive case/iteration counts, nonnegative reference cases and nx>=5")
    torch.set_num_threads(2)
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    model, checkpoint = load_sensor_inverse(args.checkpoint)
    start = time.perf_counter()
    results, traces, arrays = {}, {}, {}
    with np.load(args.evaluation, allow_pickle=False) as data:
        if args.cases > len(data["truth"]):
            raise ValueError("Requested more cases than the recorded evaluation set")
        truth, reference = data["truth"][:args.cases], data["reference_fields"][:args.cases]
        arrays["truth"] = truth
        for label in SCENARIOS:
            points, measured = data[label+"_coordinates"][:args.cases], data[label+"_measurements"][:args.cases]
            sigma = .03 if label.endswith("030") else .01
            batch = make_sensor_batch(points, measured, truth[:, 2:], sigma)
            with torch.no_grad():
                initial = model.parameters_from_observations(batch).numpy()
            values = {"initial_parameters": initial, "coordinates": points, "measurements": measured}
            refined, midpoint, before_field, after_field, before_replay, after_replay = [], [], [], [], [], []
            warm_rows, cold_rows, references = [], [], []
            for i in range(args.cases):
                estimate, warm = refine_parameters(points[i], measured[i], truth[i, 2:], initial[i], sigma, args.nx, args.iterations)
                cold_estimate, cold = refine_parameters(points[i], measured[i], truth[i, 2:], [.105, 1.4], sigma, args.nx, args.iterations)
                initial_field, initial_observed = replay(initial[i], truth[i, 2:], points[i], reference[i])
                final_field, final_observed = replay(estimate, truth[i, 2:], points[i], reference[i])
                refined.append(estimate); midpoint.append(cold_estimate)
                before_field.append(initial_field); after_field.append(final_field)
                before_replay.append(np.mean((initial_observed-measured[i])**2))
                after_replay.append(np.mean((final_observed-measured[i])**2))
                warm_rows.append(warm); cold_rows.append(cold)
                if i < args.reference_cases:
                    references.append(scipy_reference(points[i], measured[i], truth[i, 2:], initial[i], sigma, args.nx))
                if (i+1) % 16 == 0:
                    print(f"{label}: refined {i+1}/{args.cases}", flush=True)
            refined, midpoint = np.asarray(refined), np.asarray(midpoint)
            values.update(refined_parameters=refined, midpoint_parameters=midpoint,
                          initial_field_relative_l2=np.asarray(before_field), refined_field_relative_l2=np.asarray(after_field),
                          initial_replay_mse=np.asarray(before_replay), refined_replay_mse=np.asarray(after_replay),
                          initial_cost=np.array([row["initial_cost"] for row in warm_rows]),
                          refined_cost=np.array([row["final_cost"] for row in warm_rows]),
                          warm_evaluations=np.array([row["evaluations"] for row in warm_rows]),
                          cold_evaluations=np.array([row["evaluations"] for row in cold_rows]))
            for key, value in values.items():
                arrays[label+"_"+key] = value
            width = BOUNDS[:2, 1]-BOUNDS[:2, 0]
            initial_error = np.mean(((initial-truth[:, :2])/width)**2, axis=1)**.5
            refined_error = np.mean(((refined-truth[:, :2])/width)**2, axis=1)**.5
            agreement = [abs(row["cost"]-warm_rows[i]["final_cost"])/(1+row["cost"]) for i, row in enumerate(references)]
            results[label] = {"cases": args.cases, "points": points.shape[1], "sigma": sigma,
                              "neural": {**parameter_metrics(initial, truth[:, :2]), "field_relative_l2": float(np.mean(before_field)),
                                         "replay_rmse": float(np.mean(before_replay)**.5)},
                              "refined": {**parameter_metrics(refined, truth[:, :2]), "field_relative_l2": float(np.mean(after_field)),
                                          "replay_rmse": float(np.mean(after_replay)**.5)},
                              "midpoint": parameter_metrics(midpoint, truth[:, :2]),
                              "parameter_error_improved_cases": int(np.count_nonzero(refined_error < initial_error)),
                              "objective_nonincreasing_cases": int(np.count_nonzero(values["refined_cost"] <= values["initial_cost"]+1e-10)),
                              "warm_mean_evaluations": float(values["warm_evaluations"].mean()),
                              "cold_mean_evaluations": float(values["cold_evaluations"].mean()),
                              "warm_mean_seconds": float(np.mean([row["fit_seconds"] for row in warm_rows])),
                              "cold_mean_seconds": float(np.mean([row["fit_seconds"] for row in cold_rows])),
                              "rank_deficient_cases": sum(not row["local_information"]["locally_full_rank"] for row in warm_rows),
                              "bound_active_cases": sum(any(row["local_information"]["active_bounds"]) for row in warm_rows),
                              "max_reference_relative_cost_gap": max(agreement) if agreement else None,
                              "reference_cost_agreement_cases": sum(value < 1e-5 for value in agreement),
                              "reference_cases": len(references),
                              "status_counts": {status: sum(row["status"] == status for row in warm_rows) for status in sorted(set(row["status"] for row in warm_rows))}}
            traces[label] = {"warm": warm_rows, "midpoint": cold_rows, "scipy_reference": references}
            print(f"Completed {label}: parameter RMSE {results[label]['neural']['normalized_parameter_rmse']:.4f} -> {results[label]['refined']['normalized_parameter_rmse']:.4f}", flush=True)
    report = {"configuration": vars(args), "checkpoint_metadata": checkpoint["metadata"],
              "optimizer": "active-face damped Gauss-Newton on normalized parameters",
              "optimizer_source_sha256": hashlib.sha256(Path(__file__).with_name("refinement.py").read_bytes()).hexdigest(),
              "sensitivity_source_sha256": hashlib.sha256(Path(__file__).with_name("sensitivities.py").read_bytes()).hexdigest(),
              "checkpoint_sha256": hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
              "evaluation_sha256": hashlib.sha256(Path(args.evaluation).read_bytes()).hexdigest(),
              "environment": {"python": platform.python_version(), "numpy": np.__version__, "torch": str(torch.__version__)},
              "seconds": time.perf_counter()-start, "results": results,
              "note": "Repeated observation conditions on the same physical cases; no ground-truth D/k enters fitting"}
    np.savez_compressed(out/"evaluation.npz", **arrays)
    (out/"metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    (out/"traces.json").write_text(json.dumps(traces, indent=2, allow_nan=False), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", default="results/variable_sensors/evaluation.npz")
    parser.add_argument("--checkpoint", default="artifacts/sensor_inverse.pt")
    parser.add_argument("--cases", type=int, default=64)
    parser.add_argument("--reference-cases", type=int, default=8)
    parser.add_argument("--nx", type=int, default=65)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--output", default="outputs/refinement")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
