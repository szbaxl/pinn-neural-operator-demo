"""Verify shipped weights, recorded scores and a measurement-only inverse case."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import numpy as np
import torch
from .sensor_inverse import load_sensor_inverse, make_sensor_batch
from .refinement import refine_parameters
from .sensitivities import observe_with_sensitivities


def _inside(root, name):
    path = (root/name).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Artifact path leaves the repository: {name}")
    return path


def _refinement_audit(root):
    directory = root/"results/refinement"
    metrics = json.loads((directory/"metrics.json").read_text(encoding="utf-8"))
    traces = json.loads((directory/"traces.json").read_text(encoding="utf-8"))
    width = np.array([.15, 2.2])
    checked, replayed = 0, 0
    with np.load(directory/"evaluation.npz", allow_pickle=False) as arrays:
        truth = arrays["truth"]
        for label, scores in metrics["results"].items():
            for method, key in (("neural", "initial"), ("refined", "refined"), ("midpoint", "midpoint")):
                prediction = arrays[label+"_"+key+"_parameters"]
                expected = np.mean(((prediction-truth[:, :2])/width)**2)**.5
                np.testing.assert_allclose(expected, scores[method]["normalized_parameter_rmse"], atol=1e-9)
            for i, row in enumerate(traces[label]["warm"]):
                costs = np.array([entry["cost"] for entry in row["trace"]])
                units = np.array([entry["unit_parameters"] for entry in row["trace"]])
                if np.any(np.diff(costs) > 1e-10) or np.any(units < 0) or np.any(units > 1):
                    raise ValueError(f"Invalid accepted iterate in {label}, case {i}")
                np.testing.assert_allclose(costs[-1], arrays[label+"_refined_cost"][i], atol=1e-9)
                checked += 1
            for i in range(min(2, len(truth))):
                for key in ("initial", "refined"):
                    parameters = arrays[label+"_"+key+"_parameters"][i]
                    values, _, _ = observe_with_sensitivities(np.r_[parameters, truth[i, 2:]],
                                                              arrays[label+"_coordinates"][i], nx=metrics["configuration"]["nx"])
                    residual = (values-arrays[label+"_measurements"][i])/scores["sigma"]
                    cost = .5*np.sum(residual**2)
                    np.testing.assert_allclose(cost, arrays[label+"_"+key+"_cost"][i], rtol=1e-5, atol=1e-6)
                    replayed += 1
    return {"case_histories_checked": checked, "PDE_objectives_replayed": replayed,
            "reference_cost_agreement_cases": sum(row["reference_cost_agreement_cases"] for row in metrics["results"].values())}


def audit(root):
    root = Path(root).resolve()
    torch.set_num_threads(2)
    manifest = json.loads((root/"artifacts/manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["binary_sha256"].items():
        if hashlib.sha256(_inside(root, name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Artifact checksum mismatch: {name}")
    directory = root/"results/variable_sensors"
    metrics = json.loads((directory/"metrics.json").read_text(encoding="utf-8"))
    xx, tt = np.meshgrid(np.linspace(0, 1, 65), np.linspace(0, 1, 41))
    query = torch.tensor(np.c_[xx.ravel(), tt.ravel()], dtype=torch.float32)
    checked_runs, largest_difference = 0, 0.
    with np.load(directory/"evaluation.npz", allow_pickle=False) as data:
        truth = data["truth"]
        reference = data["reference_fields"][:, :, ::2].reshape(len(truth), -1)
        for method in ("data_only", "physics_informed"):
            for seed in metrics["configuration"]["seeds"]:
                model, _ = load_sensor_inverse(directory/f"{method}_seed{seed}.pt")
                for label, result in metrics["results"].items():
                    batch = make_sensor_batch(data[label+"_coordinates"], data[label+"_measurements"], truth[:, 2:], result["sigma"])
                    with torch.no_grad():
                        prediction = model.parameters_from_observations(batch).numpy()
                        field = model(batch, query).numpy()
                    saved = data[f"{label}_{method}_{seed}_parameters"]
                    np.testing.assert_allclose(prediction, saved, atol=2e-6, rtol=2e-5)
                    relative = np.linalg.norm(field-reference, axis=1)/np.linalg.norm(reference, axis=1)
                    np.testing.assert_allclose(relative, data[f"{label}_{method}_{seed}_field_relative_l2"], atol=5e-6, rtol=2e-5)
                    checked_runs += 1
                    largest_difference = max(largest_difference, float(np.max(np.abs(prediction-saved))))
    selected = min(metrics["training"], key=lambda seed: metrics["training"][seed]["physics_informed"]["validation_parameter_mse"])
    if int(selected) != metrics["selected_seed"]:
        raise ValueError("Bundled seed does not match the declared validation selection")
    case = json.loads((root/"examples/sparse_inverse.json").read_text(encoding="utf-8"))
    with np.load(_inside(root, case["observations"]), allow_pickle=False) as data:
        coordinates, measurements = data["coordinates"], data["measurements"]
    model, checkpoint = load_sensor_inverse(_inside(root, case["checkpoint"]))
    if checkpoint["metadata"]["seed"] != int(selected):
        raise ValueError("Bundled checkpoint seed differs from the validation selection")
    batch = make_sensor_batch(coordinates, measurements, case["source"], case["sigma"])
    with torch.no_grad():
        initial = model.parameters_from_observations(batch).numpy()[0]
    fitted, diagnostics = refine_parameters(coordinates, measurements, case["source"], initial, case["sigma"])
    if diagnostics["final_cost"] > diagnostics["initial_cost"]+1e-10:
        raise ValueError("The example refinement increases data misfit")
    refinement_checks = _refinement_audit(root)
    return {"status": "passed", "package_version": importlib.metadata.version("pinn-neural-operator-demo"),
            "binary_files_checked": len(manifest["binary_sha256"]), "neural_scenario_runs_checked": checked_runs,
            "physical_cases_per_run": len(truth), "max_parameter_replay_difference": largest_difference,
            "selected_seed": int(selected), "refinement_checks": refinement_checks, "example": {"observations": len(measurements),
                "initial_parameters": initial.tolist(), "refined_parameters": fitted.tolist(),
                "initial_cost": diagnostics["initial_cost"], "final_cost": diagnostics["final_cost"],
                "solver_status": diagnostics["status"], "numerical_rank": diagnostics["local_information"]["numerical_rank"]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=Path("outputs/release_audit.json"))
    args = parser.parse_args()
    result = audit(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
