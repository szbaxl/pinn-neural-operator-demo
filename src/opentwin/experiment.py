"""Run the forward, inverse and source-design experiments."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import scipy
import torch

from .physics import solve, sample_parameters, observe
from .models import pde_residual
from .learning import fit_operator, fit_pinn
from .inverse import infer, design, operator_observations


def dataset(n, seed, nx=33, nt=21, stress=False):
    theta = sample_parameters(n, seed, stress)
    fields = []
    for parameters in theta:
        x, t, u = solve(parameters, nx=nx, times=np.linspace(0, 1, nt))
        fields.append(u)
    xx, tt = np.meshgrid(x, t)
    return theta, np.c_[xx.ravel(), tt.ravel()], np.stack(fields).reshape(n, -1), x, t


def evaluate(model, data, seed=300):
    theta, coords, truth, _, _ = data
    predictions = operator_observations(model, theta, coords)
    relative = np.linalg.norm(predictions-truth, axis=1)/np.linalg.norm(truth, axis=1)
    generator = torch.Generator().manual_seed(seed)
    xt = torch.rand(512, 2, generator=generator, requires_grad=True)
    parameters = torch.tensor(theta[np.arange(512) % len(theta)], dtype=torch.float32)
    residual = pde_residual(model.paired(parameters, xt), xt, parameters).detach().numpy()
    return {"relative_l2_mean": float(relative.mean()), "relative_l2_p90": float(np.quantile(relative, .9)),
            "absolute_rmse": float(np.mean((predictions-truth)**2)**.5),
            "pde_residual_rms": float(np.mean(residual**2)**.5)}, predictions, relative


def run(args):
    if min(args.train, args.shared_steps, args.steps, args.pinn_steps) < 1 or args.posterior_grid < 5 or args.posterior_grid % 2 != 1:
        raise ValueError("Positive training sizes and odd posterior grid >= 5 required")
    torch.set_num_threads(2)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    sets = {"train": dataset(args.train, args.seed), "validation": dataset(12, args.seed+1, nx=65, nt=41),
            "test": dataset(24, args.seed+2, nx=65, nt=41),
            "ood": dataset(24, args.seed+3, nx=65, nt=41, stress=True)}
    tr, va = sets["train"], sets["validation"]
    shared, shared_history, shared_seconds = fit_operator(*tr[:3], va[:3], args.shared_steps, seed=args.seed)
    initial = copy.deepcopy(shared.state_dict())
    data_only, data_history, data_seconds = fit_operator(*tr[:3], va[:3], args.steps,
        physics_weight=0., initial=initial, seed=args.seed+10)
    hybrid, hybrid_history, hybrid_seconds = fit_operator(*tr[:3], va[:3], args.steps,
        physics_weight=.02, initial=initial, seed=args.seed+10)
    report = {"configuration": vars(args), "environment": {"python": platform.python_version(),
              "torch": str(torch.__version__), "numpy": np.__version__, "scipy": scipy.__version__},
              "parameters": sum(p.numel() for p in hybrid.parameters()),
              "training_seconds": {"shared": shared_seconds, "data_only_continuation": data_seconds,
                                   "physics_continuation": hybrid_seconds},
              "operator": {}}
    predictions = {}
    for name in ("test", "ood"):
        report["operator"][name] = {}
        for label, model in (("data_only", data_only), ("physics_informed", hybrid)):
            metrics, pred, errors = evaluate(model, sets[name])
            report["operator"][name][label] = metrics
            predictions[f"{name}_{label}"] = pred
            predictions[f"{name}_{label}_errors"] = errors
    # Compare solver resolutions on a held-out case.
    check = sets["test"][0][0]
    _, _, coarse = solve(check, nx=65)
    _, _, refined = solve(check, nx=129)
    report["reference_refinement_relative_l2"] = float(np.linalg.norm(coarse-refined[:, ::2])/np.linalg.norm(refined[:, ::2]))
    # Time one case at a time on the same output grid.
    theta_t, coords_t = torch.tensor(check[None], dtype=torch.float32), torch.tensor(sets["test"][1], dtype=torch.float32)
    with torch.no_grad():
        hybrid(theta_t, coords_t)
        tic = time.perf_counter()
        for _ in range(30):
            hybrid(theta_t, coords_t)
        forward = (time.perf_counter()-tic)/30
    tic = time.perf_counter()
    for _ in range(5):
        solve(check)
    numerical = (time.perf_counter()-tic)/5
    report["single_case_timing_ms"] = {"operator_forward": forward*1000, "numerical_solver": numerical*1000,
                                       "includes_training_or_inverse": False}
    # Generate the inverse-case observations on a finer grid.
    truth_theta = np.array([.07, 1.8, 2.1, .15, -.12])
    ox, ot = np.meshgrid([.2, .4, .6, .8], [.15, .3, .5, .75, 1.])
    obs_coords = np.c_[ox.ravel(), ot.ravel()]
    clean = observe(truth_theta, obs_coords, nx=129)
    sigma = .01
    measured = clean+np.random.default_rng(args.seed+20).normal(0, sigma, len(clean))
    pinn, pinn_history = fit_pinn(obs_coords, measured, truth_theta[2:], args.pinn_steps, seed=args.seed)
    pinn_theta = pinn.theta().detach().numpy()
    report["inverse_pinn"] = {"estimated_parameters": pinn_theta[:2].tolist(), "true_parameters": truth_theta[:2].tolist(),
        "relative_parameter_errors": (np.abs(pinn_theta[:2]-truth_theta[:2])/truth_theta[:2]).tolist(),
        "sparse_observations": len(measured), "final_history": pinn_history[-1]}
    # Estimate one observation-error scale from validation cases.
    val_predictions = operator_observations(hybrid, va[0], obs_coords)
    val_truth = np.stack([observe(v, obs_coords) for v in va[0]])
    discrepancy = float(np.mean((val_predictions-val_truth)**2)**.5)
    inverse_report, posterior_data = infer(hybrid, truth_theta[2:], obs_coords, measured,
                                            sigma, args.posterior_grid, discrepancy)
    inverse_report["true_parameters"] = truth_theta[:2].tolist()
    report["bayesian_inverse"] = inverse_report
    design_physics = [.09, 1.2]
    goal = observe(np.r_[design_physics, [2.2, .25, -.1]], obs_coords, nx=129)
    report["inverse_design"], design_data = design(hybrid, design_physics, obs_coords, goal)
    torch.save({"state_dict": hybrid.state_dict(), "width": hybrid.width, "rank": hybrid.rank,
                "architecture": "physics-regularized DeepONet", "schema": "D,k,a0,a1,a2"}, out/"operator.pt")
    torch.save({"state_dict": pinn.state_dict(), "coefficients": truth_theta[2:].tolist()}, out/"inverse_pinn.pt")
    histories = {"shared": shared_history, "data_only": data_history, "physics": hybrid_history, "pinn": pinn_history}
    np.savez_compressed(out/"fields.npz", **predictions, test_truth=sets["test"][2], ood_truth=sets["ood"][2],
                        x=sets["test"][3], t=sets["test"][4], test_parameters=sets["test"][0])
    np.savez_compressed(out/"posterior.npz", **posterior_data)
    np.savez_compressed(out/"design.npz", **design_data)
    np.savez_compressed(out/"training_data.npz", theta=tr[0], coordinates=tr[1], values=tr[2])
    report["training_data_sha256"] = hashlib.sha256((out/"training_data.npz").read_bytes()).hexdigest()
    report["total_seconds"] = time.perf_counter()-start
    (out/"history.json").write_text(json.dumps(histories), encoding="utf-8")
    (out/"metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    from .figures import create_figures
    create_figures(out)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="outputs/benchmark")
    parser.add_argument("--train", type=int, default=96)
    parser.add_argument("--shared-steps", type=int, default=1500)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--pinn-steps", type=int, default=3000)
    parser.add_argument("--posterior-grid", type=int, default=41)
    parser.add_argument("--seed", type=int, default=42)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
