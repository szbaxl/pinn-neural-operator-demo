"""Summarize the refinement study and inspect its largest parameter-error increase."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .physics import BOUNDS, observe
from .refinement_study import SCENARIOS


def failure_case(directory, grid_size):
    width = BOUNDS[:2, 1]-BOUNDS[:2, 0]
    with np.load(directory/"evaluation.npz", allow_pickle=False) as arrays:
        truth = arrays["truth"]
        candidates = []
        for label in SCENARIOS:
            before = np.mean(((arrays[label+"_initial_parameters"]-truth[:, :2])/width)**2, axis=1)**.5
            after = np.mean(((arrays[label+"_refined_parameters"]-truth[:, :2])/width)**2, axis=1)**.5
            index = int(np.argmax(after-before))
            candidates.append((float(after[index]-before[index]), label, index, float(before[index]), float(after[index])))
        _, label, index, before, after = max(candidates)
        case = {"selection": "largest after-minus-before normalized parameter error across the reported cases",
                "scenario": label, "case_index": index, "sigma": .03 if label.endswith("030") else .01,
                "source": truth[index, 2:].tolist(), "true_parameters_for_evaluation_only": truth[index, :2].tolist(),
                "coordinates": arrays[label+"_coordinates"][index].tolist(),
                "measurements": arrays[label+"_measurements"][index].tolist(),
                "initial_parameters": arrays[label+"_initial_parameters"][index].tolist(),
                "refined_parameters": arrays[label+"_refined_parameters"][index].tolist(),
                "initial_normalized_parameter_error": before, "refined_normalized_parameter_error": after,
                "initial_cost": float(arrays[label+"_initial_cost"][index]),
                "refined_cost": float(arrays[label+"_refined_cost"][index])}
    fingerprint = hashlib.sha256(json.dumps({key: case[key] for key in ("coordinates", "measurements", "source", "sigma")}, sort_keys=True).encode()).hexdigest()
    path = directory/"failure_surface.npz"
    cached = False
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if str(saved["input_sha256"]) == fingerprint and len(saved["d"]) == grid_size:
                d, k, costs = saved["d"], saved["k"], saved["costs"]
                cached = True
    if not cached:
        d, k = [np.linspace(lower, upper, grid_size) for lower, upper in BOUNDS[:2]]
        points, measured = np.array(case["coordinates"]), np.array(case["measurements"])
        costs = np.array([[.5*np.sum(((observe([di, ki, *case["source"]], points)-measured)/case["sigma"])**2)
                           for di in d] for ki in k])
        np.savez_compressed(path, d=d, k=k, costs=costs, input_sha256=fingerprint)
    case["surface_grid"] = grid_size
    case["surface_input_sha256"] = fingerprint
    (directory/"failure_case.json").write_text(json.dumps(case, indent=2), encoding="utf-8")
    return case, d, k, costs


def plot(metrics, arrays, traces, case, d, k, costs, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    labels = ["8 / .01", "8 / .03", "20 / .01", "20 / .03", "Late 20 / .01"]
    positions = np.arange(len(SCENARIOS))
    for method, offset, color, name in (("neural", -.18, "#df8b49", "Neural initial estimate"),
                                       ("refined", .18, "#087e83", "PDE refinement")):
        values = [100*metrics["results"][label][method]["normalized_parameter_rmse"] for label in SCENARIOS]
        axes[0, 0].bar(positions+offset, values, .34, color=color, label=name)
        fields = [100*metrics["results"][label][method]["field_relative_l2"] for label in SCENARIOS]
        axes[0, 1].plot(positions, fields, marker="o", color=color, label=name)
    axes[0, 0].set(title="A  Parameter recovery", ylabel="Normalized parameter RMSE (%)")
    axes[0, 1].set(title="B  Field consistency under PDE replay", ylabel="Mean relative field L2 (%)")
    for axis in axes[0]:
        axis.set_xticks(positions, labels, fontsize=8)
        axis.set_xlabel("Points / noise sigma")
        axis.legend(frameon=False, fontsize=8)
        axis.grid(axis="y", alpha=.18)
        axis.set_axisbelow(True)
    surface = axes[1, 0].pcolormesh(d, k, np.log10(1+costs-costs.min()), shading="auto", cmap="Blues")
    fig.colorbar(surface, ax=axes[1, 0], label="log10(1 + misfit − grid minimum)")
    row = traces[case["scenario"]]["warm"][case["case_index"]]
    trajectory = np.array([entry["unit_parameters"] for entry in row["trace"]])
    trajectory = BOUNDS[:2, 0]+trajectory*(BOUNDS[:2, 1]-BOUNDS[:2, 0])
    axes[1, 0].plot(*trajectory.T, color="#df8b49", lw=1.5)
    for key, marker, color, name in (("initial_parameters", "o", "#df8b49", "Neural"),
                                     ("refined_parameters", "s", "#087e83", "Refined"),
                                     ("true_parameters_for_evaluation_only", "*", "#192a56", "Generating parameters")):
        axes[1, 0].scatter(*case[key], marker=marker, c=color, s=65, edgecolors="white", linewidths=.7, label=name)
    axes[1, 0].set(title="C  Selected failure: fitting noise moves parameters", xlabel="Diffusivity D", ylabel="Reaction k")
    axes[1, 0].legend(frameon=True, fontsize=7, loc="best")
    width = BOUNDS[:2, 1]-BOUNDS[:2, 0]
    all_before, all_after = [], []
    for label in SCENARIOS:
        before = 100*np.mean(((arrays[label+"_initial_parameters"]-arrays["truth"][:, :2])/width)**2, axis=1)**.5
        after = 100*np.mean(((arrays[label+"_refined_parameters"]-arrays["truth"][:, :2])/width)**2, axis=1)**.5
        all_before.extend(before); all_after.extend(after)
        axes[1, 1].scatter(before, after, color="#df8b49" if label.endswith("030") else "#087e83", s=14, alpha=.45)
    limit = 1.07*max(max(all_before), max(all_after))
    axes[1, 1].plot([0, limit], [0, limit], "--", color="#555555", lw=1)
    axes[1, 1].set(xlim=(0, limit), ylim=(0, limit), title="D  Smaller misfit can worsen parameters",
                   xlabel="Initial normalized parameter error (%)", ylabel="Refined normalized parameter error (%)")
    axes[1, 1].text(.03, .96, "Above diagonal: parameter error increased\nOrange: sigma .03; teal: sigma .01", transform=axes[1, 1].transAxes, va="top", fontsize=8)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def text_report(metrics, case, figure_link, metrics_link):
    rows = metrics["results"]
    cfg = metrics["configuration"]
    lines = ["# Learning-assisted parameter recovery", "",
             "The set encoder supplies an initial estimate; a bounded numerical solver refines it using tangent-linear PDE derivatives. [Derivation and implementation](../docs/refinement.md) link the governing equations to the code.", "",
             f"![Parameter recovery and failure analysis]({figure_link})", "",
             "## Protocol", "",
             f"The selected seed-29 model is evaluated on {cfg['cases']} physical cases under five observation conditions. Both learned and midpoint starts use the same {cfg['nx']}-node tangent solver, at most {cfg['iterations']} iterations and 50 model evaluations. No true D/k values enter fitting. All parameters and observations are reused from the earlier study; these are solver-development and descriptive comparisons.", "",
             "The neural column uses one validation-selected checkpoint, whereas the earlier variable-layout report averages three seeds. All field errors here use independent 129-node numerical replay of the estimated parameters, with the same output grid and reference for both columns.", "",
             "## Recovery and data fit", "",
             "Parameter RMSE is normalized by the D/k interval widths. The improvement count compares each case's normalized two-parameter error before and after refinement.", "",
             "| Condition | Parameter RMSE, initial / refined (%) | PDE replay field L2, initial / refined (%) | Replay RMSE, initial / refined | Parameter error improved |",
             "|---|---:|---:|---:|---:|"]
    for label in SCENARIOS:
        row = rows[label]; initial, refined = row["neural"], row["refined"]
        lines.append(f"| {row['points']} points, sigma {row['sigma']:.2f}{', late' if label.startswith('late') else ''} | {100*initial['normalized_parameter_rmse']:.2f} / {100*refined['normalized_parameter_rmse']:.2f} | {100*initial['field_relative_l2']:.2f} / {100*refined['field_relative_l2']:.2f} | {initial['replay_rmse']:.5f} / {refined['replay_rmse']:.5f} | {row['parameter_error_improved_cases']} / {row['cases']} |")
    lines += ["", "At higher noise, least-squares refinement lowers measurement misfit while increasing aggregate parameter error. The trained initial estimate carries information from the training distribution; optimization of one noisy measurement set can move away from the generating parameters. Refinement is therefore an explicit option, not a guaranteed accuracy improvement.", "",
              "## Optimizer checks and initialization cost", "",
              "SciPy TRF uses the same tangent residual/Jacobian backend on the first eight cases per condition, with the learned start. This checks the optimization implementation, separately from derivative checks against finite differences and the analytic PDE limit.", "",
              "| Condition | Mean augmented evaluations, learned / midpoint | Mean fit seconds, learned / midpoint | SciPy cost agreement | Budget stops |",
              "|---|---:|---:|---:|---:|"]
    for label in SCENARIOS:
        row = rows[label]
        stopped = sum(row["status_counts"].get(key, 0) for key in ("iteration_limit", "evaluation_limit", "line_search_failure"))
        lines.append(f"| {label} | {row['warm_mean_evaluations']:.2f} / {row['cold_mean_evaluations']:.2f} | {row['warm_mean_seconds']:.3f} / {row['cold_mean_seconds']:.3f} | {row['reference_cost_agreement_cases']} / {row['reference_cases']} | {stopped} |")
    agreement = sum(row["reference_cost_agreement_cases"] for row in rows.values())
    references = sum(row["reference_cases"] for row in rows.values())
    maximum = max(row["max_reference_relative_cost_gap"] or 0. for row in rows.values())
    decreases = sum(row["objective_nonincreasing_cases"] for row in rows.values())
    total = sum(row["cases"] for row in rows.values())
    lines += ["", f"Reference objectives agree within `1e-5 * (1 + reference_cost)` on {agreement}/{references} checks; maximum relative discrepancy is `{maximum:.2e}`. The 65-node fitting objective is nonincreasing on {decreases}/{total} refinements. Stop reasons, active bounds and local rank are retained for every case, including budget-limited runs.", "",
              f"The comparison took {metrics['seconds']:.1f} seconds locally. One augmented evaluation integrates the state and two sensitivity fields, so its count is not equivalent to an ordinary forward solve. Fit times exclude prior neural training, loading and fine-grid export. A smaller per-query solve count does not establish a full-workflow speedup.", "",
              "## A selected failure", "",
              f"Selection rule: the largest increase in normalized parameter error across the reported cases. The chosen observation condition is `{case['scenario']}`, case `{case['case_index']}`. Its weighted data misfit falls from {case['initial_cost']:.4f} to {case['refined_cost']:.4f}, while normalized parameter error rises from {100*case['initial_normalized_parameter_error']:.2f}% to {100*case['refined_normalized_parameter_error']:.2f}%.", "",
              "The cost surface and iterate path use the observed values only. The generating parameters appear as an evaluation marker. This deliberately selected example illustrates an estimation failure; it is not a representative sample of all cases. Local full rank and optimizer convergence do not imply recovery of the generating parameters.", "",
              "## Files and reproduction", "",
              f"[metrics.json]({metrics_link}) records configuration, source/checkpoint hashes and aggregate scores. `evaluation.npz` contains all per-case estimates and errors. `traces.json` contains accepted iterates, stop reasons, work counts and reference solves. `failure_case.json` and `failure_surface.npz` record the selected example and its numerical cost grid.", "",
              "```bash", "python -m opentwin.refinement_study --output outputs/refinement",
              "python -m opentwin.refinement_report --results outputs/refinement", "```", "",
              "Known source, known Gaussian noise and the same synthetic PDE are assumed throughout. The refinement supplies a point estimate, not posterior samples or calibrated uncertainty intervals.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/refinement"))
    parser.add_argument("--figure", type=Path, default=Path("figures/refinement.png"))
    parser.add_argument("--report", type=Path, default=Path("results/refinement.md"))
    parser.add_argument("--grid", type=int, default=31)
    args = parser.parse_args()
    if args.grid < 5:
        raise ValueError("Use at least five points per cost-surface axis")
    metrics = json.loads((args.results/"metrics.json").read_text(encoding="utf-8"))
    traces = json.loads((args.results/"traces.json").read_text(encoding="utf-8"))
    case, d, k, costs = failure_case(args.results, args.grid)
    with np.load(args.results/"evaluation.npz", allow_pickle=False) as arrays:
        plot(metrics, arrays, traces, case, d, k, costs, args.figure)
    figure_link = os.path.relpath(args.figure, args.report.parent).replace(os.sep, "/")
    metrics_link = os.path.relpath(args.results/"metrics.json", args.report.parent).replace(os.sep, "/")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(text_report(metrics, case, figure_link, metrics_link), encoding="utf-8")
    print(f"Wrote {args.report} and {args.figure}")


if __name__ == "__main__":
    main()
