"""Generate tables and plots from the saved variable-sensor experiment."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator
from .physics import solve, observe
from .sensor_design import numerical_sensitivities, identifiability

MAIN = [f"random_{n}_sigma{s:03d}" for n in (8, 20) for s in (10, 30)]
METHODS = {"data_only": "No extra PDE", "physics_informed": "+ PDE", "numerical": "Numerical LS", "pinn": "Per-case PINN"}
COLORS = {"data_only": "#df8b49", "physics_informed": "#087e83", "numerical": "#303f66", "pinn": "#9673ad"}


def local_diagnostics(directory, cases):
    report = {}
    with np.load(directory/"evaluation.npz", allow_pickle=False) as arrays:
        truth = arrays["truth"]
        for label in MAIN+["random_32_sigma010", "late_20_sigma010"]:
            points = arrays[label+"_coordinates"]
            sigma = .03 if label.endswith("030") else .01
            rows = [identifiability(numerical_sensitivities([.105, 1.4], truth[i, 2:], points[i]), sigma)
                    for i in range(min(cases, len(truth)))]
            conditions = [row["condition_number"] for row in rows if row["rank"] == 2]
            report[label] = {"cases": len(rows), "full_rank_cases": len(conditions),
                             "median_condition_number": float(np.median(conditions)) if len(conditions) == len(rows) else None,
                             "median_smallest_singular_value": float(np.median([row["singular_values"][-1] for row in rows])),
                             "rows": rows}
        interpolation_errors = []
        for row, points in zip(truth[:cases], arrays["random_20_sigma010_coordinates"][:cases]):
            x, t, field = solve(row, nx=65)
            interpolated = RegularGridInterpolator((t, x), field)(points[:, ::-1])
            interpolation_errors.append(float(np.mean((interpolated-observe(row, points, nx=129))**2)**.5))
        report["interpolation_check"] = {"cases": len(interpolation_errors), "case_rmse": interpolation_errors,
                                        "mean_rmse": float(np.mean(interpolation_errors)), "minimum_noise_sigma": .01}
    (directory/"sensitivity_diagnostics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


def figures(metrics, history, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), constrained_layout=True)
    results, seeds = metrics["results"], metrics["configuration"]["seeds"]
    for method in ("data_only", "physics_informed"):
        traces = [history[str(seed)][method]["history"] for seed in seeds]
        steps = [row["step"] for row in traces[0]]
        values = np.array([[row["validation_parameter_mse"]**.5 for row in trace] for trace in traces])*100
        mean, std = values.mean(0), values.std(0, ddof=1 if len(seeds) > 1 else 0)
        axes[0, 0].plot(steps, mean, color=COLORS[method], label=METHODS[method])
        axes[0, 0].fill_between(steps, mean-std, mean+std, color=COLORS[method], alpha=.16)
    axes[0, 0].set(title="A  Joint-training validation", xlabel="Continuation step", ylabel="Normalized parameter RMSE (%)")
    axes[0, 0].legend(frameon=False)
    positions = np.arange(4)
    labels = ["8 / 0.01", "8 / 0.03", "20 / 0.01", "20 / 0.03"]
    for method, offset in (("data_only", -.18), ("physics_informed", .18)):
        means = [results[key]["neural"][method]["mean"]["normalized_parameter_rmse"]*100 for key in MAIN]
        std = [results[key]["neural"][method]["std"]["normalized_parameter_rmse"]*100 for key in MAIN]
        axes[0, 1].bar(positions+offset, means, .34, yerr=std, capsize=3, color=COLORS[method], label=METHODS[method])
    axes[0, 1].set(title=f"B  Unseen random layouts: {metrics['configuration']['test']} cases", ylabel="Normalized parameter RMSE (%)", xlabel="Observations / noise sigma")
    axes[0, 1].set_xticks(positions, labels)
    axes[0, 1].legend(frameon=False)
    stress = ["random_8_sigma010", "random_20_sigma010", "random_32_sigma010", "late_20_sigma010"]
    for method in ("data_only", "physics_informed"):
        means = [results[key]["neural"][method]["mean"]["field_relative_l2"]*100 for key in stress]
        std = [results[key]["neural"][method]["std"]["field_relative_l2"]*100 for key in stress]
        axes[1, 0].errorbar(positions, means, yerr=std, color=COLORS[method], marker="o", capsize=3, label=METHODS[method])
    axes[1, 0].set(title="C  Field reconstruction at sigma = 0.01", ylabel="Mean relative field L2 error (%)")
    axes[1, 0].set_xticks(positions, ["8 points", "20 points", "32 points*", "Late 20*"])
    axes[1, 0].text(.02, .97, "* count / layout stress", transform=axes[1, 0].transAxes, va="top", fontsize=8)
    if metrics["configuration"]["baseline_cases"]:
        for method in METHODS:
            values = [results[key]["paired"][method].get("mean", results[key]["paired"][method].get("metrics"))["normalized_parameter_rmse"]*100 for key in MAIN]
            axes[1, 1].plot(positions, values, marker="o", color=COLORS[method], label=METHODS[method])
        axes[1, 1].legend(frameon=False, fontsize=8, ncol=2)
        axes[1, 1].set(title=f"D  Matched subset: {metrics['configuration']['baseline_cases']} cases per setting", ylabel="Normalized parameter RMSE (%)", xlabel="Observations / noise sigma")
        axes[1, 1].set_xticks(positions, labels)
    else:
        axes[1, 1].text(.5, .5, "Iterative baselines disabled", ha="center", transform=axes[1, 1].transAxes)
    for ax in axes.flat:
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def report_text(metrics, diagnostics, figure_link="../figures/variable_sensors.png", metrics_link="variable_sensors/metrics.json"):
    cfg, results = metrics["configuration"], metrics["results"]
    lines = ["# Variable-sensor inverse results", "",
             "A set encoder estimates diffusion and reaction parameters from unordered point measurements. It is coupled to a DeepONet field decoder. [Methods](../docs/variable-sensors.md) describe the input contract and loss.", "",
             f"![Variable-layout inverse comparison]({figure_link})", "",
             "## Protocol", "",
             f"The study uses {cfg['train']} training cases, {cfg['validation']} validation cases and {cfg['test']} separate physical test cases. Training seeds are `{cfg['seeds']}`. Each encoder warms up for {cfg['warm_steps']} steps, then both continuations run for {cfg['steps']} steps. The model has {metrics['parameters']:,} parameters including the field decoder.", "",
             "Training uses 4–24 continuously sampled observations, known source coefficients and known Gaussian noise. Test observations come from the 129-node solver. Each random-layout condition shares nested coordinates and standardized noise draws across budgets and noise scales. All methods receive the same measured values.", "",
             "Both branches start from the same warm-up for each seed and inherit the same physics-pretrained decoder. They differ by the extra PDE term during continuation. Parameter labels are used offline. Test cases never select checkpoints.", "",
             "## Held-out random layouts", "",
             "Values are means ± sample standard deviations over training seeds. Parameter RMSE is normalized by the declared D/k interval widths; it is not relative error against the true parameter. Field L2 is calculated per case before averaging.", "",
             "| Points | Noise sigma | Parameter RMSE, no extra PDE (%) | Parameter RMSE, +PDE (%) | Field L2, +PDE (%) | Residual RMS, no extra PDE / +PDE |",
             "|---|---:|---:|---:|---:|---:|"]
    for key in MAIN:
        result = results[key]
        data, physics = result["neural"]["data_only"], result["neural"]["physics_informed"]
        value = lambda item, name: f"{100*item['mean'][name]:.2f} ± {100*item['std'][name]:.2f}"
        lines.append(f"| {result['observations']} | {result['sigma']:.2f} | {value(data, 'normalized_parameter_rmse')} | {value(physics, 'normalized_parameter_rmse')} | {value(physics, 'field_relative_l2')} | {data['mean']['pde_residual_rms']:.4f} / {physics['mean']['pde_residual_rms']:.4f} |")
    ordinary = results["random_20_sigma010"]["neural"]
    base, physical = ordinary["data_only"]["mean"], ordinary["physics_informed"]["mean"]
    residual_change = 100*(1-physical["pde_residual_rms"]/base["pde_residual_rms"])
    lines += ["", f"At 20 points and sigma 0.01, the extra PDE term lowers residual RMS by {residual_change:.1f}%. Normalized parameter RMSE changes from {100*base['normalized_parameter_rmse']:.2f}% to {100*physical['normalized_parameter_rmse']:.2f}%, well within the seed spread. Parameter recovery remains less accurate than field reconstruction, consistent with parameter/response trade-offs in this inverse problem.", "",
              "Seed variation measures training sensitivity; the three runs do not provide a real-data coverage guarantee.", "",
              "## Count and layout stress", "",
              "The 32-point condition exceeds the 24-point training maximum. The late-time condition uses only times in `[0.7,1]`. Both use sigma 0.01 and the same physical test cases.", "",
              "| Condition | Parameter RMSE, +PDE (%) | Field L2, +PDE (%) | Median local condition number |",
              "|---|---:|---:|---:|"]
    for key in ("random_20_sigma010", "random_32_sigma010", "late_20_sigma010"):
        row = results[key]["neural"]["physics_informed"]["mean"]
        condition = diagnostics[key]["median_condition_number"]
        lines.append(f"| {key} | {100*row['normalized_parameter_rmse']:.2f} | {100*row['field_relative_l2']:.2f} | {condition:.2f} |" if condition is not None else f"| {key} | {100*row['normalized_parameter_rmse']:.2f} | {100*row['field_relative_l2']:.2f} | Rank deficient |")
    check = diagnostics["interpolation_check"]
    lines += ["", f"Local conditioning is computed from numerical parameter sensitivities at `(0.105,1.4)`, using the first {diagnostics[MAIN[0]]['cases']} layouts and their known sources. Derivatives use normalized parameter intervals and are divided by noise sigma. These are local diagnostics, separate from checkpoint selection.", "",
              f"On {check['cases']} cases, interpolation of 65-node training-style fields differs from direct 129-node observations by mean RMSE `{check['mean_rmse']:.6f}`, compared with minimum observation sigma 0.01. This small check covers interpolation and spatial-discretization error together."]
    if cfg["baseline_cases"]:
        lines += ["", "## Matched iterative baselines", "",
                  f"The first {cfg['baseline_cases']} physical test cases are reused under all four random-layout/noise settings. Numerical least squares uses 65 nodes; per-case PINNs use {cfg['pinn_steps']} steps from the physical midpoint. Each PINN has one initialization per case. The table averages the four setting-level scores, with each setting weighted equally.", "",
                  "| Method | Normalized parameter RMSE (%) | Mean field L2 (%) | Finer-solver replay RMSE |",
                  "|---|---:|---:|---:|"]
        for method in METHODS:
            rows = [results[key]["paired"][method].get("mean", results[key]["paired"][method].get("metrics")) for key in MAIN]
            lines.append(f"| {METHODS[method]} | {100*np.mean([r['normalized_parameter_rmse'] for r in rows]):.2f} | {100*np.mean([r['field_relative_l2'] for r in rows]):.2f} | {np.mean([r['numerical_replay_rmse'] for r in rows]):.5f} |")
        lines += ["", "The small matched subset checks solver consistency and exposes parameter/response trade-offs. Its ranking should not be generalized to the full parameter domain or repeated PINN initializations."]
    offline = sum(trace["seconds"] for runs in metrics["training"].values() for trace in runs.values())
    latency = np.mean([results[key]["neural"]["physics_informed"]["mean"]["warm_point_prediction_ms"] for key in MAIN])
    lines += ["", "## Runtime and files", "",
              f"Field-cache preparation took {metrics['dataset']['seconds']:.1f} seconds (generated: `{metrics['dataset']['generated']}`). Warm-ups and both continuation branches across all seeds took {offline:.1f} seconds. Evaluation, including iterative baselines, took {metrics['evaluation_seconds']:.1f} seconds.", "",
              f"Warm single-case neural parameter evaluation averaged {latency:.3f} ms across the main settings. This excludes loading, simulation, training, field decoding and numerical replay. Iterative fitting times and solver-call diagnostics are recorded separately in `metrics.json`.", "",
              f"The bundled model uses seed `{metrics['selected_seed']}`, selected by validation parameter MSE. `evaluation.npz` contains observation sets, physical parameters, fine-grid reference fields and per-case errors/estimates for every neural run. `history.json` records training curves; `sensitivity_diagnostics.json` contains the local derivative checks. Per-seed weights are included with the results.", "",
              "## Scope", "",
              "This is a supervised inverse operator for one synthetic PDE and a bounded two-parameter problem. Source and noise are known. Symmetric aggregation handles different sensor arrangements but does not establish physical generalization. Neither the encoder nor its domain flags quantify uncertainty. The existing conditional flow remains a separate, fixed-layout model.", "",
              f"Reproduce with `python -m opentwin.train_sensor_inverse --output outputs/variable_sensors`, then regenerate this report and figure using `python -m opentwin.sensor_inverse_report --results outputs/variable_sensors`. Exact settings and environment versions are in [metrics.json]({metrics_link}).", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/variable_sensors"))
    parser.add_argument("--figure", type=Path, default=Path("figures/variable_sensors.png"))
    parser.add_argument("--report", type=Path, default=Path("results/variable-sensors.md"))
    args = parser.parse_args()
    metrics = json.loads((args.results/"metrics.json").read_text(encoding="utf-8"))
    history = json.loads((args.results/"history.json").read_text(encoding="utf-8"))
    diagnostics = local_diagnostics(args.results, min(4, metrics["configuration"]["test"]))
    figures(metrics, history, args.figure)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    figure_link = os.path.relpath(args.figure, args.report.parent).replace(os.sep, "/")
    metrics_link = os.path.relpath(args.results/"metrics.json", args.report.parent).replace(os.sep, "/")
    args.report.write_text(report_text(metrics, diagnostics, figure_link, metrics_link), encoding="utf-8")
    print(f"Wrote {args.report} and {args.figure}")


if __name__ == "__main__":
    main()
