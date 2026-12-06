"""Deterministic inverse-operator comparisons, generated from measured results."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def create_figures(directory):
    root = Path(directory)
    data = np.load(root/"predictions.npz", allow_pickle=False)
    history = json.loads((root/"history.json").read_text(encoding="utf-8"))
    ink, teal, orange = "#172b45", "#148a88", "#d77643"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                        "axes.spines.right": False, "axes.titleweight": "bold", "text.color": ink,
                        "figure.facecolor": "#f8fafc", "savefig.facecolor": "#f8fafc"})
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    fig.suptitle("PINN & Neural Operator Demo / Inverse prediction", fontsize=20,
                 fontweight="bold", x=.02, ha="left")
    for j, label in enumerate(("Diffusivity D", "Reaction k")):
        ax = axes[0, j]
        for key, color, name in (("data_only", orange, "No extra PDE loss"), ("physics_informed", teal, "PDE regularized")):
            ax.scatter(data["test_truth"][:, j], data[f"test_{key}"][:, j], s=15, alpha=.6, c=color, label=name)
        lims = [data["test_truth"][:, j].min(), data["test_truth"][:, j].max()]
        ax.plot(lims, lims, "--", c=ink, lw=1)
        ax.set(title=f"0{j+1}   Held-out parameter identification", xlabel=f"True {label}", ylabel=f"Predicted {label}")
        ax.legend(frameon=False, fontsize=8)
    ax = axes[0, 2]
    for key, color, label in (("data_only", orange, "No extra PDE loss"), ("physics_informed", teal, "PDE regularized")):
        h = history[key]
        ax.semilogy([v["step"] for v in h], [v["validation_parameter_mse"] for v in h], c=color, label=label)
    ax.set(title="03   Matched continuation budget", xlabel="Optimizer step", ylabel="Normalized validation parameter MSE")
    ax.legend(frameon=False, fontsize=8)
    for j, name in enumerate(("D", "k")):
        ax = axes[1, j]
        values = [100*np.abs(data[f"{split}_{key}"][:, j]-data[f"{split}_truth"][:, j])/data[f"{split}_truth"][:, j]
                  for split in ("test", "ood") for key in ("data_only", "physics_informed")]
        box = ax.boxplot(values, tick_labels=["No PDE\nID", "PDE\nID", "No PDE\nOOD*", "PDE\nOOD*"], patch_artist=True)
        for patch, color in zip(box["boxes"], [orange, teal]*2):
            patch.set(facecolor=color, alpha=.6)
        ax.set(title=f"0{4+j}   Relative identification error / {name}", ylabel="Absolute relative error (%)")
        ax.set_xlabel("OOD*: D below the admissible output interval", fontsize=8)
    ax = axes[1, 2]
    n = np.arange(20)
    ax.plot(n, data["main_observations"], "o", c=ink, mfc="none", ms=4, label="Noisy observations")
    ax.plot(n, data["main_data_only_replay"], ":", c=orange, label="No extra PDE / numerical replay")
    ax.plot(n, data["main_physics_informed_replay"], c=teal, label="Physics estimate / PDE replay")
    ax.set(title="06   Independent numerical replay", xlabel="Sensor index", ylabel="Dimensionless response")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(root/"deterministic_inverse.png", dpi=180)
    plt.close(fig)
