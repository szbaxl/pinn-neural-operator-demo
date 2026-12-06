"""Publication-style static figures generated solely from measured artifacts."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, TEAL, ORANGE, BLUE = "#172b45", "#148a88", "#d77643", "#5267ae"


def create_figures(directory):
    directory = Path(directory)
    report = json.loads((directory/"metrics.json").read_text(encoding="utf-8"))
    fields = np.load(directory/"fields.npz")
    post = np.load(directory/"posterior.npz")
    design = np.load(directory/"design.npz")
    history = json.loads((directory/"history.json").read_text(encoding="utf-8"))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
        "axes.spines.right": False, "axes.labelcolor": INK, "text.color": INK, "axes.titleweight": "bold",
        "figure.facecolor": "#f8fafc", "axes.facecolor": "white", "savefig.facecolor": "#f8fafc"})
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.2), constrained_layout=True)
    fig.suptitle("PINN & Neural Operator Demo / Forward and inverse problems", fontsize=21, fontweight="bold", x=.02, ha="left")
    shape = (len(fields["t"]), len(fields["x"]))
    truth, prediction = fields["test_truth"][0].reshape(shape), fields["test_physics_informed"][0].reshape(shape)
    for ax, z, title, cmap in zip(axes[0], (truth, prediction, np.abs(truth-prediction)),
            ("01   Numerical reference", "02   Physics-informed operator", "03   Absolute field error"),
            ("viridis", "viridis", "magma")):
        kwargs = {"vmin": 0, "vmax": truth.max()} if cmap == "viridis" else {}
        im = ax.imshow(z, origin="lower", extent=[0, 1, 0, 1], aspect="auto", cmap=cmap, **kwargs)
        ax.set(xlabel="Space x", ylabel="Time t", title=title)
        fig.colorbar(im, ax=ax, shrink=.8, label="Dimensionless u" if cmap == "viridis" else "|Prediction − reference|")
    ax = axes[1, 0]
    groups = [fields[f"{split}_{method}_errors"]*100 for split in ("test", "ood") for method in ("data_only", "physics_informed")]
    box = ax.boxplot(groups, patch_artist=True, tick_labels=["Data\nID", "Physics\nID", "Data\nOOD", "Physics\nOOD"], widths=.55)
    for patch, color in zip(box["boxes"], [ORANGE, TEAL]*2):
        patch.set(facecolor=color, alpha=.65)
    ax.set(title="04   Held-out solution families", ylabel="Relative field L2 error (%)")
    ax.grid(axis="y", alpha=.15)
    ax = axes[1, 1]
    # Equal probability-mass thresholds for 50% and 95% credible regions.
    for key, color, label in (("reference", INK, "Numerical posterior"), ("raw", ORANGE, "Raw surrogate"),
                              ("corrected", TEAL, "+ 81 numerical anchors")):
        mass = post[key]
        ordered = np.sort(mass.ravel())[::-1]
        levels = np.unique([ordered[min(np.searchsorted(np.cumsum(ordered), q), len(ordered)-1)] for q in (.95, .5)])
        ax.contour(post["d"], post["k"], mass.T, levels=levels, colors=color, linewidths=1.5,
                   linestyles="--" if key == "corrected" else "-")
        ax.plot([], [], color=color, label=label)
    true = report["bayesian_inverse"]["true_parameters"]
    ax.scatter(*true, marker="*", s=90, c=BLUE, zorder=5, label="Generating parameters")
    ax.set(title="05   Bayesian inverse problem", xlabel="Diffusivity D", ylabel="Reaction k")
    ax.legend(fontsize=8, frameon=False)
    ax = axes[1, 2]
    n = np.arange(len(design["target"]))
    ax.plot(n, design["initial"], ":", c=ORANGE, label="Initial source / solver")
    ax.plot(n, design["target"], "o", mfc="none", c=INK, ms=5, label="Target")
    ax.plot(n, design["replay"], "-", c=TEAL, label="Designed source / solver")
    ax.set(title="06   Inverse design, independently replayed", xlabel="Target sensor index", ylabel="Dimensionless response u")
    ax.legend(fontsize=8, frameon=False)
    fig.savefig(directory/"overview.png", dpi=180)
    fig.savefig(directory/"overview.svg")
    svg = directory/"overview.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines())+"\n", encoding="utf-8")
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.9), constrained_layout=True)
    for label, key, color in (("Data only", "data_only", ORANGE), ("Physics informed", "physics", TEAL)):
        h = history[key]
        axes[0].semilogy([v["step"] for v in h], [v["validation_mse"]**.5 for v in h], c=color, label=label)
    axes[0].set(title="Validation / matched continuation steps", xlabel="Optimizer step", ylabel="Field RMSE")
    axes[0].legend(frameon=False)
    h = history["pinn"]
    values = np.array([v["parameters"] for v in h])
    steps = [v["step"] for v in h]
    axes[1].plot(steps, values[:, 0], c=TEAL, label="PINN D")
    axes[1].axhline(true[0], c=TEAL, ls="--", label="True D")
    axes[1].set(title="Sparse inverse PINN / diffusivity", xlabel="Optimizer step", ylabel="D")
    axes[1].legend(frameon=False)
    axes[2].plot(steps, values[:, 1], c=BLUE, label="PINN k")
    axes[2].axhline(true[1], c=BLUE, ls="--", label="True k")
    axes[2].set(title="Sparse inverse PINN / reaction", xlabel="Optimizer step", ylabel="k")
    axes[2].legend(frameon=False)
    fig.savefig(directory/"diagnostics.png", dpi=180)
    plt.close(fig)
