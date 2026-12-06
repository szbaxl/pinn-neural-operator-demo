"""Conditional generative posterior diagnostics from saved measured results."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def create_figures(directory):
    directory = Path(directory)
    metrics = json.loads((directory/"metrics.json").read_text(encoding="utf-8"))
    data = np.load(directory/"posterior_samples.npz", allow_pickle=False)
    calibration = np.load(directory/"calibration.npz", allow_pickle=False)
    history = json.loads((directory/"history.json").read_text(encoding="utf-8"))
    ink, teal, orange = "#172b45", "#148a88", "#d77643"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
        "axes.spines.right": False, "text.color": ink, "axes.titleweight": "bold",
        "figure.facecolor": "#f8fafc", "savefig.facecolor": "#f8fafc"})
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    fig.suptitle("PINN & Neural Operator Demo / Conditional posterior estimation", fontsize=20,
                 fontweight="bold", x=.02, ha="left")
    samples, reference = data["samples"], data["reference"]
    ax = axes[0, 0]
    ax.scatter(samples[:1500, 0], samples[:1500, 1], s=3, alpha=.15, c=teal, rasterized=True, label="Generated samples")
    ordered = np.sort(reference.ravel())[::-1]
    levels = np.unique([ordered[np.searchsorted(np.cumsum(ordered), q)] for q in (.95, .5)])
    ax.contour(data["d"], data["k"], reference.T, levels=levels, colors=ink, linewidths=1.5)
    ax.plot([], [], c=ink, label="Numerical 50/95% regions")
    ax.set(title="01   Learned conditional posterior", xlabel="Diffusivity D", ylabel="Reaction k")
    ax.legend(fontsize=8, frameon=False)
    for j, (name, axis) in enumerate((("Diffusivity D", data["d"]), ("Reaction k", data["k"]))):
        ax = axes[0, j+1]
        ax.hist(samples[:, j], bins=50, density=True, color=teal, alpha=.5, label="Conditional flow")
        marginal = reference.sum(1-j)
        ax.plot(axis, marginal/(axis[1]-axis[0]), c=ink, lw=2, label="Numerical reference")
        ax.set(title=f"0{j+2}   Marginal / {name}", xlabel=name, ylabel="Density")
        ax.legend(fontsize=8, frameon=False)
    ax = axes[1, 0]
    ax.plot([h["step"] for h in history], [h["validation_nll"] for h in history], c=teal)
    ax.set(title="04   Held-out conditional log likelihood", xlabel="Optimizer step", ylabel="Validation NLL")
    ax = axes[1, 1]
    levels = [.5, .8, .9, .95]
    for j, (label, color) in enumerate((("D", teal), ("k", orange))):
        ax.plot(levels, [metrics["calibration"][f"coverage_{q:g}"][j] for q in levels], "o-", c=color, label=label)
    ax.plot([.4, 1.], [.4, 1.], "--", c=ink, lw=1, label="Nominal")
    ax.set(title=f"05   Prior-predictive coverage / {len(calibration['truth'])} cases",
           xlabel="Nominal central interval", ylabel="Empirical marginal coverage", xlim=(.45, 1), ylim=(.35, 1.02))
    ax.legend(fontsize=8, frameon=False)
    ax = axes[1, 2]
    predictive = data["predictive"]
    n = np.arange(predictive.shape[1])
    low, high = np.quantile(predictive, [.025, .975], axis=0)
    ax.fill_between(n, low, high, color=teal, alpha=.2, label="95% latent-response band")
    ax.plot(n, predictive.mean(0), c=teal, label="PDE replay mean")
    ax.plot(n, data["observations"], "o", mfc="none", c=ink, ms=4, label="Noisy observations")
    ax.set(title="06   Independent PDE replay / 64 draws", xlabel="Sensor index", ylabel="Dimensionless response")
    ax.legend(fontsize=8, frameon=False)
    fig.savefig(directory/"conditional_posterior.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3), constrained_layout=True)
    for j, ax in enumerate(axes):
        ax.hist(calibration["ranks"][:, j], bins=np.linspace(0, 1, 11), color=teal, alpha=.65)
        ax.axhline(len(calibration["ranks"])/10, color=ink, ls="--", lw=1)
        ax.set(title=f"Marginal rank / {('D','k')[j]}", xlabel="Fraction of posterior draws below generating value", ylabel="Count")
    fig.savefig(directory/"conditional_ranks.png", dpi=180)
    plt.close(fig)
