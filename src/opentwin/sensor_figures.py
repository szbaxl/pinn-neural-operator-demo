"""Sensor-planning and inverse-validation figures from measured artifacts."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def create_figures(directory):
    root = Path(directory)
    data = np.load(root/'results.npz', allow_pickle=False)
    report = json.loads((root/'metrics.json').read_text(encoding='utf-8'))
    colors = ['#d77643', '#148a88', '#5267ae']
    names = ['uniform', 'neural_design', 'numerical_design']
    labels = ['Uniform', 'Neural sensitivity', 'Numerical sensitivity']
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False,
        'axes.spines.right': False, 'axes.titleweight': 'bold', 'text.color': '#172b45',
        'figure.facecolor': '#f8fafc', 'savefig.facecolor': '#f8fafc'})
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    fig.suptitle('OpenTwin  /  Which measurements make an inverse problem informative?',
                 fontsize=19, fontweight='bold', x=.02, ha='left')
    points = data['candidate_points']
    for ax, name, label, color in zip(axes[0], names, labels, colors):
        indices = data[f'{name}_indices']
        ax.scatter(points[:, 0], points[:, 1], c='#cbd5df', s=12, label='Eligible candidates')
        ax.scatter(points[indices, 0], points[indices, 1], c=color, marker='o', s=85, edgecolor='white', label='Selected')
        ax.set(title=f'{label} / {len(indices)} measurements', xlabel='Space x', ylabel='Time t', xlim=(0, 1), ylim=(0, 1.05))
        ax.legend(fontsize=8, frameon=False)
    ax = axes[1, 0]
    x = np.arange(3)
    for j in range(2):
        singular = [report['layouts'][name]['numerical_information']['singular_values'][j] for name in names]
        ax.bar(x+(j-.5)*.3, singular, width=.3, label=f'Singular value {j+1}', alpha=.75)
    ax.set_xticks(x, ['Uniform', 'Neural', 'Numerical'])
    ax.set_yscale('log')
    ax.set(title='Independent numerical identifiability', ylabel='Singular value of scaled J / noise')
    ax.legend(frameon=False, fontsize=8)
    for j, ax in enumerate(axes[1, 1:]):
        values = [100*(np.abs(data[f'{name}_estimates']-data['true_parameters'][:, None])/data['true_parameters'][:, None])[:, :, j].ravel() for name in names]
        box = ax.boxplot(values, tick_labels=['Uniform', 'Neural', 'Numerical'], patch_artist=True)
        for patch, color in zip(box['boxes'], colors):
            patch.set(facecolor=color, alpha=.6)
        ax.set(title=f'Repeated deterministic inversion / {("D", "k")[j]}', ylabel='Absolute relative parameter error (%)')
    fig.savefig(root/'sensor_design.png', dpi=180)
    plt.close(fig)
