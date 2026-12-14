"""Model comparison figures of the ML part, for the (pKa, dH) vector.

Reads results/ml/<model>/predictions.csv of the five models (run ml.run first). Every figure uses the vector, each
component in units of its SD over the 145 buffers (ml.SCALE):
  rmse.png             train / test vector RMSE (ml.vector_rmse)
  violin_residuals.png residuals of both components (SD units), all buffers
  ape.png              per-buffer relative error of the vector vs true pKa, all buffers
  taylor.png           Taylor diagram of the pooled z = (y - mean) / SD of the test set (reference SD: all buffers)
Output: results/ml/comparison/
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import MODEL_LABELS, RESULTS, TARGETS
from .data import PARAMS
from .ml import SCALE, vector_rmse
from .plots import TaylorDiagram

OUT = RESULTS / "ml" / "comparison"
MEAN = np.array([np.mean(PARAMS[t]) for t in TARGETS])
ORDER = ["random_forest", "elastic_net", "xgboost", "gpr", "svr"]    # colours as in the earlier figures
NAMES = [MODEL_LABELS[m] for m in ORDER]
COLORS = ["#9DBAD2", "#FE9C9D", "#98C897", "#9C6BA3", "#F6B26B"]


def plot_style():
    """Arial 7 pt, 4.5 x 3.5 cm axes, inward ticks, 600 dpi."""
    plt.rcParams.update({"font.size": 7, "font.family": "sans-serif", "font.sans-serif": "Arial",
                         "font.weight": "normal", "mathtext.fontset": "custom", "mathtext.rm": "Arial"})
    figsize = (4.5 / 2.54, 3.5 / 2.54)
    left, right, bottom, top = 0.2, 0.8, 0.2, 0.90
    plt.rcParams.update({"figure.figsize": (figsize[0] / (right - left), figsize[1] / (top - bottom)),
                         "figure.subplot.left": left, "figure.subplot.right": right,
                         "figure.subplot.bottom": bottom, "figure.subplot.top": top,
                         "axes.labelpad": 2, "axes.labelsize": 8})
    plt.rcParams.update({"legend.fontsize": 6, "legend.frameon": False, "legend.labelspacing": 0.2,
                         "legend.handlelength": 1.5, "legend.columnspacing": 1})
    plt.rcParams.update({"savefig.bbox": "tight", "savefig.pad_inches": 0.02, "savefig.dpi": 600})
    plt.rcParams.update({"xtick.direction": "in", "ytick.direction": "in", "xtick.major.size": 3,
                         "ytick.major.size": 3})
    plt.rcParams.update({"axes.formatter.limits": (-2, 3)})


def load(model):
    """(actual (n, 2), predicted (n, 2), is_test) of a model."""
    path = RESULTS / "ml" / model / "predictions.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found: run `uv run main.py ml` for all five models first")
    d = pd.read_csv(path, index_col=0)
    return (d[[f"{t}_actual" for t in TARGETS]].to_numpy(), d[[f"{t}_pred" for t in TARGETS]].to_numpy(),
            (d["set"] == "test").to_numpy())


def save(fig, name):
    fig.savefig(OUT / name, dpi=600, bbox_inches="tight")
    plt.close(fig)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    with plt.rc_context():      # the figure style must not leak into the other stages
        plot_style()
        draw()


def draw():
    data = {m: load(m) for m in ORDER}

    # Train and test vector RMSE
    rmse = {"Train": np.array([vector_rmse(a[~te], p[~te]) for a, p, te in data.values()]),
            "Test": np.array([vector_rmse(a[te], p[te]) for a, p, te in data.values()])}
    fig, ax = plt.subplots()
    ax.grouped_bar(list(rmse.values()), labels=list(rmse), tick_labels=NAMES, group_spacing=1, colors=COLORS[:2],
                   edgecolor="black", linewidth=0.5)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("RMSE (SD units)")
    ax.legend()
    save(fig, "rmse.png")
    pd.DataFrame(rmse, index=NAMES).rename_axis("model").to_csv(OUT / "rmse.csv", float_format="%.4f")

    # Violin plot of residuals (both components, SD units, all buffers)
    residuals = [((p - a) / SCALE).ravel() for a, p, _ in data.values()]
    fig, ax = plt.subplots()
    parts = ax.violinplot(residuals, positions=range(len(ORDER)), showmedians=False, showextrema=False)
    for pc, c in zip(parts["bodies"], COLORS):  # pyright: ignore[reportArgumentType]
        pc.set_facecolor(c)
        pc.set_edgecolor("black")
        pc.set_linewidth(0.5)
        pc.set_alpha(0.8)
    ax.boxplot(residuals, positions=range(len(ORDER)), widths=0.1, patch_artist=True, manage_ticks=False,
               medianprops={"color": "black", "linewidth": 0.6}, whiskerprops={"color": "black", "linewidth": 0.6},
               capprops={"color": "black", "linewidth": 0},
               flierprops={"marker": "o", "markersize": 0, "markeredgecolor": "black", "linestyle": "none"},
               boxprops={"color": "black", "linewidth": 0.6, "facecolor": "#F5F5F5"})
    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels(NAMES)
    ax.set_ylabel("Residuals (SD units)")
    save(fig, "violin_residuals.png")

    # Relative error of the vector vs true pKa (all buffers)
    fig, axes = plt.subplots(2, 3, figsize=(6, 3.5), sharex=True, sharey=True)
    for i, (a, p, _) in enumerate(data.values()):
        ape = np.linalg.norm((p - a) / SCALE, axis=1) / np.linalg.norm(a / SCALE, axis=1)
        ax = axes[i // 3, i % 3]
        ax.scatter(a[:, 0], ape, color=COLORS[i], alpha=0.7, edgecolor="black", linewidth=0.5)
        ax.text(0.7, 0.9, NAMES[i], transform=ax.transAxes)
    axes[1, 2].axis("off")
    axes[1, 0].set_xlabel("True pK$_a$")
    axes[1, 1].set_xlabel("True pK$_a$")
    axes[0, 0].set_ylabel("Absolute Percentage Error")
    axes[1, 0].set_ylabel("Absolute Percentage Error")
    fig.tight_layout()
    save(fig, "ape.png")

    # Taylor diagram
    ref_std = float(np.std(((data[ORDER[0]][0] - MEAN) / SCALE).ravel()))
    fig = plt.figure(figsize=(3, 2.5))
    dia = TaylorDiagram(ref_std, fig=fig, label="Reference", srange=(0, 1.75))
    dia.samplePoints[0].set_color("k")
    dia.samplePoints[0].set_marker("D")
    dia.samplePoints[0].set_markersize(2)
    for i, (a, p, te) in enumerate(data.values()):
        actual, predicted = ((a[te] - MEAN) / SCALE).ravel(), ((p[te] - MEAN) / SCALE).ravel()
        dia.add_sample(float(np.std(predicted)), float(np.corrcoef(actual, predicted)[0, 1]), marker="o", ms=5, ls="",
                       mfc=COLORS[i], mec="black", markeredgewidth=0.5, label=NAMES[i], alpha=0.8)
    contours = dia.add_contours(levels=5, colors="0.5", linewidths=0.6)
    plt.clabel(contours, inline=1, fontsize=5, fmt="%.2e")
    dia.add_grid(linewidth=0.4, color="gray", alpha=0.5)
    ref_arc = dia.ax.lines[1]
    ref_arc.set_color("tab:red")
    ref_arc.set_linewidth(1)
    ref_arc.set_linestyle("--")
    fig.legend(dia.samplePoints, [p.get_label() for p in dia.samplePoints], numpoints=1, fontsize=5,
               loc="upper right", frameon=False)
    save(fig, "taylor.png")
