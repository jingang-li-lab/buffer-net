import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def plot_style():
    plt.rcParams.update({
        "font.size": 7,
        "font.family": "sans-serif",
        "font.sans-serif": "Arial",
        "font.weight": "normal",
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
    })

    # Figsize and layout settings
    figsize = (4.5 / 2.54, 3.5 / 2.54)  # Convert from cm to inches
    left, right, bottom, top = 0.2, 0.8, 0.2, 0.90
    plt.rcParams.update({
        "figure.figsize": (figsize[0] / (right - left), figsize[1] / (top - bottom)),
        "figure.subplot.left": left,
        "figure.subplot.right": right,
        "figure.subplot.bottom": bottom,
        "figure.subplot.top": top,
        "axes.labelpad": 2,
        "axes.labelsize": 8,
    })

    # Legend properties
    plt.rcParams.update({
        "legend.fontsize": 6,
        "legend.frameon": False,
        "legend.labelspacing": 0.2,
        "legend.handlelength": 1.5,
        "legend.columnspacing": 1,
    })

    # Save properties
    plt.rcParams.update({
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "savefig.dpi": 600,
    })

    # Move the tick inwards
    plt.rcParams.update({
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 3,
        "ytick.major.size": 3,
    })

    # Set tick label format to scientific notation
    plt.rcParams.update({
        "axes.formatter.limits": (-2, 3),
    })

plot_style()

colors = [
    "#9DBAD2",
    "#FE9C9D",
    "#98C897",
    "#9C6BA3",
    "#F6B26B",
]

# Figure 1: MAE and LOOMAE for different models
models = ["random_forest", "elastic_net", "xgboost", "gpr", "svr"]
model_names = ["RF", "ENet", "XGBoost", "GPR", "SVR"]
means: dict[str, np.ndarray] = {
    "MAE": np.zeros(len(models)),
    "LOO-MAE": np.zeros(len(models))
}
r_squares = {
    "MAE": np.zeros(len(models)),
    "LOO-MAE": np.zeros(len(models))
}

for i, model in enumerate(models):
    results = pd.read_csv(f"data/formal/{model}_32/data.csv")
    mae = (results["Predicted"] - results["Actual"]).abs().mean()
    loo_mae = (results["LOO_Predicted"] - results["Actual"]).abs().mean()
    means["MAE"][i] = mae
    means["LOO-MAE"][i] = loo_mae
    r_squares["MAE"][i] = 1 - ((results["Predicted"] - results["Actual"]) ** 2).sum() / ((results["Actual"] - results["Actual"].mean()) ** 2).sum()
    r_squares["LOO-MAE"][i] = 1 - ((results["LOO_Predicted"] - results["Actual"]) ** 2).sum() / ((results["Actual"] - results["Actual"].mean()) ** 2).sum()

fig, ax = plt.subplots()
res = ax.grouped_bar(means, tick_labels=model_names, group_spacing=1, colors=colors[:2], edgecolor="black", linewidth=0.5)  # type: ignore
# No x ticks length
ax.tick_params(axis="x", length=0)
ax.set_ylabel("MAE")
ax.legend()
fig.savefig("figures/model_comparison_mae.png", dpi=600, bbox_inches="tight")

# Figure 2: R^2 for different models

fig, ax = plt.subplots()
res = ax.grouped_bar(r_squares, tick_labels=model_names, group_spacing=1, colors=colors[:2], edgecolor="black", linewidth=0.5)  # type: ignore
# No x ticks length
ax.tick_params(axis="x", length=0)
ax.set_ylabel("$R^2$")
ax.legend(ncol=2)
ax.set_ylim(0, 1.15)
fig.savefig("figures/model_comparison_r2.png", dpi=600, bbox_inches="tight")

# Figure 3: Violin plot of residuals for different models
residuals = {}
for model in models:
    results = pd.read_csv(f"data/formal/{model}_32/data.csv")
    residuals[model] = results["Predicted"] - results["Actual"]

fig, ax = plt.subplots()
data_to_plot = [residuals[m] for m in models]
parts = ax.violinplot(
    data_to_plot, positions=range(len(models)), showmedians=False,
    showextrema=False)
for i, pc in enumerate(parts["bodies"]):  # type: ignore
    pc.set_facecolor(colors[i % len(colors)])
    pc.set_edgecolor("black")
    pc.set_linewidth(0.5)
    pc.set_alpha(0.8)
bp = ax.boxplot(data_to_plot, positions=range(len(models)), widths=0.1,
                patch_artist=True, manage_ticks=False,
                medianprops=dict(color="black", linewidth=0.6),
                whiskerprops=dict(color="black", linewidth=0.6),
                capprops=dict(color="black", linewidth=0),
                flierprops=dict(marker="o", markersize=0, markeredgecolor="black", linestyle="none"),
                boxprops=dict(color="black", linewidth=0.6, facecolor="#F5F5F5"))
ax.set_xticks(range(len(models)))
ax.set_xticklabels(model_names)
ax.set_ylabel("Residuals")
fig.savefig("figures/model_comparison_violin_residuals.png", dpi=600, bbox_inches="tight")

# Figure 4: APE vs true values for different models

fig, axes = plt.subplots(2, 3, figsize=(6, 3.5), sharex=True, sharey=True)
for i, model in enumerate(models):
    results = pd.read_csv(f"data/formal/{model}_32/data.csv")
    ape = (results["Predicted"] - results["Actual"]).abs() / results["Actual"].abs()
    ax = axes[i // 3, i % 3]
    ax.scatter(results["Actual"], ape, color=colors[i % len(colors)], alpha=0.7, edgecolor="black", linewidth=0.5)
    ax.text(0.7, 0.9, model_names[i], transform=ax.transAxes)
axes[1, 2].axis("off")
axes[1, 0].set_xlabel("True Values")
axes[1, 1].set_xlabel("True Values")
axes[0, 0].set_ylabel("Absolute Percentage Error")
axes[1, 0].set_ylabel("Absolute Percentage Error")
fig.tight_layout()
fig.savefig("figures/model_comparison_ape.png", dpi=600, bbox_inches="tight")

# Figure 5: Corrolation matrix of features for different models
# NEED TO REDUCE FEATURE NUMBER TO MAKE THIS PLOT READABLE

correlations = {}
for model in models:
    results = pd.read_csv(f"data/formal/{model}_32/data.csv", index_col=0)
    features = [col for col in results.columns]
    features.remove("Actual")
    features.remove("Predicted")
    features.remove("LOO_Predicted")
    corr_matrix = results[features].corr()
    correlations[model] = corr_matrix

fig, axes = plt.subplots(2, 3, figsize=(6, 3.5))
for i, model in enumerate(models):
    ax = axes[i // 3, i % 3]
    cax = ax.matshow(correlations[model], cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_title(model_names[i])
    ax.set_xticks(range(len(correlations[model].columns)))
    ax.set_yticks(range(len(correlations[model].columns)))
    ax.set_xticklabels(correlations[model].columns, rotation=90, fontsize=6)
    ax.set_yticklabels(correlations[model].columns, fontsize=6)

axes[1, 2].axis("off")
fig.tight_layout()
fig.savefig("figures/model_comparison_correlations.png", dpi=600, bbox_inches="tight")

# Figure 6: Taylor diagram (LOO predictions, using TaylorDiagram from sample.py)
from sample import TaylorDiagram

results0 = pd.read_csv(f"data/formal/{models[0]}_32/data.csv", index_col=0)
ref_std = float(np.std(results0["Actual"].values))

fig = plt.figure(figsize=(3, 2.5))
dia = TaylorDiagram(ref_std, fig=fig, label="Reference", srange=(0, 1.75))
dia.samplePoints[0].set_color("k")
dia.samplePoints[0].set_marker("D")
dia.samplePoints[0].set_markersize(2)

for i, (model, name) in enumerate(zip(models, model_names)):
    results = pd.read_csv(f"data/formal/{model}_32/data.csv", index_col=0)
    actual = results["Actual"].values
    predicted = results["LOO_Predicted"].values
    pred_std = float(np.std(predicted))
    corr = float(np.corrcoef(actual, predicted)[0, 1])
    dia.add_sample(pred_std, corr,
                   marker="o", ms=5, ls="",
                   mfc=colors[i % len(colors)], mec="black",
                   markeredgewidth=0.5, label=name, alpha=0.8)

contours = dia.add_contours(levels=5, colors="0.5", linewidths=0.6)
plt.clabel(contours, inline=1, fontsize=5, fmt="%.2e")
dia.add_grid(linewidth=0.4, color="gray", alpha=0.5)

ref_arc = dia.ax.lines[1]
ref_arc.set_color("tab:red")
ref_arc.set_linewidth(1)
ref_arc.set_linestyle("--")

fig.legend(dia.samplePoints,
           [p.get_label() for p in dia.samplePoints],
           numpoints=1, fontsize=5, loc="upper right",
           frameon=False)
fig.savefig("figures/model_comparison_taylor.png", dpi=600, bbox_inches="tight")
