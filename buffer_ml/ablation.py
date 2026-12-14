"""Hyper-parameter ablation of the ML part (ml.py): structure -> (pKa, dH) vector.

Metric: RMSE of the vector, each component in units of its SD over the 145 buffers (ml.vector_rmse).
  * Input and split as ml.py: min-max scaled sparse Morgan count fingerprint, 80:20, seed 11.
  * Five models; one independent model per target, targets standardised on the train set.
  * BASE = tuned configuration (the one of ml.py); every parameter is varied over 3 values with the others at BASE.
    Train / test RMSE on the seed-11 split and 5-fold CV RMSE on the train set.
Output: results/ml/ablation/{<model>.csv, <model>.png, all_models.csv}  (plot: train / test RMSE, dashed red line =
        test RMSE of BASE; CV RMSE is in the csv)
"""
import time

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from tqdm import tqdm
from xgboost import XGBRegressor

from .config import MODEL_LABELS, MODELS, RESULTS, SEED, TEST_SIZE
from .ml import load_dataset, vector_rmse

OUT = RESULTS / "ml" / "ablation"


def gpr(kernel, **p):
    k = {"matern15": Matern(nu=1.5), "matern25": Matern(nu=2.5), "rbf": RBF()}[kernel]
    return GaussianProcessRegressor(kernel=ConstantKernel() * k + WhiteKernel(), normalize_y=True, random_state=0, **p)


# model -> (factory, BASE = tuned params, {param: 3 values})
GRIDS = {
    "random_forest": (lambda **p: RandomForestRegressor(random_state=42, n_jobs=-1, **p),
                      {"n_estimators": 200, "max_depth": 10, "min_samples_leaf": 1, "max_features": 1.0},
                      {"n_estimators": [50, 200, 500], "max_depth": [3, 5, 10], "min_samples_leaf": [1, 3, 5],
                       "max_features": [0.3, 0.6, 1.0]}),
    "xgboost": (lambda **p: XGBRegressor(random_state=42, n_jobs=-1, **p),
                {"n_estimators": 100, "max_depth": 7, "learning_rate": 0.1, "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 10.0},
                {"n_estimators": [50, 100, 300], "max_depth": [3, 5, 7], "learning_rate": [0.03, 0.1, 0.3],
                 "subsample": [0.6, 0.8, 1.0], "colsample_bytree": [0.3, 0.6, 1.0], "reg_lambda": [0.1, 1.0, 10.0]}),
    "svr": (lambda **p: SVR(**p), {"kernel": "rbf", "C": 0.1, "epsilon": 1e-4, "gamma": "scale"},
            {"kernel": ["linear", "rbf", "poly"], "C": [0.1, 1.0, 10.0], "epsilon": [1e-4, 1e-3, 1e-2],
             "gamma": ["scale", "auto", 0.1]}),
    "gpr": (gpr, {"kernel": "matern25", "alpha": 1e-2, "n_restarts_optimizer": 0},
            {"kernel": ["matern15", "matern25", "rbf"], "alpha": [1e-3, 1e-2, 1e-1], "n_restarts_optimizer": [0, 5, 10]}),
    "elastic_net": (lambda **p: ElasticNet(random_state=42, max_iter=100000, **p), {"alpha": 1e-4, "l1_ratio": 0.5},
                    {"alpha": [1e-5, 1e-4, 1e-3], "l1_ratio": [0.1, 0.5, 0.9]}),
}


def build(name, params):
    """One standardised-target model per output."""
    return MultiOutputRegressor(TransformedTargetRegressor(GRIDS[name][0](**params), transformer=StandardScaler()))


def evaluate(name, params, data):
    X_tr, X_te, Y_tr, Y_te = data
    t0 = time.time()
    model = build(name, params).fit(X_tr, Y_tr)
    out = {"fit_time_s": time.time() - t0, "train_rmse": vector_rmse(Y_tr, model.predict(X_tr)),
           "test_rmse": vector_rmse(Y_te, model.predict(X_te))}
    P = cross_val_predict(clone(model), X_tr, Y_tr, cv=KFold(5, shuffle=True, random_state=SEED))
    out["cv_rmse"] = vector_rmse(Y_tr, P)
    return out


PARAM_LABELS = {"epsilon": "$\\epsilon$", "gamma": "$\\gamma$", "alpha": "$\\alpha$", "n_restarts_optimizer": "n_restarts"}


def plot_style():
    plt.rcParams.update({
        "font.size": 7, "font.family": "sans-serif", "font.sans-serif": "Arial", "font.weight": "normal",
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
        "axes.labelpad": 2, "axes.labelsize": 8,
        "legend.fontsize": 6, "legend.frameon": False, "legend.labelspacing": 0.2, "legend.handlelength": 1.5,
        "legend.columnspacing": 1,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "savefig.dpi": 600,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.major.size": 3, "ytick.major.size": 3,
        "axes.formatter.limits": (-2, 3),
    })


def fmt(v):
    try:
        return f"{float(v):g}"
    except (TypeError, ValueError):
        return str(v)


def plot_ablation(df, name):
    """One column per ablated parameter; bars = train / test vector RMSE.
    The dashed red line marks the test RMSE of the BASE configuration."""
    df = df[df["model"] == name]
    base = df[df["param"] == "BASE"].iloc[0]
    params = [p for p in df["param"].unique() if p != "BASE"]
    fig, axes = plt.subplots(1, len(params), figsize=(1.45 * len(params), 1.6), sharey="row",
                             squeeze=False, constrained_layout=True)
    for j, param in enumerate(params):
        sub = df[df["param"] == param]
        ax = axes[0, j]
        ax.grouped_bar({"Train": sub["train_rmse"].to_numpy(), "Test": sub["test_rmse"].to_numpy()},
                       tick_labels=[fmt(v) for v in sub["value"]], colors=["#9DBAD2", "#FE9C9D"], edgecolor="black",
                       linewidth=0.5)
        ax.axhline(base["test_rmse"], color="tab:red", linestyle="--", linewidth=0.8, zorder=0)
        ax.tick_params(axis="x", length=0)
        ax.set_xlabel(PARAM_LABELS.get(param, param))
        if j == 0:
            ax.set_ylabel("RMSE (SD units)")
    axes[0, 0].legend(ncol=2, loc="upper left")
    fig.suptitle(MODEL_LABELS[name], fontsize=8)
    fig.savefig(OUT / f"{name}.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def run(models=MODELS):
    """Ablation of `models`; a partial run keeps the other models' earlier rows in all_models.csv."""
    OUT.mkdir(parents=True, exist_ok=True)
    X, Y, _ = load_dataset()
    data = train_test_split(X.values, Y.values, test_size=TEST_SIZE, random_state=SEED)
    n_runs = sum(1 + sum(len(v) for v in GRIDS[m][2].values()) for m in models)
    frames = []
    with tqdm(total=n_runs, desc="ablation", leave=False) as bar:
        for name in models:
            _, base, grid = GRIDS[name]
            rows = [{"param": "BASE", "value": "-", **base, **evaluate(name, base, data)}]
            bar.update()
            for param, values in grid.items():
                for v in values:
                    p = {**base, param: v}
                    rows.append({"param": param, "value": v, "is_base": v == base[param], **p, **evaluate(name, p, data)})
                    bar.update()
            df = pd.DataFrame(rows)
            df.insert(0, "model", name)
            df.to_csv(OUT / f"{name}.csv", index=False)
            frames.append(df)
    all_df = pd.concat(frames, ignore_index=True)
    path = OUT / "all_models.csv"
    if len(models) < len(MODELS) and path.exists():
        old = pd.read_csv(path)
        all_df = pd.concat([old[~old["model"].isin(models)], all_df], ignore_index=True)
    all_df.to_csv(path, index=False)
    with plt.rc_context():      # the figure style must not leak into the other stages
        plot_style()
        for name in models:
            plot_ablation(all_df, name)
    table = pd.DataFrame(all_df)
    return table.loc[table["param"] == "BASE", ["model", "train_rmse", "test_rmse", "cv_rmse"]].set_index("model")
