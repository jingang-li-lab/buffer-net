"""Structure -> (pKa, dH) with one of five models (XGBoost is the model of the paper).

Input: min-max scaled sparse Morgan count fingerprint (radius 2, substructures present in >= 5 buffers), random 80:20
split (seed 11). XGBoost fits both targets natively; the other models fit one model per target on standardised
targets. CO2 per cycle from the literature / predicted (pKa, dH) is computed with equilibrium.co2_per_cycle (stored in
predictions.csv, not plotted); dCp is not predicted: literature value (actual; class mean if missing) and the mean of
the training buffers of the same charge class (pred; simulation.dcp_default).

Error metric: RMSE of the (pKa, dH) vector, each component in units of its SD over the 145 buffers (vector_rmse);
only the parity plots are per target. SHAP per target (Tree / Linear / Kernel explainer by model type).
SHAP of Q (absorption uptake, equilibrium.CT) and -dpH/dT (simulation.heat) computed from the predicted (pKa, dH)
(explain_objectives; permutation SHAP, one explainer per charge type za).
Output: results/ml/<model>/{predictions.csv, shap_values.npz, plots/, substructures/<target>/}
"""
import re
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from rdkit import Chem
from rdkit.Chem import Draw
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import KFold, train_test_split
from sklearn.svm import SVR
from tqdm import tqdm
from xgboost import XGBRegressor

from .config import (
    FINGERPRINT,
    MIN_COUNT,
    MODELS,
    RADIUS,
    RESULTS,
    SEED,
    TARGET_LABELS,
    TARGETS,
    TEST_SIZE,
)
from .data import PARAMS, buffer_dataset
from .equilibrium import CT, P_ABS, T_ABS, co2_per_cycle
from .plots import COLORS, TSNE_EXCLUDE, buffer_type, colorbar, parity_plot, subplots, tsne_embed, tsne_plot
from .simulation import PH_SET, T1, T2, acid_charge, dcp_default, heat

SCALE = np.array([np.std(PARAMS[t]) for t in TARGETS])  # SD of pKa and dH over the 145 buffers


def entry_error(Y, P):
    """Per-buffer error of the (pKa, dH) vector: RMS over the two components, each in units of its SD (SCALE)."""
    return np.sqrt(np.mean(((np.asarray(P) - np.asarray(Y)) / SCALE) ** 2, axis=1))


def vector_rmse(Y, P):
    """RMSE of the (pKa, dH) vector over buffers and components, each component in units of its SD (dimensionless)."""
    return float(np.sqrt(np.mean(entry_error(Y, P) ** 2)))


def load_dataset():
    """X (min-max scaled fingerprint, columns f0..), Y (pka, enthalpy) and an info dict with the fingerprint metadata."""
    X, _, bit_infos, props = buffer_dataset(radius=RADIUS, use_descriptors=False, fingerprint=FINGERPRINT, min_count=MIN_COUNT)
    info = {"fp_ids": X.attrs["fp_ids"], "labels": list(X.columns), "bit_infos": bit_infos, "props": props}
    X.columns = [f"f{i}" for i in range(X.shape[1])]  # XGBoost rejects '[', ']' and '<' in names
    X = (X - X.min()) / (X.max() - X.min()).replace(0, 1)  # zero-variance columns stay 0
    Y = pd.DataFrame({t: [getattr(d, t) for d in props] for t in TARGETS}, index=X.index)
    return X, Y, info


def fit_single(name, X, y):
    """One model for one standardised target."""
    if name == "random_forest":
        return RandomForestRegressor(n_estimators=200, random_state=42, max_depth=10).fit(X, y)
    if name == "svr":
        return SVR(kernel="rbf", C=10.0, epsilon=1e-4, gamma=0.03).fit(X, y)
    if name == "gpr":
        kernel = ConstantKernel() * Matern(nu=2.5) + WhiteKernel()
        return GaussianProcessRegressor(kernel=kernel, alpha=1e-2, n_restarts_optimizer=0, normalize_y=True).fit(X, y)
    if name == "elastic_net":
        return ElasticNet(alpha=5e-3, l1_ratio=0.1, random_state=42, max_iter=100000).fit(X, y)
    raise ValueError(f"Unsupported model: {name}")


def fit_model(name, X_train, Y_train):
    """-> predict(X): (n, 2) [pka, enthalpy]; explain(X): SHAP values (n, features, 2) in target units."""
    if name == "xgboost":
        model = XGBRegressor(n_estimators=100, random_state=42, max_depth=7, learning_rate=0.1, reg_lambda=10.0)
        model.fit(X_train, Y_train)  # one tree ensemble per output (XGBoost's default multi-output mode)
        return model.predict, lambda X: shap.TreeExplainer(model).shap_values(X)
    mu, sd = Y_train.mean(), Y_train.std(ddof=0)
    models = [fit_single(name, X_train.values, ((Y_train[t] - mu[t]) / sd[t]).values) for t in TARGETS]

    def predict(X):
        return np.column_stack([m.predict(np.asarray(X)) * sd[t] + mu[t] for m, t in zip(models, TARGETS)])

    def explain(X):  # SHAP values scale with the target
        out = []
        for m, t in zip(models, TARGETS):
            if name == "elastic_net":
                sv = shap.LinearExplainer(m, X.values).shap_values(X.values)
            elif name in ("svr", "gpr"):
                sv = shap.KernelExplainer(m.predict, shap.kmeans(X.values, 10)).shap_values(X.values, silent=True)
            else:
                sv = shap.TreeExplainer(m).shap_values(X.values)
            out.append(np.asarray(sv) * sd[t])
        return np.stack(out, axis=-1)

    return predict, explain


SHAP_DISPLAY = 10            # features shown in the SHAP summary (what fits a 3.5 cm axis)


def q_abs(pka, dh, za, dcp):
    """Absorption uptake Q (mol/L) = C_T(25 C, 5 % CO2) - 0.2 M, as Q_abs in candidates.py."""
    return CT(T_ABS, P_ABS, pKb=pka, dHb=dh * 1e3, dCpb=dcp, za=za)[0] - 0.2


def dphdt(pka, dh, za, dcp):
    """-dpH/dT (K^-1, signed: positive = pH falls): pH 7.7 at 25 C, closed, heated to 60 C (simulation.heat)."""
    return (PH_SET - heat(SimpleNamespace(pka=pka, enthalpy=dh, heat_capacity=dcp, za=za), PH_SET)) / (T2 - T1)


# objective: (chemical model, plot unit factor, SHAP axis label)
OBJECTIVES = {"Q": (q_abs, 1, "SHAP value of $Q$ (mol L$^{-1}$)"),
              "dpHdT": (dphdt, 100, "SHAP value of $-$dpH/d$T$ (10$^{-2}$ K$^{-1}$)")}


def explain_objectives(predict, X, X_train, za, dcp):
    """SHAP values (n, features, objectives) of Q and -dpH/dT computed from the predicted (pKa, dH).
    za and dCp are fixed per buffer, so one permutation explainer per charge type za (background: kmeans of the
    training buffers, as for the Kernel explainers)."""
    out = np.zeros((len(X), X.shape[1], len(OBJECTIVES)))
    masker = shap.maskers.Independent(shap.kmeans(X_train.values, 10).data)
    for z in np.unique(za):
        rows = np.flatnonzero(za == z)
        for k, (name, (model, _, _)) in enumerate(OBJECTIVES.items()):
            tqdm.write(f"SHAP {name}, za = {z}: {len(rows)} buffers")
            f = lambda A, model=model, z=z, c=dcp[rows[0]]: np.array(
                [model(p, h, int(z), c) for p, h in np.asarray(predict(A))[:, :2]])
            out[rows, :, k] = shap.PermutationExplainer(f, masker, seed=SEED)(X.values[rows], silent=False).values
    return out


def shap_plot(sv, X, labels, path, xlabel="SHAP value"):
    """SHAP beeswarm of the top SHAP_DISPLAY features in the common style (colour: coolwarm)."""
    cmap = plt.get_cmap("coolwarm")
    fig, ax = subplots()
    pos = ax.get_position()
    plt.sca(ax)
    shap.summary_plot(sv, X, feature_names=labels, max_display=SHAP_DISPLAY, plot_size=None, color_bar=False,
                      cmap=cmap, show=False)
    ax.set_position(pos)                       # summary_plot ends with tight_layout: back to the fixed axis size
    for c in ax.collections:
        c.set_sizes([3])
    for line in ax.lines:
        line.set_linewidth(0.5)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.tick_params(axis="x", labelsize=7, direction="in")
    ax.tick_params(axis="y", labelsize=6)
    cb = colorbar(ax, plt.cm.ScalarMappable(cmap=cmap), "Feature value")
    cb.set_ticks([0, 1], labels=["Low", "High"])
    cb.outline.set_visible(False)
    fig.savefig(path)
    plt.close(fig)


def run(model):
    """Fit `model` on the 80 % split, write predictions, SHAP and plots to results/ml/<model>/. Returns the RMSEs."""
    if model not in MODELS:
        raise ValueError(f"Unknown model {model}; choose from {MODELS}")
    out = RESULTS / "ml" / model
    plot_dir, sub_dir = out / "plots", out / "substructures"
    plot_dir.mkdir(parents=True, exist_ok=True)
    bar = tqdm(total=5, desc=f"ml/{model}", leave=False)

    X, Y, info = load_dataset()
    fp_ids, feature_labels, bit_infos = info["fp_ids"], info["labels"], info["bit_infos"]
    mols = {d.name: Chem.MolFromSmiles(d.smiles) for d in info["props"]}
    za = pd.Series([acid_charge(d.name, d.smiles) for d in info["props"]], index=X.index)  # fixed by structure
    i_train, i_test = train_test_split(np.arange(len(X)), test_size=TEST_SIZE, random_state=SEED)
    X_train, Y_train = X.iloc[i_train], Y.iloc[i_train]
    is_test = np.isin(np.arange(len(X)), i_test)

    bar.set_postfix_str("fit")
    predict, explain = fit_model(model, X_train, Y_train)
    pred = pd.DataFrame(predict(X), index=X.index, columns=TARGETS)
    rmse = {"train": vector_rmse(Y[~is_test], pred[~is_test]), "test": vector_rmse(Y[is_test], pred[is_test])}
    bar.update()

    bar.set_postfix_str("SHAP")
    shap_values = explain(X)  # (n_buffers, n_features, n_targets)
    bar.update()

    bar.set_postfix_str("t-SNE")  # structure fingerprints, marker = buffer type, colour = per-buffer vector error
    types = np.array([buffer_type(mols[n], n) for n in X.index])
    X_fp = buffer_dataset(radius=RADIUS, use_descriptors=False, fingerprint="sparse", min_count=1)[0]
    keep = np.array([n not in TSNE_EXCLUDE for n in X.index])
    emb = tsne_embed(X_fp.loc[X.index].values[keep], seed=SEED)
    pad = 0.05 * (emb.max(axis=0) - emb.min(axis=0))
    xlim = (emb[:, 0].min() - pad[0], emb[:, 0].max() + pad[0])
    ylim = (emb[:, 1].min() - pad[1], emb[:, 1].max() + pad[1])
    err = entry_error(Y, pred)[keep]
    for name, m in [("train", ~is_test[keep]), ("test", is_test[keep])]:
        tsne_plot(emb[m], err[m], list(types[keep][m]), plot_dir / f"tsne_{name}.png", xlim, ylim, err.max(),
                  f"{name.capitalize()} (n = {m.sum()})", label="RMSE (SD units)")
    bar.update()

    bar.set_postfix_str("plots")
    for j, t in enumerate(TARGETS):
        a, p, label = Y[t].to_numpy(), pred[t].to_numpy(), TARGET_LABELS[t]
        parity_plot([(a[~is_test], p[~is_test], "Train", COLORS[0]), (a[is_test], p[is_test], "Test", COLORS[1])],
                    plot_dir / f"parity_all_{t}.png", label, f"MSE {np.mean((p - a) ** 2):.2g}")
        e = p[is_test] - a[is_test]
        parity_plot([(a[is_test], p[is_test], "Test", COLORS[1])], plot_dir / f"parity_test_{t}.png", label,
                    f"MAE {np.abs(e).mean():.2g}\nMSE {(e ** 2).mean():.2g}")

        sv = shap_values[:, :, j]
        shap_plot(sv, X.values, feature_labels, plot_dir / f"shap_{t}.png")

        # Top-32 SHAP substructures drawn as SVG
        (sub_dir / t).mkdir(parents=True, exist_ok=True)
        ranked = np.argsort(np.abs(sv).mean(axis=0))[::-1]
        top = [feature_labels[i] for i in ranked if feature_labels[i] in fp_ids][:32]
        for rank, lab in enumerate(top, 1):
            fid = fp_ids[lab]
            src = next((n for n in X.index if fid in bit_infos[n]), None)
            if src is None:
                continue
            safe = re.sub(r"[^A-Za-z0-9]+", "_", lab).strip("_")
            (sub_dir / t / f"{rank:02d}_{safe}_{fid}.svg").write_text(Draw.DrawMorganBit(mols[src], fid, bit_infos[src]))

    # SHAP of Q and -dpH/dT from the predicted (pKa, dH); dCp of the structure-only case (training buffers)
    bar.set_postfix_str("SHAP of Q, -dpH/dT (slow)")
    dcp_pred = np.array([dcp_default(z, i_train) for z in za])
    shap_obj = explain_objectives(predict, X, X_train, za.to_numpy(), dcp_pred)
    for k, (obj, (_, unit, xlabel)) in enumerate(OBJECTIVES.items()):
        shap_plot(unit * shap_obj[:, :, k], X.values, feature_labels, plot_dir / f"shap_{obj}.png", xlabel)
    bar.update()

    bar.set_postfix_str("save")
    dcp = {"actual": [d.heat_capacity if np.isfinite(d.heat_capacity) else dcp_default(z) for d, z in zip(info["props"], za)],
           "pred": [dcp_default(z, i_train) for z in za]}               # dCp of the structure-only case: training buffers
    for df, cp in ((Y, dcp["actual"]), (pred, dcp["pred"])):  # CO2 per cycle: stored, not plotted
        df["co2_cycle"] = [co2_per_cycle(p, h, z, c) for p, h, z, c in zip(df["pka"], df["enthalpy"], za, cp)]
    np.savez(out / "shap_values.npz", shap_values=shap_values, targets=np.array(TARGETS),
             shap_objectives=shap_obj, objectives=np.array(list(OBJECTIVES)),
             feature_names=np.array(feature_labels), buffer_names=np.array(X.index))
    pd.concat([pd.DataFrame({"set": np.where(is_test, "test", "train"), "acid_charge": za}, index=X.index),
               Y.add_suffix("_actual"), pred.add_suffix("_pred")], axis=1).rename_axis("name").to_csv(out / "predictions.csv")
    bar.update()
    bar.close()
    return rmse
