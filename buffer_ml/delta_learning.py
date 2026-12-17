"""Delta learning with two objectives (absorption and regeneration): correct two equilibrium models with all
measurements at once and ask whether an untested buffer can improve the Pareto front of the measured ones.

Objectives (mol/L and K^-1; both larger = better):
  Q  equilibrium CO2 uptake at 25 C / 5 % CO2 of 0.2 M K2CO3 + 0.6 M buffer. Measured: the plateau of each capacity
     curve (xlsx "Capture capacity"), from a Weibull fit q(t) = q_inf (1 - exp(-(t/tau)^n)), so that slow buffers
     (AMP, BTP) are not counted short. Model: equilibrium.CT, rich-end carbon - 0.2 M (Q_abs of load_candidates).
  D  -dpH/dT of the solution (signed; positive = pH falls on heating): drives the temperature-swing regeneration.
     Measured: (pH 25 C - pH 60 C) / 35 K from xlsx "|dpHdT|" (simulation.measured_neg_dphdt).
     Model: simulation.heat (pH 7.7 at 25 C, closed, heated to 60 C, B-dot activities).
  Q at 25 C depends on pKa only, D on dH and on how much the buffer controls the pH: two different properties.
Each objective: measured = model + delta + eps, delta = a + b (model - mean) + g(x), integrated over a, b,
  g ~ GP on 4 physical features (the objective's own model value, charge type za, hindered amine, carbamate-forming
  amine), (tau, l) averaged with marginal-likelihood weights. Q and D are corrected independently.
Candidates = exactly the 145 buffers of the ML part (data/buffer_database.csv); measured buffers outside it (BTP,
  Meglumine) are data only. Two sources of the model's pKa / dH (candidates.load_candidates), analysed separately:
  literature (literature values) and structure (XGBoost from structure alone, out of fold for the 145).
Learning curve (structure source): leave-one-out RMSE of the corrected prediction vs the number of training buffers
  (every subset).
Pareto (scheme C): the measured front = measured buffers not beaten in both objectives by another measured one.
  From joint posterior samples ("possible worlds"):
  P_miss       = P(some untested buffer extends the front: for every front member it is better by > EPS in Q or D)
  P_dominates  = P(some untested buffer beats a front member by > EPS in both Q and D)
  The first counts trade-offs (e.g. more uptake, less regeneration), the second only clear improvements.
Output (results/delta_learning/), one figure per objective k = Q, D, structure source: parity_k.png (measured vs model
  and corrected; delta fitted without PARITY_LOO (AMPD), which is predicted out of sample), learning_curve_k.png;
  predictions.csv (literature) / predictions_structure.csv, Pareto plots (Q vs D, common axes):
  pareto_lit_{before,after}.png (the 145), pareto_ml_{before,after}.png (the 145 + measured buffers outside them),
  pareto_ml_before_after.png (structure, before and after delta learning), pareto_ml_vs_lit.png (both corrected).
  cache.pkl: the computed data behind the figures (compute -> cache -> plot); `main.py delta` replots from it, `--recompute`
  redoes the analysis (needed after changing the analysis code; a newer input file in data/ also triggers it).
  Pareto plots: the two "before" plots share their axis limits, so do the two "after" plots; one marker size throughout.
  Legends: Coarse = equilibrium model alone, Corrected = model + delta learning; each Pareto plot has its own axis limits.
"""
import pickle
from itertools import combinations
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
from adjustText import adjust_text
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from rdkit import Chem
from scipy.optimize import curve_fit
from tqdm import tqdm

from .candidates import load_candidates
from .config import DATABASE_CSV, EXPERIMENTS_XLSX, RESULTS, VENDOR_CSV
from .plots import (
    CMAP,
    COLORS,
    TYPE_MARKERS,
    buffer_type,
    colorbar,
    subplots,
    type_handles,
)
from .simulation import PH_SET, T1, T2, heat, measured_neg_dphdt

OUT = RESULTS / "delta_learning"
CACHE = "cache.pkl"            # computed data between analysis and plotting (see load_or_compute)
# per objective: measurement noise (placeholder until replicates exist) = EPS, prior SD of the offset, GP amplitudes
OBJ = {"Q": {"noise": 0.03, "off": 0.1, "tau": [0.03, 0.06, 0.12, 0.24], "label": "CO$_2$ uptake (mol L$^{-1}$)", "unit": 1,
             "sym": ("$Q$", "(mol L$^{-1}$)")},
       "D": {"noise": 0.001, "off": 0.005, "tau": [0.001, 0.002, 0.004, 0.008], "label": "$-$dpH/d$T$ (10$^{-2}$ K$^{-1}$)", "unit": 100,
             "sym": ("$-$dpH/d$T$", "(10$^{-2}$ K$^{-1}$)")}}
LS = [0.5, 1.0, 2.0]
# candidate sources (candidates.load_candidates): legend labels, output names
SRC = {"literature": {"before": "Coarse (lit.)", "after": "Corrected (lit.)", "tag": "lit", "csv": "predictions.csv"},
       "structure": {"before": "Coarse", "after": "Corrected", "tag": "ml", "csv": "predictions_structure.csv"}}
PARETO_S = 8                   # marker size of every Pareto scatter (candidates and measured)
PARITY_LOO = ["AMPD"]          # parity plots: delta fitted without these buffers, which are predicted out of sample
N_SAMPLES = 4000


def equilibrium_capacity():
    """{buffer: plateau of its capacity curve}, Weibull fit (handles the slow start and unfinished curves)."""
    rows = list(openpyxl.load_workbook(EXPERIMENTS_XLSX, data_only=True, read_only=True)["Capture capacity"].iter_rows(values_only=True))
    out = {}
    for j in range(0, len(rows[1]), 2):
        name = rows[1][j]
        if not isinstance(name, str) or rows[2][j] != "Time (min)":
            continue
        t, v = np.array([(r[j], r[j + 1]) for r in rows[3:] if isinstance(r[j], (int, float))
                         and isinstance(r[j + 1], (int, float))], float).T
        p, _ = curve_fit(lambda t, q, tau, n: q * (1 - np.exp(-(t / tau) ** n)), t, v,
                         p0=[v.max(), t[np.argmax(v >= v.max() / 2)], 1.5],
                         bounds=([0.9 * v.max(), 1, 0.5], [3 * v.max() + 0.05, 1e4, 4]), maxfev=20000)
        out[name.strip()] = p[0]
    return out


def physical_features(c, m):
    """The 4 inputs of the nonlinear part of delta; m = the objective's own model value."""
    hindered = (c.alpha_branching >= 2).astype(float)
    carbamate = ((c.n_primary_amine + c.n_secondary_amine) > 0) * (1 - hindered)
    return pd.DataFrame({"model": m, "za": c.za, "hindered": hindered, "carbamate": carbamate.astype(float)})


def kernels(c, m, off, taus):
    """{(tau, l): prior covariance of delta over all candidates}."""
    z = physical_features(c, m).to_numpy(float)
    z = (z - z.mean(0)) / z.std(0)
    d2 = ((z[:, None] - z[None]) ** 2).sum(-1)
    mc = m - m.mean()
    base = off ** 2 + 0.5 ** 2 * np.outer(mc, mc)                       # offset a, scale b
    return {(t, l): base + t ** 2 * np.exp(-0.5 * d2 / (l * np.sqrt(z.shape[1])) ** 2) for t in taus for l in LS}


def fit(K, idx, r, noise):
    """Posterior of delta given residuals r at idx: grid weights, means and covariances per (tau, l)."""
    logw, mus, covs = [], [], []
    for Kk in K.values():
        L = np.linalg.cholesky(Kk[np.ix_(idx, idx)] + noise ** 2 * np.eye(len(idx)))
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, r))
        v = np.linalg.solve(L, Kk[idx])
        mus.append(Kk[:, idx] @ alpha)
        covs.append(Kk - v.T @ v)
        logw.append(-0.5 * r @ alpha - np.log(np.diag(L)).sum())
    w = np.exp(np.array(logw) - max(logw))
    return w / w.sum(), np.array(mus), covs


def corrected_samples(c, m, y, o, rng):
    """Joint samples ("possible worlds") of the true value of every candidate: model + delta given the data y."""
    names = list(c.index)
    idx = np.array([names.index(b) for b in y])
    w, mus, covs = fit(kernels(c, m, o["off"], o["tau"]), idx, np.array(list(y.values())) - m[idx], o["noise"])
    pick = rng.choice(len(w), size=N_SAMPLES, p=w)
    f = np.empty((N_SAMPLES, len(c)))
    for g in np.unique(pick):
        f[pick == g] = rng.multivariate_normal(mus[g], covs[g] + 1e-12 * np.eye(len(c)), size=(pick == g).sum(),
                                               method="cholesky")
    return f + m


def parity_plot(k, y, model, pred, test, names):
    """Measured vs model alone and vs corrected for objective k (one figure); delta fitted without the buffers of
    `test` (bool mask), which are predicted out of sample (leave-out) and labelled."""
    u = OBJ[k]["unit"]                         # plotting unit
    x, b, p = u * y, u * model, u * pred
    def rmse(a, m):
        return f"{np.sqrt(np.mean((a[m] - x[m]) ** 2)):#.2g}"
    fig, ax = subplots()
    lim = [min(x.min(), b.min(), p.min()), max(x.max(), b.max(), p.max())]
    lim = [lim[0] - 0.06 * (lim[1] - lim[0]), lim[1] + 0.06 * (lim[1] - lim[0])]
    ax.plot(lim, lim, "k--", lw=0.6, zorder=0)
    ax.vlines(x, b, p, color="0.7", lw=0.5, zorder=1)
    ax.scatter(x, b, s=12, facecolor="white", edgecolor="0.5", lw=0.5, zorder=2,
               label=f"{SRC['structure']['before']} ({rmse(b, np.ones_like(test))})")
    ax.scatter(x[~test], p[~test], s=12, color=COLORS[0], edgecolor="black", lw=0.3, zorder=3,
               label=f"{SRC['structure']['after']}, fit ({rmse(p, ~test)})")
    ax.scatter(x[test], p[test], s=12, color=COLORS[1], edgecolor="black", lw=0.3, zorder=4,
               label=f"{SRC['structure']['after']}, LOO ({rmse(p, test)})")
    for n, xi, pi in zip(np.asarray(names)[test], x[test], p[test]):
        ax.annotate(n, (xi, pi), xytext=(-14, 6), textcoords="offset points", ha="right", va="bottom", fontsize=5,
                    color="0.2", arrowprops={"arrowstyle": "-", "color": "0.5", "lw": 0.3, "shrinkA": 0, "shrinkB": 2})
    sym, unit = OBJ[k]["sym"]
    ax.set(xlim=lim, ylim=lim, xlabel=f"{sym}$_\\mathrm{{meas}}$ {unit}", ylabel=f"{sym}$_\\mathrm{{pred}}$ {unit}")
    ax.legend(loc="upper left", title="RMSE", alignment="left", title_fontsize=6)
    fig.savefig(OUT / f"parity_{k}.png")
    plt.close(fig)


def delta_mean(K, idx, r, noise, at):
    """Posterior mean of delta at the candidates `at` (array) given residuals r at idx (fit, mean only, grid-weighted)."""
    logw, mus = [], []
    for Kk in K.values():
        L = np.linalg.cholesky(Kk[np.ix_(idx, idx)] + noise ** 2 * np.eye(len(idx)))
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, r))
        mus.append(Kk[np.ix_(np.atleast_1d(at), idx)] @ alpha)
        logw.append(-0.5 * r @ alpha - np.log(np.diag(L)).sum())
    w = np.exp(np.array(logw) - max(logw))
    return w @ np.array(mus) / w.sum()


def learning_curve(c, m, y, o):
    """Leave-one-out RMSE vs the number n of training buffers: each measured buffer is held out in turn and
    predicted from every subset of size n of the others (all subsets, no sampling). {n: RMSE}, n = 0: model alone."""
    names = list(c.index)
    idx = np.array([names.index(b) for b in y])
    yv = np.array(list(y.values()))
    K = kernels(c, m, o["off"], o["tau"])
    sq = {n: [] for n in range(len(idx))}
    for i in range(len(idx)):
        rest = [j for j in range(len(idx)) if j != i]
        sq[0].append((m[idx[i]] - yv[i]) ** 2)
        for n in range(1, len(idx)):
            for s in combinations(rest, n):
                tr = idx[list(s)]
                pred = m[idx[i]] + delta_mean(K, tr, yv[list(s)] - m[tr], o["noise"], idx[i])[0]
                sq[n].append((pred - yv[i]) ** 2)
    return {n: float(np.sqrt(np.mean(v))) for n, v in sq.items()}


def learning_curve_plot(k, cv):
    """LOO RMSE vs training-set size for objective k (one figure); dashed = model alone (n = 0)."""
    u = OBJ[k]["unit"]
    fig, ax = subplots()
    n = np.array([i for i in cv if i > 0])
    ax.plot(n, u * np.array([cv[i] for i in n]), "-o", color=COLORS[0], ms=3.5, lw=0.8, mec="black", mew=0.3,
            label=SRC["structure"]["after"], zorder=3)
    ax.axhline(u * cv[0], color="0.5", ls="--", lw=0.8, zorder=1, label=SRC["structure"]["before"])
    sym, unit = OBJ[k]["sym"]
    lo, hi = u * min(cv.values()), u * max(cv.values())
    span = hi - lo
    ax.set(xlabel="Number of training buffers", ylabel=f"LOO RMSE {unit}", xticks=n,
           ylim=(lo - 0.1 * span, hi + 0.55 * span))               # band above the data: legend
    ax.legend(loc="upper right", title=sym, alignment="left", title_fontsize=6)
    fig.savefig(OUT / f"learning_curve_{k}.png")
    plt.close(fig)


def scatter_types(ax, d, q, types, zorder, **kw):
    """One scatter per buffer type (marker shape), common keyword arguments kw."""
    for t, mk in TYPE_MARKERS.items():
        m = types == t
        if m.any():
            ax.scatter(d[m], q[m], s=PARETO_S, marker=mk, edgecolor="black", lw=0.3, zorder=zorder,
                       **{a: (v[m] if isinstance(v, np.ndarray) else v) for a, v in kw.items()})


def pareto_limits(points):
    """Axis limits ((x0, x1), (y0, y1)) around [(d, q)] point sets; a band above the data is left for the legend."""
    d, q = np.concatenate([p[0] for p in points]), np.concatenate([p[1] for p in points])
    return ((d.min() - 0.05 * np.ptp(d), d.max() + 0.05 * np.ptp(d)), (q.min() - 0.04 * np.ptp(q), q.max() + 0.4 * np.ptp(q)))


def pareto_plot(path, layers, meas, meas_types, p_dom=None, names=(), lim=None):
    """Q vs D (D in plotting units) of the candidates and the measured buffers (red, labelled), common style.
    layers: [(d, q, types, colour, legend label)]; colour None -> coloured by p_dom (colour bar). Two layers are
    joined by grey lines (same buffer, first -> second). Labelled: the 3 candidates of highest p_dom (>= 0.01).
    lim: ((x0, x1), (y0, y1)) shared between plots (pareto_limits); None -> from this plot's own data."""
    fig, ax = subplots()
    if len(layers) == 2:
        (d0, q0, *_), (d1, q1, *_) = layers
        ax.add_collection(LineCollection(list(np.stack([np.c_[d0, q0], np.c_[d1, q1]], 1)), colors="0.6", lw=0.3, zorder=1))
    for z, (d, q, types, color, _) in enumerate(layers):
        if color is None:
            assert p_dom is not None, "p_dom is required for a layer without a colour"
            norm = Normalize(0, max(p_dom.max(), 1e-3))
            scatter_types(ax, d, q, types, 2 + z, c=p_dom, cmap=CMAP, norm=norm)
            colorbar(ax, plt.cm.ScalarMappable(norm=norm, cmap=CMAP), "P$_\\mathrm{dom}$")
        else:
            scatter_types(ax, d, q, types, 2 + z, color=color)
    u = OBJ["D"]["unit"]
    md, mq = np.array([u * meas["D"][b] for b in meas["Q"]]), np.array(list(meas["Q"].values()))
    scatter_types(ax, md, mq, meas_types, 5, color="tab:red")
    d, q = layers[-1][0], layers[-1][1]
    texts = [ax.text(xi, yi, n, fontsize=4, color="tab:red") for n, xi, yi in zip(meas["Q"], md, mq)]
    if p_dom is not None:
        texts += [ax.text(d[i], q[i], names[i], fontsize=4) for i in np.argsort(-p_dom)[:3] if p_dom[i] >= 0.01]
    lim = lim or pareto_limits([(l[0], l[1]) for l in layers] + [(md, mq)])
    ax.set(xlim=lim[0], ylim=lim[1])

    def dot(color, label):
        return Line2D([], [], marker="o", ls="", markersize=3, markerfacecolor=color, markeredgecolor="black",
                      markeredgewidth=0.3, label=label)
    handles = type_handles(layers[-1][2]) + [dot("tab:red", "Measured")]
    series = [dot("lightgray" if c is None else c, lab) for *_, c, lab in layers if lab]
    leg = ax.legend(handles=handles, loc="upper center", ncol=4 if series else 3, handlelength=1, handletextpad=0.4,
                    columnspacing=0.6, fontsize=5)
    objects = [leg]
    if series:                                                 # series legend: one row below the type legend
        ax.add_artist(leg)
        objects.append(ax.legend(handles=series, loc="upper center", bbox_to_anchor=(0.5, 0.855), ncol=len(series),
                                 handlelength=1, handletextpad=0.4, columnspacing=0.6, fontsize=5))
    fig.canvas.draw()
    adjust_text(texts, x=np.r_[np.concatenate([l[0] for l in layers]), md],
                y=np.r_[np.concatenate([l[1] for l in layers]), mq], objects=objects, ax=ax, expand=(1.5, 1.9),
                arrowprops={"arrowstyle": "-", "color": "0.5", "lw": 0.3})
    ax.set(xlabel=OBJ["D"]["label"], ylabel=OBJ["Q"]["label"])
    fig.savefig(OUT / path)
    plt.close(fig)


def analyse(c, meas, rng):
    """Model values, corrected samples and Pareto probabilities for the candidate table c (load_candidates)."""
    n_ml = len(pd.read_csv(DATABASE_CSV))                     # the 145 buffers of the ML part = the candidates
    is_ml = np.arange(len(c)) < n_ml
    names = list(c.index)
    d_model = [(PH_SET - heat(SimpleNamespace(pka=r["pKa_used"], enthalpy=r["dH_used"], heat_capacity=r["dCp_used"],
                                              za=r["za"]), PH_SET)) / (T2 - T1)
               for r in tqdm(c.to_dict("records"), desc="delta/D model", leave=False)]
    model = {"Q": c.Q_abs.to_numpy(), "D": np.array(d_model)}
    f = {k: corrected_samples(c, model[k], meas[k], OBJ[k], rng) for k in tqdm(OBJ, desc="delta/sampling", leave=False)}
    mu = {k: f[k].mean(0) for k in OBJ}
    idx = [names.index(b) for b in meas["Q"]]
    at = {k: [names.index(b) for b in meas[k]] for k in OBJ}

    # Pareto front of the measured buffers and what the untested ones can add
    mq, md = np.array(list(meas["Q"].values())), np.array([meas["D"][b] for b in meas["Q"]])
    front = [b for i, b in enumerate(meas["Q"]) if not np.any((mq >= mq[i]) & (md >= md[i]) & ((mq > mq[i]) | (md > md[i])))]
    fq, fd = np.array([meas["Q"][b] for b in front]), np.array([meas["D"][b] for b in front])
    pool = [i for i in np.flatnonzero(is_ml) if i not in idx]
    sq, sd = f["Q"][:, pool, None], f["D"][:, pool, None]
    better_q, better_d = sq > fq + OBJ["Q"]["noise"], sd > fd + OBJ["D"]["noise"]
    extends = np.all(better_q | better_d, -1)                 # (samples, pool)
    dominates = np.any(better_q & better_d, -1)

    out = c[["za", "pKa_used", "dH_used", "dCp_used"]].assign(
        Q_model=model["Q"], Q_corrected=mu["Q"], Q_lo90=np.percentile(f["Q"], 5, 0), Q_hi90=np.percentile(f["Q"], 95, 0),
        Q_measured=c.index.map(meas["Q"]), D_model=model["D"], D_corrected=mu["D"],
        D_lo90=np.percentile(f["D"], 5, 0), D_hi90=np.percentile(f["D"], 95, 0), D_measured=c.index.map(meas["D"]),
        P_extends_front=np.nan, P_dominates_front=np.nan, on_front=c.index.isin(front), candidate=is_ml)
    out.iloc[pool, out.columns.get_loc("P_extends_front")] = extends.mean(0)
    out.iloc[pool, out.columns.get_loc("P_dominates_front")] = dominates.mean(0)
    rmse = {k: tuple(np.sqrt(np.mean((v[at[k]] - np.array(list(meas[k].values()))) ** 2)) for v in (model[k], mu[k]))
            for k in OBJ}
    types = np.array([buffer_type(Chem.MolFromSmiles(s), n) for n, s in c.smiles.items()])
    return SimpleNamespace(c=c, names=names, is_ml=is_ml, model=model, mu=mu, at=at, idx=idx, front=front, pool=pool,
                           out=out, types=types, rmse=rmse, p_miss=extends.any(1).mean(), p_dom=dominates.any(1).mean(),
                           p_dom_front={b: (better_q[..., j] & better_d[..., j]).any(1).mean() for j, b in enumerate(front)})


def report(src, a):
    top = a.out.iloc[a.pool].sort_values("P_dominates_front", ascending=False).head(5)
    tqdm.write(f"delta learning [{src}]: measured front {', '.join(a.front)}; P(some of the {len(a.pool)} untested "
               f"buffers extends it) = {a.p_miss:.2f}")
    tqdm.write(f"  P(some untested buffer beats a front member in both Q and D) = {a.p_dom:.2f} ("
               + ", ".join(f"{b} {p:.2f}" for b, p in a.p_dom_front.items()) + ")")
    tqdm.write(f"  fit RMSE model -> corrected: Q {a.rmse['Q'][0]:.4f} -> {a.rmse['Q'][1]:.4f}, "
               f"D {a.rmse['D'][0]:.5f} -> {a.rmse['D'][1]:.5f}")
    tqdm.write("  most likely to dominate: " + ", ".join(f"{n} {p:.3f}" for n, p in top.P_dominates_front.items()))


def compute():
    """Everything the figures need (the slow part): measured data, both analyses, parity and learning-curve data."""
    rng = np.random.default_rng(0)
    meas = {"Q": equilibrium_capacity(), "D": measured_neg_dphdt()}
    res = {src: analyse(load_candidates(extra=list(meas["Q"]), source=src), meas, rng) for src in SRC}
    st = res["structure"]
    parity, curves = {}, {}
    for k, o in OBJ.items():                                  # structure source only
        y, m = np.array(list(meas[k].values())), st.model[k]
        idx = np.array(st.at[k])
        test = np.isin(list(meas[k]), PARITY_LOO)
        K = kernels(st.c, m, o["off"], o["tau"])
        pred = m[idx] + delta_mean(K, idx[~test], y[~test] - m[idx[~test]], o["noise"], idx)
        parity[k] = (y, m[idx], pred, test, list(meas[k]))
        curves[k] = learning_curve(st.c, m, meas[k], o)
    return {"meas": meas, "res": res, "parity": parity, "curves": curves}


def load_or_compute(recompute=False):
    """compute() cached in OUT/cache.pkl; recomputed if asked, or if an input file is newer than the cache.
    The cache does not notice code changes: use recompute=True (main.py --recompute) after changing the analysis."""
    path = OUT / CACHE
    inputs = [DATABASE_CSV, VENDOR_CSV, EXPERIMENTS_XLSX]
    if path.exists() and not recompute and all(f.stat().st_mtime < path.stat().st_mtime for f in inputs):
        with open(path, "rb") as fh:
            return pickle.load(fh)
    data = compute()
    with open(path, "wb") as fh:
        pickle.dump(data, fh)
    return data


def plot(data):
    """All figures and tables of results/delta_learning from the data of compute() (fast)."""
    meas, res, st, lit = data["meas"], data["res"], data["res"]["structure"], data["res"]["literature"]
    for src, a in res.items():
        a.out.rename_axis("name").sort_values("P_dominates_front", ascending=False).to_csv(
            OUT / SRC[src]["csv"], float_format="%.4g")
        report(src, a)
    for k, o in OBJ.items():
        y, model, pred, test, names = data["parity"][k]
        parity_plot(k, y, model, pred, test, names)
        cv = data["curves"][k]
        learning_curve_plot(k, cv)
        u = o["unit"]
        tqdm.write(f"  [structure] {k}: LOO RMSE n = 0..{len(cv) - 1}: " + " ".join(f"{u * v:.3f}" for v in cv.values())
                   + f"; {', '.join(PARITY_LOO)} held out: measured {u * y[test]}, ML {u * model[test]}, "
                   f"ML + dL {u * pred[test]} (x{u})")

    # Pareto plots: literature -> the 145; structure -> the 145 + the measured buffers outside them.
    # The "before" plots share their axis limits, so do the "after" plots.
    u = OBJ["D"]["unit"]
    sel = {"literature": np.flatnonzero(lit.is_ml), "structure": np.arange(len(st.names))}
    pts = {(src, w): (u * getattr(a, w)["D"][sel[src]], getattr(a, w)["Q"][sel[src]], a.types[sel[src]])
           for src, a in res.items() for w in ("model", "mu")}
    mtypes = lit.types[lit.idx]
    md, mq = np.array([u * meas["D"][b] for b in meas["Q"]]), np.array(list(meas["Q"].values()))
    lim = {w: pareto_limits([pts[src, w][:2] for src in SRC] + [(md, mq)]) for w in ("model", "mu")}
    for src, a in res.items():
        p_dom = a.out.P_dominates_front.fillna(0).to_numpy()[sel[src]]
        names = [a.names[i] for i in sel[src]]
        pareto_plot(f"pareto_{SRC[src]['tag']}_before.png", [(*pts[src, "model"], "lightgray", None)], meas, mtypes,
                    lim=lim["model"])
        pareto_plot(f"pareto_{SRC[src]['tag']}_after.png", [(*pts[src, "mu"], None, None)], meas, mtypes,
                    p_dom=p_dom, names=names, lim=lim["mu"])
    pareto_plot("pareto_ml_before_after.png", [(*pts["structure", "model"], "lightgray", SRC["structure"]["before"]),
                                               (*pts["structure", "mu"], COLORS[0], SRC["structure"]["after"])],
                meas, mtypes)
    n = len(sel["literature"])                                 # the 145, same order in both tables
    pareto_plot("pareto_ml_vs_lit.png", [(*(v[:n] for v in pts["literature", "mu"]), COLORS[2], "Corrected (lit.)"),
                                         (*(v[:n] for v in pts["structure", "mu"]), COLORS[0], "Corrected (ML)")],
                meas, mtypes)


def run(recompute=False):
    OUT.mkdir(parents=True, exist_ok=True)
    plot(load_or_compute(recompute))
