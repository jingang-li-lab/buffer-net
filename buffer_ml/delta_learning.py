"""Delta learning with two objectives (absorption and regeneration): correct two equilibrium models with all
measurements at once and ask whether an untested buffer can improve the Pareto front of the measured ones.

Objectives (mol/L and K^-1; both larger = better):
  Q  equilibrium CO2 uptake at 25 C / 5 % CO2 of 0.2 M K2CO3 + 0.6 M buffer. Measured: the plateau of each capacity
     curve (xlsx "Capture capacity"), from a Weibull fit q(t) = q_inf (1 - exp(-(t/tau)^n)), so that slow buffers
     (AMP, BTP) are not counted short. Model: equilibrium.CT, rich-end carbon - 0.2 M (Q_abs of load_candidates).
  D  |dpH/dT| of the solution: drives the temperature-swing regeneration. Measured: xlsx "|dpHdT|".
     Model: simulation.heat (pH 7.7 at 25 C, closed, heated to 60 C, B-dot activities).
  Q at 25 C depends on pKa only, D on dH and on how much the buffer controls the pH: two different properties.
Each objective: measured = model + delta + eps, delta = a + b (model - mean) + g(x), integrated over a, b,
  g ~ GP on 4 physical features (the objective's own model value, charge type za, hindered amine, carbamate-forming
  amine), (tau, l) averaged with marginal-likelihood weights. Q and D are corrected independently.
Candidates = exactly the 145 buffers of the ML part (data/buffer_database.csv, literature pKa / dH); measured buffers
  outside it (BTP) are data only.
Pareto (scheme C): the measured front = measured buffers not beaten in both objectives by another measured one.
  From joint posterior samples ("possible worlds"):
  P_miss       = P(some untested buffer extends the front: for every front member it is better by > EPS in Q or D)
  P_dominates  = P(some untested buffer beats a front member by > EPS in both Q and D)
  The first counts trade-offs (e.g. more uptake, less regeneration), the second only clear improvements.
Output (results/delta_learning/): parity.png (measured vs model and corrected, both objectives),
  pareto.png (corrected Q vs D of the 145 candidates and the measured buffers), predictions.csv.
"""
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
from adjustText import adjust_text
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from rdkit import Chem
from scipy.optimize import curve_fit
from tqdm import tqdm

from .candidates import load_candidates, xlsx_table
from .config import DATABASE_CSV, EXPERIMENTS_XLSX, RESULTS
from .plots import CMAP, COLORS, TYPE_MARKERS, buffer_type, colorbar, subplots, type_handles
from .simulation import PH_SET, T1, T2, heat

OUT = RESULTS / "delta_learning"
# per objective: measurement noise (placeholder until replicates exist) = EPS, prior SD of the offset, GP amplitudes
OBJ = {"Q": {"noise": 0.03, "off": 0.1, "tau": [0.03, 0.06, 0.12, 0.24], "label": "CO$_2$ uptake (mol L$^{-1}$)", "unit": 1,
             "sym": ("$Q$", "(mol L$^{-1}$)")},
       "D": {"noise": 0.001, "off": 0.005, "tau": [0.001, 0.002, 0.004, 0.008], "label": "|dpH/d$T$| (10$^{-2}$ K$^{-1}$)", "unit": 100,
             "sym": ("|dpH/d$T$|", "(10$^{-2}$ K$^{-1}$)")}}
LS = [0.5, 1.0, 2.0]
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


def parity_plot(meas, model, pred):
    """Measured vs model alone and vs corrected (fit on all data), one panel per objective."""
    fig, axes = subplots(1, 2)
    for ax, k in zip(axes, OBJ):
        u = OBJ[k]["unit"]                     # plotting unit
        x, b, p = u * np.array(list(meas[k].values())), u * model[k], u * pred[k]
        def rmse(a, x=x):
            return np.sqrt(np.mean((a - x) ** 2))
        lim = [min(x.min(), b.min(), p.min()), max(x.max(), b.max(), p.max())]
        lim = [lim[0] - 0.06 * (lim[1] - lim[0]), lim[1] + 0.06 * (lim[1] - lim[0])]
        ax.plot(lim, lim, "k--", lw=0.6, zorder=0)
        ax.vlines(x, b, p, color="0.7", lw=0.5, zorder=1)
        ax.scatter(x, b, s=12, facecolor="white", edgecolor="0.5", lw=0.5, zorder=2, label=f"Model ({rmse(b):.2g})")
        ax.scatter(x, p, s=12, color=COLORS[0], edgecolor="black", lw=0.3, zorder=3,
                   label=f"Corrected ({rmse(p):.2g})")
        sym, unit = OBJ[k]["sym"]
        ax.set(xlim=lim, ylim=lim, xlabel=f"{sym}$_\\mathrm{{meas}}$ {unit}", ylabel=f"{sym}$_\\mathrm{{pred}}$ {unit}")
        ax.legend(loc="lower right", title="RMSE", alignment="left", title_fontsize=6)
    fig.savefig(OUT / "parity.png")
    plt.close(fig)


def pareto_plot(names, types, q, d, p_dom, meas_q, meas_d, meas_types, p_miss, p_dom_any):
    """Corrected Q vs D of the candidates (marker = buffer type, colour = P(beats a front member in both)),
    measured buffers (red)."""
    fig, ax = subplots()
    d, meas_d = OBJ["D"]["unit"] * d, {b: OBJ["D"]["unit"] * v for b, v in meas_d.items()}
    norm = Normalize(0, max(p_dom.max(), 1e-3))
    for t, mk in TYPE_MARKERS.items():
        m = types == t
        if m.any():
            ax.scatter(d[m], q[m], s=12, c=p_dom[m], cmap=CMAP, norm=norm, marker=mk, edgecolor="black", lw=0.3,
                       zorder=2)
    colorbar(ax, plt.cm.ScalarMappable(norm=norm, cmap=CMAP), "P$_\\mathrm{dom}$")
    md, mq = np.array([meas_d[b] for b in meas_q]), np.array(list(meas_q.values()))
    for t, mk in TYPE_MARKERS.items():
        m = meas_types == t
        if m.any():
            ax.scatter(md[m], mq[m], s=16, marker=mk, color="tab:red", edgecolor="black", lw=0.3, zorder=4)
    texts = [ax.text(xi, yi, n, fontsize=4, color="tab:red") for n, xi, yi in zip(meas_q, md, mq)]
    texts += [ax.text(d[i], q[i], names[i], fontsize=4) for i in np.argsort(-p_dom)[:3] if p_dom[i] >= 0.01]
    ax.set(xlim=(d.min() - 0.1, d.max() + 0.1), ylim=(q.min() - 0.04, q.max() + 0.25))  # band above the data: legend
    handles = type_handles(types) + [Line2D([], [], marker="o", ls="", markersize=3.5, markerfacecolor="tab:red",
                                            markeredgecolor="black", markeredgewidth=0.3, label="Measured")]
    leg = ax.legend(handles=handles, loc="upper center", ncol=3, handlelength=1, handletextpad=0.4, fontsize=5)
    note = ax.text(0.97, 0.04, f"P$_\\mathrm{{ext}}$ = {p_miss:.2f}\nP$_\\mathrm{{dom}}$ = {p_dom_any:.2f}",
                   transform=ax.transAxes, ha="right", va="bottom", fontsize=5)
    fig.canvas.draw()
    adjust_text(texts, x=np.r_[d, md], y=np.r_[q, mq], objects=[leg, note], ax=ax, expand=(1.3, 1.6),
                arrowprops={"arrowstyle": "-", "color": "0.5", "lw": 0.3})
    ax.set(xlabel=OBJ["D"]["label"], ylabel=OBJ["Q"]["label"])
    fig.savefig(OUT / "pareto.png")
    plt.close(fig)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    meas = {"Q": equilibrium_capacity(), "D": xlsx_table("|dpHdT|", "|dpH/dT|")}
    n_ml = len(pd.read_csv(DATABASE_CSV))                     # the 145 buffers of the ML part = the candidates
    c = load_candidates(extra=list(meas["Q"]))                # the 145, then measured buffers outside it (BTP)
    is_ml = np.arange(len(c)) < n_ml
    names = list(c.index)
    d_model = [(PH_SET - heat(SimpleNamespace(pka=r["pKa_used"], enthalpy=r["dH_used"], heat_capacity=r["dCp"], za=r["za"]),
                              PH_SET)) / (T2 - T1) for r in tqdm(c.to_dict("records"), desc="delta/D model", leave=False)]
    model = {"Q": c.Q_abs.to_numpy(), "D": np.array(d_model)}
    f = {k: corrected_samples(c, model[k], meas[k], OBJ[k], rng) for k in tqdm(OBJ, desc="delta/sampling", leave=False)}
    mu = {k: f[k].mean(0) for k in OBJ}
    idx = [names.index(b) for b in meas["Q"]]
    at = {k: [names.index(b) for b in meas[k]] for k in OBJ}
    parity_plot(meas, {k: model[k][at[k]] for k in OBJ}, {k: mu[k][at[k]] for k in OBJ})

    # Pareto front of the measured buffers and what the untested ones can add
    mq, md = np.array(list(meas["Q"].values())), np.array([meas["D"][b] for b in meas["Q"]])
    front = [b for i, b in enumerate(meas["Q"]) if not np.any((mq >= mq[i]) & (md >= md[i]) & ((mq > mq[i]) | (md > md[i])))]
    fq, fd = np.array([meas["Q"][b] for b in front]), np.array([meas["D"][b] for b in front])
    pool = [i for i in np.flatnonzero(is_ml) if i not in idx]
    sq, sd = f["Q"][:, pool, None], f["D"][:, pool, None]
    better_q, better_d = sq > fq + OBJ["Q"]["noise"], sd > fd + OBJ["D"]["noise"]
    extends = np.all(better_q | better_d, -1)                 # (samples, pool)
    dominates = np.any(better_q & better_d, -1)
    p_miss, p_dom_any = extends.any(1).mean(), dominates.any(1).mean()

    out = c[["pKa_used", "dH_used"]].assign(
        Q_model=model["Q"], Q_corrected=mu["Q"], Q_lo90=np.percentile(f["Q"], 5, 0), Q_hi90=np.percentile(f["Q"], 95, 0),
        Q_measured=c.index.map(meas["Q"]), D_model=model["D"], D_corrected=mu["D"],
        D_lo90=np.percentile(f["D"], 5, 0), D_hi90=np.percentile(f["D"], 95, 0), D_measured=c.index.map(meas["D"]),
        P_extends_front=np.nan, P_dominates_front=np.nan, on_front=c.index.isin(front), candidate=is_ml)
    out.iloc[pool, out.columns.get_loc("P_extends_front")] = extends.mean(0)
    out.iloc[pool, out.columns.get_loc("P_dominates_front")] = dominates.mean(0)
    out.rename_axis("name").sort_values("P_dominates_front", ascending=False).to_csv(OUT / "predictions.csv", float_format="%.4g")
    ml = np.flatnonzero(is_ml)
    types = np.array([buffer_type(Chem.MolFromSmiles(s), n) for n, s in c.smiles.items()])
    pareto_plot([names[i] for i in ml], types[ml], mu["Q"][ml], mu["D"][ml],
                out.P_dominates_front.fillna(0).to_numpy()[ml], meas["Q"], meas["D"], types[idx], p_miss, p_dom_any)

    rmse = {k: tuple(np.sqrt(np.mean((v[at[k]] - np.array(list(meas[k].values()))) ** 2)) for v in (model[k], mu[k]))
            for k in OBJ}
    top = out.iloc[pool].sort_values("P_dominates_front", ascending=False).head(5)
    tqdm.write(f"delta learning: measured front {', '.join(front)}; P(some of the {len(pool)} untested buffers extends it) "
               f"= {p_miss:.2f}")
    tqdm.write(f"  P(some untested buffer beats a front member in both Q and D) = {p_dom_any:.2f} ("
               + ", ".join(f"{b} {(better_q[..., j] & better_d[..., j]).any(1).mean():.2f}" for j, b in enumerate(front)) + ")")
    tqdm.write(f"  fit RMSE model -> corrected: Q {rmse['Q'][0]:.4f} -> {rmse['Q'][1]:.4f}, "
               f"D {rmse['D'][0]:.5f} -> {rmse['D'][1]:.5f}")
    tqdm.write("  most likely to dominate: " + ", ".join(f"{n} {p:.3f}" for n, p in top.P_dominates_front.items()))
