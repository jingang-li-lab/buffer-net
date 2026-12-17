"""Simulated -dpH/dT of 0.2 M K2CO3 + 0.6 M buffer, following the measurement protocol of the
manuscript (Fig. 3c): the solution is brought to pH 7.7 at 25 C with HCl (or KOH) to mimic the
CO2-loaded state, then heated in a closed vessel to 60 C;  -dpH/dT = (pH25 - pH60) / 35 K, signed (positive = pH
falls on heating), never an absolute value.

Differences from the SI Note 1 model (HA <-> A- + H+ for every buffer, Davies, fixed composition):
  * buffer charge type from the structure: acid-form charge = +1 if the ionizing atom is N, 0 if it is
    an O-H, minus one for every other acidic O-H (COOH/SO3H/PO3H; tabulated pKa is the last one);
    amines BH+/B, amino acids/Good's buffers +-/-, carboxylic acids HA/A-, H2PO4-/HPO4 2-, ...
  * B-dot (Truesdell-Jones / Helgeson 1969) activity model, A and B from the T-dependent dielectric
    constant (Malmberg-Maryott 1956) and density (Thiesen) of water, B-dot = 0.041 (as in PHREEQC)
  * carbonate constants Plummer & Busenberg (1982), Kw from phreeqc.dat
  * buffer pKa(T) by Clarke-Glew from literature pKa, dH, dCp at 25 C (missing dCp -> dcp_default: mean literature
    dCp of the database buffers of the same charge class)
  * closed system: total carbonate and the HCl/KOH added at 25 C are conserved on heating
Ignored: CO2 loss to the headspace, second ionizable amines, carbamate formation, volume change.
Validation with the recorded 25 C pH as starting point (no fitting): SI Table 1 (K2CO3 + buffer, "0.3-0.6 M":
0.3 M K2CO3 + 0.6 M buffer, the K2CO3 level that best reproduces the recorded initial pH; 0.2 M as sensitivity)
and SI Table 2 (K2CO3 + AMPD at stated concentrations).
Output: results/simulation/{simulated_dpHdT.csv, si_tables.csv, sim_vs_measured.png}
"""
from functools import cache, partial
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from adjustText import adjust_text
from rdkit import Chem
from scipy.stats import spearmanr
from tqdm import tqdm

from .config import DATABASE_CSV, EXPERIMENTS_XLSX, RESULTS
from .data import ionization_site
from .plots import COLORS, subplots
from .utils import root

C_CARB, C_BUF, PH_SET, T1, T2, BDOT, R = 0.2, 0.6, 7.7, 298.15, 333.15, 0.041, 8.314462618
SIZE = {"H": 9.0, "OH": 3.5, "carb": 4.5, "buf": 5.0}                 # ion size a (Angstrom)
ACID_OH = Chem.MolFromSmarts("[C,S,P](=O)[OX2H1]")
LOGKW = (-283.971, -0.05069842, 13323.0, 102.24447, -1119669.0)
LOGK1 = (-356.3094, -0.06091964, 21834.37, 126.8339, -1684915.0)
LOGK2 = (-107.8871, -0.03252849, 5151.79, 38.92561, -563713.9)
analytic = lambda a, T: a[0] + a[1] * T + a[2] / T + a[3] * np.log10(T) + a[4] / T ** 2
OUT = RESULTS / "simulation"
# SI Table 1: recorded pH at 25 C and 60 C (database buffers only; Bicine, Glycinamide, BTP lack thermodynamics)
SI_TABLE1 = {"Tris": (7.777, 7.056), "Gly-Gly": (7.612, 7.191), "ACES": (7.663, 7.323), "AMPSO": (7.551, 7.251),
             "AMPD": (7.772, 7.252), "Tricine": (7.709, 7.308), "TAPS": (7.688, 7.111), "AMP": (7.875, 7.566)}
# SI Table 2: (M K2CO3, M AMPD, pH 25 C, pH 60 C)
SI_TABLE2 = [(0.2, 0.2, 7.79, 7.376), (0.2, 0.4, 7.669, 7.209), (0.2, 0.6, 7.699, 7.097), (0.2, 1.0, 7.724, 7.085),
             (0.2, 1.4, 7.766, 7.137), (1, 1, 7.769, 7.461), (1, 2, 7.758, 7.282), (1, 3, 7.765, 7.181), (1, 7, 7.645, 7.015)]


def dh_params(T):
    t = T - 273.15
    eps = 87.740 - 0.40008 * t + 9.398e-4 * t ** 2 - 1.410e-6 * t ** 3
    rho = 1 - (t + 288.9414) / (508929.2 * (t + 68.12963)) * (t - 3.9863) ** 2
    return 1.82483e6 * np.sqrt(rho) / (eps * T) ** 1.5, 50.2916 * np.sqrt(rho) / (eps * T) ** 0.5


def logk_buf(b, T):
    """log10 Kb at T (Clarke-Glew); b.heat_capacity must be set (literature or dcp_default)."""
    return -b.pka + (b.enthalpy * 1e3 * (1 / T1 - 1 / T) + b.heat_capacity * (T1 / T - 1 + np.log(T / T1))) / (R * np.log(10))


def gamma(z, a, A, B, I):
    """B-dot activity coefficient of an ion of charge z and size a (neutral species: 1)."""
    return 1.0 if z == 0 else 10 ** (-A * z * z * np.sqrt(I) / (1 + B * a * np.sqrt(I)) + BDOT * I)


def charge(pH, T, b, s, c=C_CARB, cb=C_BUF):
    """Net charge (M) of the solution; s = HCl added (M), negative = KOH."""
    (A, B), za = dh_params(T), b.za
    kw, k1, k2 = (10 ** analytic(c, T) for c in (LOGKW, LOGK1, LOGK2))
    kb = 10 ** logk_buf(b, T)
    aH, I, k, cl = 10 ** -pH, 1.0, 2 * c + max(-s, 0), max(s, 0)
    h = oh = hco3 = co3 = acid = base = 0.0
    for _ in range(100):
        g = partial(gamma, A=A, B=B, I=I)
        h, oh = aH / g(1, SIZE["H"]), kw / (aH * g(-1, SIZE["OH"]))
        r1 = k1 / (aH * g(-1, SIZE["carb"]))
        r2 = k2 * g(-1, SIZE["carb"]) / (aH * g(-2, SIZE["carb"]))
        hco3 = c * r1 / (1 + r1 + r1 * r2); co3 = hco3 * r2
        acid = cb / (1 + kb * g(za, SIZE["buf"]) / (aH * g(za - 1, SIZE["buf"]))); base = cb - acid
        I_new = 0.5 * (k + cl + h + oh + hco3 + 4 * co3 + acid * za ** 2 + base * (za - 1) ** 2)
        if abs(I_new - I) < 1e-12: break
        I = I_new
    return k + h - oh - cl - hco3 - 2 * co3 + acid * za + base * (za - 1)


def heat(b, pH25, c=C_CARB, cb=C_BUF):
    """pH at 60 C of the closed solution brought to pH25 at 25 C."""
    s = root(lambda x: charge(pH25, T1, b, x, c, cb), -10, 10)
    return root(lambda p: charge(p, T2, b, s, c, cb), -1, 15)


def acid_charge(name, smi):
    mol = Chem.MolFromSmiles(smi)
    site, _ = ionization_site(name, mol)
    other_acids = {m[-1] for m in mol.GetSubstructMatches(ACID_OH)} - {site}
    return int(mol.GetAtomWithIdx(site).GetSymbol() == "N") - len(other_acids)


def dcp_class(za):
    """Charge class of the buffer acid for dCp: +1 cationic (BH+ -> B), 0 neutral (HA -> A-), -1 anionic (za <= -1)."""
    return int(np.clip(za, -1, 1))


@cache
def _database_dcp():
    """(dCp class, literature dCp) of the 145 database buffers, in database order."""
    db = pd.read_csv(DATABASE_CSV)
    return (np.array([dcp_class(acid_charge(n, s)) for n, s in zip(db.name, db.smiles)]),
            db.heat_capacity.to_numpy(float))


def dcp_default(za, rows=None):
    """dCp (J/(mol K)) of a buffer without a literature value: mean literature dCp of the database buffers of its
    charge class (dcp_class) among `rows` (database row indices, e.g. a training set; default all 145)."""
    cls, dcp = _database_dcp()
    m = cls == dcp_class(za)
    if rows is not None:
        m &= np.isin(np.arange(len(cls)), rows)
    return float(np.nanmean(dcp[m]))


def measured_neg_dphdt():
    """{buffer: measured -dpH/dT (K^-1)} = (pH 25 C - pH 60 C) / 35 K from the pH columns of xlsx sheet "|dpHdT|",
    signed. The sheet's own "|dpH/dT|" column is an absolute value; it is only checked against the magnitude."""
    xl = pd.read_excel(EXPERIMENTS_XLSX, sheet_name="|dpHdT|")
    xl = xl.set_axis(["name", "abs_recorded", "pH25", "pH60"], axis=1).dropna(subset=["pH25", "pH60"])
    neg = (xl.pH25 - xl.pH60) / (T2 - T1)
    assert np.allclose(neg.abs(), xl.abs_recorded, atol=1e-4), "|dpH/dT| column disagrees with the pH columns"
    return dict(zip(xl.name.str.strip(), neg))


def run():
    """Validate the -dpH/dT model against the measurements and SI tables; writes OUT/."""
    OUT.mkdir(parents=True, exist_ok=True)
    db = pd.read_csv(DATABASE_CSV)
    db["za"] = [acid_charge(n, s) for n, s in zip(db.name, db.smiles)]
    db["heat_capacity"] = [h if np.isfinite(h) else dcp_default(z) for h, z in zip(db.heat_capacity, db.za)]
    rows = []
    buffers = [SimpleNamespace(**r) for r in db.to_dict("records")]
    for b in tqdm(buffers, desc="simulation", leave=False):
        s = root(lambda x, b=b: charge(PH_SET, T1, b, x), -5, 5)
        pH0 = root(lambda p, b=b: charge(p, T1, b, 0.0), -1, 15)
        pH60 = heat(b, PH_SET)
        rows.append({"name": b.name, "acid_charge": b.za, "pH_initial": pH0, "HCl_M": s, "pH_60C": pH60,
                         "sim_neg_dpHdT": (PH_SET - pH60) / (T2 - T1), "db_neg_dpHdT": -b.dph_dt})
    df = pd.DataFrame(rows)
    df["measured"] = df.name.map(measured_neg_dphdt())
    df.to_csv(OUT / "simulated_dpHdT.csv", index=False)

    m = df.dropna(subset=["measured"])
    rho = {col: spearmanr(m[col], m.measured)[0] for col in ("sim_neg_dpHdT", "db_neg_dpHdT")}
    tqdm.write(f"simulation: Spearman vs measured -dpH/dT ({len(m)} buffers): simulation {rho['sim_neg_dpHdT']:+.2f}, "
               f"database {rho['db_neg_dpHdT']:+.2f}")

    B = {b.name: b for b in buffers}
    si = [{"table": 1, "name": n, "K2CO3": 0.3, "buf": C_BUF, "pH25": p25, "dpH_meas": p25 - p60, "dpH_sim": p25 - heat(B[n], p25, 0.3),
               "dpH_sim_02M": p25 - heat(B[n], p25, 0.2), "dpH_db": -B[n].dph_dt * (T2 - T1)} for n, (p25, p60) in SI_TABLE1.items()]
    si += [{"table": 2, "name": "AMPD", "K2CO3": c, "buf": cb, "pH25": p25, "dpH_meas": p25 - p60, "dpH_sim": p25 - heat(B["AMPD"], p25, c, cb)}
           for c, cb, p25, p60 in SI_TABLE2]
    si = pd.DataFrame(si); si.to_csv(OUT / "si_tables.csv", index=False)
    t1, t2 = si[si.table == 1], si[si.table == 2]

    fig, (ax, ax2) = subplots(1, 2)
    mx, my, mdb = 100 * m.measured, 100 * m.sim_neg_dpHdT, 100 * m.db_neg_dpHdT        # 10^-2 K^-1
    ax.scatter(mx, mdb, s=12, facecolors="white", edgecolors="0.5", lw=0.5, label="Database")
    ax.scatter(mx, my, s=12, color=COLORS[0], edgecolor="black", lw=0.3, label="Simulation")
    lim = [1.2, max(mx.max(), my.max(), mdb.max()) + 0.2]
    ax.plot(lim, lim, "k--", lw=0.6, zorder=0); ax.set(xlim=lim, ylim=lim)
    ax.set(xlabel="$-$dpH/d$T_\\mathrm{meas}$ (10$^{-2}$ K$^{-1}$)", ylabel="$-$dpH/d$T_\\mathrm{calc}$ (10$^{-2}$ K$^{-1}$)")
    ax.legend(loc="lower right")
    adjust_text([ax.text(x, y, n, fontsize=4) for n, x, y in zip(m["name"], mx, my)], x=np.r_[mx, mx], y=np.r_[my, mdb],
                ax=ax, arrowprops={"arrowstyle": "-", "color": "0.5", "lw": 0.3})
    ax2.scatter(t1.dpH_meas, t1.dpH_db, s=12, facecolors="white", edgecolors="0.5", lw=0.5, label="Database")
    ax2.scatter(t1.dpH_meas, t1.dpH_sim, s=12, color=COLORS[0], edgecolor="black", lw=0.3, label="Simulation")
    ax2.scatter(t2.dpH_meas, t2.dpH_sim, s=12, marker="s", color=COLORS[1], edgecolor="black", lw=0.3,
                label="Simulation, AMPD")
    lim2 = [0.2, max(si[["dpH_meas", "dpH_sim"]].max().max(), t1.dpH_db.max()) + 0.05]
    ax2.plot(lim2, lim2, "k--", lw=0.6, zorder=0); ax2.set(xlim=lim2, ylim=lim2)
    ax2.set(xlabel="ΔpH$_\\mathrm{meas}$ (25→60 °C)", ylabel="ΔpH$_\\mathrm{calc}$ (25→60 °C)")
    ax2.legend(loc="lower right")
    adjust_text([ax2.text(x, y, n, fontsize=4) for n, x, y in zip(t1["name"], t1.dpH_meas, t1.dpH_sim)],
                x=np.r_[t1.dpH_meas, t1.dpH_meas, t2.dpH_meas], y=np.r_[t1.dpH_sim, t1.dpH_db, t2.dpH_sim], ax=ax2,
                arrowprops={"arrowstyle": "-", "color": "0.5", "lw": 0.3})
    fig.savefig(OUT / "sim_vs_measured.png")
    plt.close(fig)
