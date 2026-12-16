"""Candidate table for delta_learning.py.

Rows: the 145 buffers of the ML part (data/buffer_database.csv, in that order), then measured buffers that are not
in it (taken from data/vendor_buffers.csv, e.g. BTP). Two sources of pKa / dH / dCp:
  literature  literature values where they exist; missing pKa or dH from XGBoost (ml.py hyper-parameters, bootstrap
              ensemble trained on the 145); missing dCp: mean of the 145 of the same charge class (dcp_default).
  structure   structure only, no literature value of the buffer itself: XGBoost (ml.py model, joint pKa / dH) out of
              fold (N_FOLDS-fold CV) for the 145, the model fitted on all 145 for the other buffers; dCp = mean of the
              training buffers (same folds) of the same charge class.
Adds the charge type za (simulation.acid_charge), amine descriptors and the equilibrium absorption
Q_abs = C_T(25 C, 5 % CO2) - 0.2 M from equilibrium.CT.
"""
import numpy as np
import openpyxl
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.model_selection import KFold
from tqdm import tqdm
from xgboost import XGBRegressor

from .config import DATABASE_CSV, EXPERIMENTS_XLSX, SEED, VENDOR_CSV
from .data import PARAMS, buffer_dataset
from .equilibrium import CT, P_ABS, T_ABS
from .simulation import acid_charge, dcp_default

C_K2CO3 = 0.2                 # M; carbon of the fresh solution
N_BOOT = 20                   # bootstrap fits of the ML ensemble
N_FOLDS = 10                  # structure source: out-of-fold predictions of the 145
LIT_SOURCES = {"Goldberg2002", "literature", "vendor"}      # vendor_buffers.csv pKa_source values taken as literature
AMINE_SMARTS = {"n_primary_amine": "[NX3;H2;!$(NC=[O,N,S]);!$(N-a)][CX4]",
                "n_secondary_amine": "[NX3;H1;!$(NC=[O,N,S]);!$(N-a)]([CX4])[CX4]",
                "n_tertiary_amine": "[NX3;H0;!$(NC=[O,N,S]);!$(N-a)]([CX4])([CX4])[CX4]"}


def xlsx_table(sheet, header):
    """Two-column table of a sheet -> {buffer: value}; `header` is the start of the value column's title."""
    rows = list(openpyxl.load_workbook(EXPERIMENTS_XLSX, data_only=True, read_only=True)[sheet].iter_rows(values_only=True))
    for r, row in enumerate(rows):
        for col, v in enumerate(row):
            if isinstance(v, str) and v.startswith(header):
                out = {}
                for nxt in rows[r + 1:]:
                    name, value = nxt[col - 1], nxt[col]
                    if not isinstance(name, str) or not isinstance(value, (int, float)):
                        break
                    out[name.strip()] = float(value)
                return out
    raise ValueError(f"No '{header}' table in sheet {sheet}")


def fingerprints(smiles):
    """Morgan count fingerprint (ml.py settings: radius 2, substructures in >= 5 of the 145) of any SMILES."""
    X, *_ = buffer_dataset(radius=2, fingerprint="sparse", min_count=5)
    fids = list(X.attrs["fp_ids"].values())
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2)
    return np.array([[gen.GetSparseCountFingerprint(Chem.MolFromSmiles(s)).GetNonzeroElements().get(f, 0) for f in fids]
                     for s in smiles], float)


def ml_predictions(smiles):
    """XGBoost (MLnew.py settings) on the 145 literature buffers -> {"pka" | "enthalpy": (mean, bootstrap SD)}."""
    X, *_ = buffer_dataset(radius=2, fingerprint="sparse", min_count=5)
    Xn = fingerprints(smiles)
    rng = np.random.default_rng(0)
    out = {}
    for t in ("pka", "enthalpy"):
        y = np.array(PARAMS[t])
        boots = []
        for b in tqdm(range(N_BOOT), desc=f"bootstrap {t}", leave=False):
            i = rng.integers(0, len(X), len(X))
            boots.append(XGBRegressor(n_estimators=100, max_depth=7, learning_rate=0.1, reg_lambda=10.0,
                                      random_state=b).fit(X.values[i], y[i]).predict(Xn))
        out[t] = (np.mean(boots, 0), np.std(boots, 0))
    return out


def structure_predictions(smiles, za, n_db):
    """(pKa, dH, dCp) from structure alone; rows < n_db are the 145 database buffers (in order): out of fold,
    the rest: fitted on all 145. pKa, dH: XGBoost as in ml.fit_model; dCp: training-set mean of the charge class (za)."""
    X = fingerprints(smiles)
    Y = np.column_stack([PARAMS["pka"], PARAMS["enthalpy"]])

    def fit(i):
        return XGBRegressor(n_estimators=100, random_state=42, max_depth=7, learning_rate=0.1,
                            reg_lambda=10.0).fit(X[i], Y[i])
    za = np.asarray(za)
    P = np.empty((len(X), 3))
    folds = list(KFold(N_FOLDS, shuffle=True, random_state=SEED).split(Y))
    if len(X) > n_db:
        folds.append((np.arange(n_db), np.arange(n_db, len(X))))
    for tr, te in tqdm(folds, desc="structure CV", leave=False):
        P[te, :2] = fit(tr).predict(X[te])
        P[te, 2] = [dcp_default(z, tr) for z in za[te]]
    return P


def load_candidates(extra=(), source="literature"):
    """The 145 database buffers, then the buffers of `extra` that are not in the database (data only).
    source: "literature" or "structure" (see the module docstring)."""
    db = pd.read_csv(DATABASE_CSV).rename(columns={"pka": "pKa", "enthalpy": "dH", "heat_capacity": "dCp"})
    v = pd.read_csv(VENDOR_CSV).drop_duplicates("name").set_index("name")
    new = v.loc[[n for n in dict.fromkeys(extra) if n not in set(db.name)]]
    new = pd.DataFrame({"name": new.index, "smiles": new.smiles, "pKa": new.pKa.where(new.pKa_source.isin(LIT_SOURCES)),
                            "dH": new.dH_kJmol, "dCp": new.dCp_JKmol})
    c = pd.concat([db[["name", "smiles", "pKa", "dH", "dCp"]], new]).set_index("name")
    c["pKa_src"] = np.where(c.pKa.notna(), "literature", "ML")
    c["dH_src"] = np.where(c.dH.notna(), "literature", "ML")
    c["pKa_used"], c["dH_used"] = c.pKa.astype(float), c.dH.astype(float)
    missing = c.pKa.isna() | c.dH.isna()
    c["za"] = [acid_charge(n, s) for n, s in zip(c.index, c.smiles)]
    c["dCp_used"] = [h if np.isfinite(h) else dcp_default(z) for h, z in zip(c.dCp.astype(float), c.za)]
    if source == "structure":
        P = structure_predictions(c.smiles, c.za, len(db))
        c["pKa_used"], c["dH_used"], c["dCp"], c["dCp_used"] = P[:, 0], P[:, 1], np.nan, P[:, 2]
        c["pKa_src"] = c["dH_src"] = "ML (structure)"
    elif missing.any():
        ml = ml_predictions(c.smiles[missing])
        c.loc[missing, "pKa_used"] = c.pKa[missing].fillna(pd.Series(ml["pka"][0], index=c.index[missing]))
        c.loc[missing, "dH_used"] = c.dH[missing].fillna(pd.Series(ml["enthalpy"][0], index=c.index[missing]))
    c["Q_abs"] = [CT(T_ABS, P_ABS, pKb=p, dHb=h * 1e3, dCpb=cp, za=z)[0] - C_K2CO3
                  for p, h, cp, z in zip(c.pKa_used, c.dH_used, c.dCp_used, c.za)]
    mols = [Chem.MolFromSmiles(s) for s in c.smiles]
    patt = {k: Chem.MolFromSmarts(s) for k, s in AMINE_SMARTS.items()}
    for k, p in patt.items():
        c[k] = [len(m.GetSubstructMatches(p)) for m in mols]
    # alpha branching: largest number of heavy-atom neighbours (other than N) of a carbon next to an amine N
    branching = []
    for m in mols:
        n = {hit[0] for p in patt.values() for hit in m.GetSubstructMatches(p)}
        branching.append(max((sum(1 for nb in a.GetNeighbors() if nb.GetIdx() != i and nb.GetAtomicNum() > 1)
                              for i in n for a in m.GetAtomWithIdx(i).GetNeighbors() if a.GetAtomicNum() == 6),
                             default=0))
    c["alpha_branching"] = branching
    return c
