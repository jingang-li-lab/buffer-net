from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from .config import DATABASE_CSV, SITES_CSV

# Source: data/buffer_database_source.pptx (145 buffers). SMILES were written from the structures and
# checked against PubChem (InChIKey connectivity layer). Columns: pKa (25 C), dGr (kJ/mol),
# dHr (kJ/mol), dCp (J/K/mol), dpH/dT (pH/K; 0.2 M K2CO3 - 0.6 M buffer). dCp is missing for 5 buffers.
_DB = pd.read_csv(DATABASE_CSV)

BUFFE_NAMES = _DB["name"].tolist()
BUFFER_SMILES = _DB["smiles"].tolist()
BUFFERS = dict(zip(BUFFE_NAMES, BUFFER_SMILES))

# Regression target: temperature sensitivity of pH, -dpH/dT (positive = pH falls on heating,
# same sign convention as the previous PERFORMS values).
PERFORMS = {n: -v for n, v in zip(_DB["name"], _DB["dph_dt"])}

PARAMS = {
    "pka": _DB["pka"].tolist(),
    "gibbs": _DB["gibbs"].tolist(),
    "enthalpy": _DB["enthalpy"].tolist(),
    "heat_capacity": _DB["heat_capacity"].tolist(),   # NaN where not reported
}
FEATURE_PARAMS = list(PARAMS)


@dataclass
class BufferData:
    name: str
    smiles: str
    pka: float
    gibbs: float
    enthalpy: float
    heat_capacity: float

    def __hash__(self):
        return hash(self.name)


def property_data() -> dict[BufferData, float]:
    data = {}
    for r in _DB.to_dict("records"):
        d = BufferData(r["name"], r["smiles"], r["pka"], r["gibbs"], r["enthalpy"], r["heat_capacity"])
        data[d] = PERFORMS[d.name]
    return data


def fragment_name(mol, atom_idx: int, radius: int) -> str:
    """Readable name for a Morgan environment: SMILES of the fragment, rooted at its centre atom.
    Hydrogens are written explicitly ([NH2], [CH2], ...); radius-0 atoms also carry their
    heavy-atom degree (D) and ring flag (R) because the SMILES alone would hide them."""
    atom = mol.GetAtomWithIdx(atom_idx)
    if radius == 0:
        sym = atom.GetSymbol().lower() if atom.GetIsAromatic() else atom.GetSymbol()
        h = atom.GetTotalNumHs()
        hs = f"H{h}" if h > 1 else ("H" if h == 1 else "")
        return f"[{sym}{hs};D{atom.GetDegree()}{';R' if atom.IsInRing() else ''}]"
    bonds = Chem.FindAtomEnvironmentOfRadiusN(mol, radius, atom_idx)
    atoms = {atom_idx}
    for b in bonds:
        bond = mol.GetBondWithIdx(b)
        atoms.update((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))
    return Chem.MolFragmentToSmiles(mol, atomsToUse=sorted(atoms), bondsToUse=list(bonds),
                                    rootedAtAtom=atom_idx, allHsExplicit=True, isomericSmiles=False)


# ---------------------------------------------------------------- ionization site
# The tabulated pKa belongs to one protonation site per buffer. It is assigned by the first rule
# below that matches (amines are protonated before acids lose a proton in the reported pKa range):
#   aliphatic amine N (not amide / sulfonamide / quaternary; primary > secondary > tertiary;
#   ties -> the N closest to an S, as in HEPES-type piperazines, else the lowest atom index)
#   > imidazole-type aromatic N > aromatic amine N > phenol O > acidic O-H on C(=O), P, B or S.
# Check data/ionization_sites.csv; put corrections in SITE_OVERRIDES as {buffer name: atom index}.
SITE_RULES = [
    ("aliphatic amine", "[NX3;!$(N-[a]);!$(N-C=[O,S,N]);!$(N-S(=O)=O);!$(N-P)]"),
    ("imidazole N", "[nX2;r5]"),
    ("aromatic amine", "[NX3;H2,H1;$(N-a)]"),
    ("phenol O", "[OX2H]-c"),
    ("carboxylic acid O", "[OX2H]-C=O"),
    ("phosphoric acid O", "[OX2H]-P"),
    ("boric acid O", "[OX2H]-B"),
    ("sulfur acid O", "[OX2H]-S"),
]
SITE_OVERRIDES: dict[str, int] = {}


def ionization_site(name: str, mol) -> tuple[int, str]:
    """(atom index, rule) of the ionizable atom the tabulated pKa refers to."""
    if name in SITE_OVERRIDES:
        return SITE_OVERRIDES[name], "override"
    for rule, smarts in SITE_RULES:
        hits = [m[0] for m in mol.GetSubstructMatches(Chem.MolFromSmarts(smarts))]
        if not hits:
            continue
        if rule == "aliphatic amine":
            s_atoms = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "S"]
            dist = Chem.GetDistanceMatrix(mol)
            def key(i, dist=dist, s_atoms=s_atoms):
                d_s = min((dist[i][j] for j in s_atoms), default=0)
                return (-mol.GetAtomWithIdx(i).GetTotalNumHs(), d_s, i)
            hits.sort(key=key)
        return hits[0], rule
    raise ValueError(f"No ionization site found for {name}")


def write_ionization_sites(path: Path = SITES_CSV) -> pd.DataFrame:
    rows = []
    for n, smi, pka in zip(_DB["name"], _DB["smiles"], _DB["pka"]):
        mol = Chem.MolFromSmiles(smi)
        idx, rule = ionization_site(n, mol)
        rows.append({"name": n, "smiles": smi, "pka": pka, "site_atom": idx,
                     "site_element": mol.GetAtomWithIdx(idx).GetSymbol(), "rule": rule,
                     "site_env_r1": fragment_name(mol, idx, 1)})
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


def buffer_dataset(
        radius: int = 2,
        feature_size: int = 2048,
        use_descriptors: bool = False,
        fingerprint: Literal["site", "site+sparse", "sparse", "folded"] = "site",
        min_count: int = 5,
    ):
    """Morgan count fingerprint (+ optional pKa/gibbs/enthalpy/heat_capacity).

    fingerprint="sparse": unfolded count fingerprint (GetSparseCountFingerprint); one column per
        substructure, kept only if it occurs in >= min_count molecules; columns are named by the
        fragment SMILES. feature_size is ignored.
    fingerprint="site": the same, but only environments centred on the ionization atom (radius 0..radius,
        Morgan fromAtoms=[site]); names start with the ionization atom.
    fingerprint="site+sparse": both blocks; site columns are prefixed with "@".
    fingerprint="folded": the old fpSize-bit count fingerprint, columns bit_0 ... bit_{feature_size-1}.

    Returns (feature_df, labels, bit_infos, buffer_properties). bit_infos[buffer][fp_id] is RDKit's
    bit-info map; feature_df.attrs["fp_ids"] maps each fingerprint column to its fp_id.
    """
    buffer_properties = property_data()
    morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=feature_size)
    ao = rdFingerprintGenerator.AdditionalOutput()
    ao.AllocateBitInfoMap()
    names = [d.name for d in buffer_properties]
    mols = {d.name: Chem.MolFromSmiles(d.smiles) for d in buffer_properties}
    bit_infos = {}

    if fingerprint == "folded":
        rows = []
        for n in names:
            rows.append(morgan_gen.GetCountFingerprintAsNumPy(mols[n], additionalOutput=ao))
            bit_infos[n] = ao.GetBitInfoMap()
        fp_df = pd.DataFrame(np.array(rows), index=names, columns=[f"bit_{i}" for i in range(feature_size)])
        fp_ids = {f"bit_{i}": i for i in range(feature_size)}
    elif fingerprint in ("sparse", "site", "site+sparse"):
        blocks = []
        if fingerprint in ("site", "site+sparse"):
            sites = {n: ionization_site(n, mols[n])[0] for n in names}
            blocks.append(("@" if fingerprint == "site+sparse" else "", {n: [sites[n]] for n in names}))
        if fingerprint in ("sparse", "site+sparse"):
            blocks.append(("", {n: None for n in names}))
        fp_parts, fp_ids = [], {}
        for prefix, from_atoms in blocks:
            counts = {}
            for n in names:
                kw = {"fromAtoms": from_atoms[n]} if from_atoms[n] is not None else {}
                counts[n] = morgan_gen.GetSparseCountFingerprint(mols[n], additionalOutput=ao, **kw).GetNonzeroElements()
                info = ao.GetBitInfoMap()
                if from_atoms[n] is not None:     # keep only the site-centred environments
                    info = {k: tuple(e for e in v if e[0] in from_atoms[n]) for k, v in info.items()}
                bit_infos.setdefault(n, {}).update({k: v for k, v in info.items() if v})
            n_mols = {}
            for c in counts.values():
                for fid in c:
                    n_mols[fid] = n_mols.get(fid, 0) + 1
            kept = sorted((fid for fid, k in n_mols.items() if k >= min_count), key=lambda f: (-n_mols[f], f))
            ids, used = {}, set(fp_ids)
            for fid in kept:
                src = next(n for n in names if fid in counts[n])
                atom_idx, r = bit_infos[src][fid][0] if from_atoms[src] is None else next(
                    e for e in bit_infos[src][fid] if e[0] in from_atoms[src])
                name = prefix + fragment_name(mols[src], atom_idx, r)
                if name in used:                  # different environments that print the same
                    k = 2
                    while f"{name} #{k}" in used:
                        k += 1
                    name = f"{name} #{k}"
                used.add(name)
                ids[name] = fid
            fp_parts.append(pd.DataFrame([[counts[n].get(fid, 0) for fid in ids.values()] for n in names],
                                         index=names, columns=list(ids), dtype=float))
            fp_ids.update(ids)
        fp_df = pd.concat(fp_parts, axis=1)
    else:
        raise ValueError(f"Unknown fingerprint: {fingerprint}")

    if use_descriptors:
        desc = pd.DataFrame(
            [[(getattr(d, p) - np.nanmin(PARAMS[p])) / (np.nanmax(PARAMS[p]) - np.nanmin(PARAMS[p]))
              for p in FEATURE_PARAMS] for d in buffer_properties],
            index=names, columns=FEATURE_PARAMS)
        feature_df = pd.concat([fp_df, desc], axis=1)
    else:
        feature_df = fp_df.copy()
    feature_df.attrs["fp_ids"] = fp_ids
    label_series = pd.Series([PERFORMS[n] for n in names], index=names)
    return feature_df, label_series, bit_infos, buffer_properties
