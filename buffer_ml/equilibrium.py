"""Equilibrium model of 0.2 M K2CO3 + 0.6 M buffer in CO2 (ideal solution, docs/SI_ml_delta_learning.md Note A).

CT: total dissolved carbon at T and CO2 partial pressure; co2_per_cycle: rich (25 C, 5 % CO2) minus lean
(60 C, effective P_des = 0.010 atm) carbon.
"""
import numpy as np

from .data import PARAMS
from .utils import root

R, Tr = 8.314, 298.15
T_ABS, P_ABS = 298.15, 0.05      # absorption: 25 C, 5% CO2 (atm)
T_DES, P_DES = 333.15, 0.010     # desorption: 60 C, effective P_des fitted on K2CO3/AMPD (ideal model)
DCP_MEAN = float(np.nanmean(PARAMS["heat_capacity"]))  # dCp is not predicted; it barely matters


def K(pK, dH, dCp, T):
    """Equilibrium constant at T (Clarke-Glew form); dH in J/mol, dCp in J/(mol K)."""
    return np.exp(-pK * np.log(10) - dH / R * (1 / T - 1 / Tr) + dCp / R * (Tr / T - 1 + np.log(T / Tr)))


def KH(T):
    """Henry constant, mol/(L atm): Versteeg-type 2.82e6 exp(-2044/T) kPa m3/kmol."""
    return 101.325 / (2.82e6 * np.exp(-2044 / T))


def CT(T: float, P: float, CK: float = 0.2, CB: float = 0.6, pKb: float = 8.80, dHb: float = 49850,
       dCpb: float = -44, pKR2: float = -1.02, carb: bool = True, za: float = 1):
    """(total dissolved carbon mol/L, pH) at equilibrium with P atm CO2. Defaults = AMPD.
    za: charge of the buffer acid form (BH); base B has za - 1, carbamate RC (B + HCO3-) has za - 2."""
    K1 = K(6.35, 9150, -371, T); K2 = K(10.33, 14700, -249, T); Kw = K(14.0, 55840, -224, T)
    Kb = K(pKb, dHb, dCpb, T); KR2 = 10 ** (-pKR2)
    co2 = KH(T) * P

    def parts(h):
        hco3 = K1 * co2 / h; co3 = K2 * hco3 / h
        f = 1 + h / Kb + (hco3 / KR2 if carb else 0)
        B = CB / f; BH = B * h / Kb; RC = (B * hco3 / KR2 if carb else 0)
        return hco3, co3, BH, RC

    def cb(lh):  # charge balance
        h = 10 ** lh; hco3, co3, BH, RC = parts(h)
        B = BH * Kb / h
        return 2 * CK + h + za * BH + (za - 1) * B + (za - 2) * RC - (Kw / h + hco3 + 2 * co3)

    # Upper bracket pH -1: buffers with za <= -1 bring more strong-acid groups than the K+ alkalinity
    lh = root(cb, -14, 1); h = 10 ** lh
    hco3, co3, _, RC = parts(h)
    return co2 + hco3 + co3 + RC, -lh


def co2_per_cycle(pka, dh_kj, za=1):
    """mol/L per cycle = rich carbon (T_ABS, P_ABS) - lean carbon (T_DES, P_DES)."""
    kw = {"pKb": pka, "dHb": dh_kj * 1000, "dCpb": DCP_MEAN, "za": za}
    return CT(T_ABS, P_ABS, **kw)[0] - CT(T_DES, P_DES, **kw)[0]
