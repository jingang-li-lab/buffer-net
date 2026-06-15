from typing import Literal
from dataclasses import dataclass
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

BUFFE_NAMES = [
    "AMP",
    "AMPD",
    "AMPSO",
    "Tris",
    "BTP",
    "Gly-Gly",
    "TAPS",
    "Tricine",
    "ACES",
    "Bicine",
    "BES",
    "DIPSO",
    "MOPSO",
    "MOPS",
    "Bis-Tris",
    "HEPES",
    "HEPPS",
    "CHES",
    "TES",
    "POPSO",
    "ADA",
    "PIPES",
    "MES",
    "HEPPSO"
]

BUFFER_SMILES = [
    "CC(C)(CO)N",
    "CC(CO)(CO)N",
    "CC(C)(CO)NCC(CS(=O)(=O)O)O",
    "C(C(CO)(CO)N)O",
    "C(CNC(CO)(CO)CO)CNC(CO)(CO)CO",
    "C(C(=O)NCC(=O)O)N",
    "C(CNC(CO)(CO)CO)CS(=O)(=O)O",
    "C(C(=O)O)NC(CO)(CO)CO",
    "C(CS(=O)(=O)O)NCC(=O)N",
    "C(CO)N(CCO)CC(=O)O",
    "C(CO)N(CCO)CCS(=O)(=O)O",
    "C(CO)N(CCO)CC(CS(=O)(=O)O)O",
    "C1COCCN1CC(CS(=O)(=O)O)O",
    "C1COCCN1CCCS(=O)(=O)O",
    "C(CO)N(CCO)C(CO)(CO)CO",
    "C1CN(CCN1CCO)CCS(=O)(=O)O",
    "C1CN(CCN1CCCS(=O)(=O)O)CCO",
    "C1CCC(CC1)NCCS(=O)(=O)O",
    "C(CS(=O)(=O)O)NC(CO)(CO)CO",
    "C1CN(CCN1CC(CS(=O)(=O)O)O)CC(CS(=O)(=O)O)O",
    "C(C(=O)N)N(CC(=O)O)CC(=O)O",
    "C1CN(CCN1CCS(=O)(=O)O)CCS(=O)(=O)O",
    "C1COCCN1CCS(=O)(=O)O",
    "C1CN(CCN1CCO)CC(CS(=O)(=O)O)O"
] # From PubChem

BUFFERS = {
    name: smiles for name, smiles in zip(BUFFE_NAMES, BUFFER_SMILES)
}

PERFORMS = {
    "ACES": 0.01126,
    "ADA": 0.00348,
    "AMP": 0.02602,
    "AMPD": 0.02332,
    "AMPSO": 0.02042,
    "BES": 0.00963,
    "Bicine": 0.01247,
    "Bis-Tris": 0.01123,
    "CHES": 0.01947,
    "DIPSO": 0.01302,
    "Gly-Gly": 0.01961,
    "HEPES": 0.00915,
    "HEPPS": 0.01018,
    "HEPPSO": 0.01135,
    "MES": 0.00865,
    "MOPS": 0.00998,
    "MOPSO": 0.00577,
    "PIPES": 0.00473,
    "TAPS": 0.01906,
    "TES": 0.01336,
    "Tricine": 0.01385,
    "Tris": 0.02315,
}

PARAMS = {
    "pka": [
        9.85, 8.96, 9.72, 8.21, 9.10, 8.39, 8.55,
        8.23, 8.23, 8.41, 7.26, 7.66, 6.95, 7.25,
        6.56, 7.62, 8.02, 9.51, 7.65, 7.85, 6.88,
        7.17, 6.15, 7.90
    ],
    "pka_c": [
        -0.032, -0.029, -0.027, -0.029, -0.030, -0.026,
        -0.024, -0.019, -0.019, -0.016, -0.015, -0.018,
        -0.016, -0.013, -0.017, -0.012, -0.013, -0.023,
        -0.020, -0.013, -0.008, -0.007, -0.009, -0.014
    ],
    "gibbs": [
        55.334, 50.237, 52.160, 46.075, 51.940, 47.177,
        48.180, 46.435, 39.083, 47.571, 41.024, 43.244,
        39.390, 41.007, 37.011, 43.176, 45.419, 53.621,
        43.096, 45.700, 39.066, 40.761, 35.789, 45.904
    ],
    "low_ph": [
        7.0, 6.1, 7.7, 7.5, 7.6, 6.3,
        6.1, 8.3, 7.8, 9.0, 6.4, 7.0,
        6.2, 6.5, 5.8, 6.8, 7.6, 8.6,
        6.8, 7.2, 6.0, 6.1, 5.5, 7.1,
    ],
    "high_ph": [
        9.0, 7.5, 9.7, 8.9, 9.0, 9.5,
        7.5, 9.7, 9.7, 10.5, 7.8, 8.2,
        7.6, 7.9, 7.2, 8.2, 8.6, 10,
        8.2, 8.5, 7.2, 7.5, 6.7, 8.5
    ],
    "enthalpy": [
        47.45, 31.37, 40.40, 43.40, 26.34, 30.00,
        30.43, 43.19, 49.85, 54.05, 24.25, 30.18,
        25.00, 21.10, 28.40, 20.40, 21.30, 39.55,
        32.13, 19.90, 12.23, 11.20, 14.80, 23.70
    ]
}

@dataclass
class BufferData:
    name: str
    smiles: str
    pka: float
    pka_c: float
    gibbs: float
    low_ph: float
    high_ph: float
    enthalpy: float

    def __hash__(self):
        return hash(self.name)

def property_data() -> dict[BufferData, float]:
    data = {}
    for name, perf in PERFORMS.items():
        buffer_data = BufferData(
            name=name,
            smiles=BUFFERS[name],
            pka=PARAMS["pka"][BUFFE_NAMES.index(name)],
            pka_c=PARAMS["pka_c"][BUFFE_NAMES.index(name)],
            gibbs=PARAMS["gibbs"][BUFFE_NAMES.index(name)],
            low_ph=PARAMS["low_ph"][BUFFE_NAMES.index(name)],
            high_ph=PARAMS["high_ph"][BUFFE_NAMES.index(name)],
            enthalpy=PARAMS["enthalpy"][BUFFE_NAMES.index(name)]
        )
        data[buffer_data] = perf
    return data


def buffer_dataset(
        radius: int = 2,
        feature_size: int = 2048
    ):
    buffer_properties = property_data()
    morgan_gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=radius, fpSize=feature_size)
    ao = rdFingerprintGenerator.AdditionalOutput()
    ao.AllocateBitInfoMap()
    features = {}
    bit_infos = {}
    for d in buffer_properties:
        mol = Chem.MolFromSmiles(d.smiles)
        code = morgan_gen.GetFingerprint(mol, additionalOutput=ao)
        features[d.name] = np.array(code)
        bit_infos[d.name] = ao.GetBitInfoMap()
    feature_rows = []
    labels = []
    for d in buffer_properties:
        params = np.array([
            (d.pka - min(PARAMS["pka"])) / (max(PARAMS["pka"]) - min(PARAMS["pka"])),
            (d.pka_c - min(PARAMS["pka_c"])) / (max(PARAMS["pka_c"]) - min(PARAMS["pka_c"])),
            (d.gibbs - min(PARAMS["gibbs"])) / (max(PARAMS["gibbs"]) - min(PARAMS["gibbs"])),
            (d.low_ph - min(PARAMS["low_ph"])) / (max(PARAMS["low_ph"]) - min(PARAMS["low_ph"])),
            (d.high_ph - min(PARAMS["high_ph"])) / (max(PARAMS["high_ph"]) - min(PARAMS["high_ph"])),
            (d.enthalpy - min(PARAMS["enthalpy"])) / (max(PARAMS["enthalpy"]) - min(PARAMS["enthalpy"])),
        ])
        feature_rows.append(np.concatenate((features[d.name], params)))
        labels.append(PERFORMS[d.name])
    feature_matrix = np.array(feature_rows)
    labels = np.array(labels)
    feature_df = pd.DataFrame(
        feature_matrix,
        columns=[f"bit_{i}" for i in range(feature_size)] + ["pka", "pka_c", "gibbs", "low_ph", "high_ph", "enthalpy"],
        index=[d.name for d in buffer_properties]
    )
    label_series = pd.Series(labels, index=[d.name for d in buffer_properties])
    return feature_df, label_series, bit_infos, buffer_properties
