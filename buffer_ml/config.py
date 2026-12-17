"""Paths and settings shared by all modules."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

DATABASE_CSV = DATA / "buffer_database.csv"          # 145 buffers: SMILES, pKa, dH, dCp (source: buffer_database_source.pptx)
VENDOR_CSV = DATA / "vendor_buffers.csv"             # lab stock / vendor table (measured buffers outside the database)
SITES_CSV = DATA / "ionization_sites.csv"            # ionisation site of each buffer (written by data.write_ionization_sites)
EXPERIMENTS_XLSX = DATA / "experiments.xlsx"         # measured capture capacity curves and pH 25/60 C (-dpH/dT)

# ML settings (shared by ml, ablation, compare)
FINGERPRINT, RADIUS, MIN_COUNT = "sparse", 2, 5      # Morgan count fingerprint, substructures present in >= 5 buffers
TEST_SIZE, SEED = 0.2, 11                            # random 80:20 split
TARGETS = ["pka", "enthalpy"]
TARGET_LABELS = {"pka": "p$K_a$", "enthalpy": "Δ$H$ (kJ mol$^{-1}$)"}
MODELS = ["xgboost", "random_forest", "svr", "gpr", "elastic_net"]
MODEL_LABELS = {"xgboost": "XGBoost", "random_forest": "RF", "svr": "SVR", "gpr": "GPR", "elastic_net": "ENet"}
