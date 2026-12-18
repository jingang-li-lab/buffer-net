# buffer-net

Code repository for the manuscript:

**Machine-learning-guided buffer-enabled pH regulation in aqueous carbonates for energy-efficient carbon capture**

Yi Chen<sup>1</sup>, Junyuan Lu<sup>2</sup>, Jingang Li<sup>2</sup>, T. Alan Hatton<sup>3</sup>, and Youhong Guo<sup>1,*</sup>

Repository: <https://github.com/jingang-li-lab/buffer-net>

## Overview

Screening of buffers for temperature-swing CO2 capture with 0.2 M K2CO3 + 0.6 M buffer. Two steps:

1. **ML** (`buffer_ml/ml.py`): predicts the pKa and the enthalpy of ionisation ΔH of 145 buffers from their structure
   (unfolded Morgan count fingerprints). Five regressors are compared (XGBoost, Random Forest, SVR, GPR, Elastic Net);
   XGBoost is the model of the paper. The CO2 capacity follows from the predicted (pKa, ΔH) through an equilibrium
   model (`buffer_ml/equilibrium.py`). Errors are the RMSE of the (pKa, ΔH) vector with each component in units of its SD.
2. **Delta learning** (`buffer_ml/delta_learning.py`): the equilibrium models of absorption Q and of −dpH/dT (`buffer_ml/simulation.py`)
   are corrected with the ten measured buffers (Gaussian-process model discrepancy), and the probability that an untested
   buffer improves the measured Pareto front is estimated. The analysis runs twice: with literature (pKa, ΔH) and with
   (pKa, ΔH) predicted from structure alone (XGBoost, out of fold).

ΔCp is not predicted: a buffer uses its literature ΔCp, otherwise the mean literature ΔCp of the database buffers of the
same charge class (acid-form charge +1, 0, ≤ −1; `simulation.dcp_default`), taken over the training buffers only when
(pKa, ΔH) come from structure. Absorption at 25 °C does not depend on ΔCp; −dpH/dT changes by ~3 × 10⁻⁴ K⁻¹ on average.

All equations and parameters: [docs/SI_ml_delta_learning.typ](docs/SI_ml_delta_learning.typ) (compiled: [docs/SI_ml_delta_learning.pdf](docs/SI_ml_delta_learning.pdf); `typst compile docs/SI_ml_delta_learning.typ`).

## Usage

```bash
uv sync
uv run main.py                         # whole pipeline (GPR / SVR SHAP take a few minutes)
uv run main.py ml compare              # selected stages: ml, compare, ablation, simulation, delta
uv run main.py ml ablation --models xgboost
```

## Layout

```
main.py                 entry point (runs all stages by default)
buffer_ml/
  config.py             paths and ML settings
  data.py               database, fingerprints, ionisation sites
  equilibrium.py        CO2 equilibrium model (CT, co2_per_cycle)
  ml.py                 five models: fit, SHAP, plots, predictions
  compare.py            model comparison figures (RMSE, violin, APE, Taylor)
  ablation.py           one-at-a-time hyper-parameter ablation
  simulation.py         −dpH/dT model with B-dot activities; validation against the measurements
  candidates.py         candidate table (literature / structure pKa, dH, dCp) for delta learning
  delta_learning.py     delta learning and Pareto analysis
  plots.py              parity, t-SNE and Taylor-diagram helpers
data/                   inputs
  buffer_database.csv       145 buffers (SMILES, pKa, ΔH, ΔCp; source: buffer_database_source.pptx)
  experiments.xlsx          measured capture-capacity curves and −dpH/dT
  vendor_buffers.csv        lab stock list (measured buffers outside the database: BTP, Meglumine)
  ionization_sites.csv      ionisation site of each buffer
results/                outputs (written by main.py)
  ml/<model>/               predictions.csv, shap_values.npz, plots/, substructures/<target>/
  ml/comparison/            rmse.png, violin_residuals.png, ape.png, taylor.png, rmse.csv
  ml/ablation/              <model>.csv, <model>.png, all_models.csv
  simulation/               chemical_model.csv, si_tables.csv, chemical_model_vs_measured.png
  delta_learning/           parity_{Q,D}.png, learning_curve_{Q,D}.png, pareto_*.png, predictions{,_structure}.csv, cache.pkl
docs/                   supplementary notes (parameters and equations): SI_ml_delta_learning.typ / .pdf
legacy/                 archived earlier code, data and figures (see legacy/README.md)
```

## Data provenance

Every row of `data/buffer_database.csv` comes from the literature: the 25 °C thermodynamic parameters (pKa, ΔG, ΔH, ΔCp)
are literature values, not quantum-chemical results; ΔCp is missing for 5 amines (filled with the class mean, see above).
BTP and Meglumine are the measured buffers outside the database and have no literature ΔH; they enter the delta learning
as data points only, with a pKa from the literature and a ΔH predicted by XGBoost.
