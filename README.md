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
2. **Delta learning** (`buffer_ml/delta_learning.py`): the equilibrium models of absorption Q and of |dpH/dT| (`buffer_ml/simulation.py`)
   are corrected with the eight measured buffers (Gaussian-process model discrepancy), and the probability that an untested
   buffer improves the measured Pareto front is estimated.

All equations and parameters: [docs/SI_ml_delta_learning.md](docs/SI_ml_delta_learning.md).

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
  simulation.py         |dpH/dT| model with B-dot activities; validation against the measurements
  candidates.py         candidate table (literature / ML pKa, dH) for delta learning
  delta_learning.py     delta learning and Pareto analysis
  plots.py              parity, t-SNE and Taylor-diagram helpers
data/                   inputs
  buffer_database.csv       145 buffers (SMILES, pKa, ΔH, ΔCp; source: buffer_database_source.pptx)
  experiments.xlsx          measured capture-capacity curves and |dpH/dT|
  vendor_buffers.csv        lab stock list (measured buffers outside the database, e.g. BTP)
  ionization_sites.csv      ionisation site of each buffer
results/                outputs (written by main.py)
  ml/<model>/               predictions.csv, shap_values.npz, plots/, substructures/<target>/
  ml/comparison/            rmse.png, violin_residuals.png, ape.png, taylor.png, rmse.csv
  ml/ablation/              <model>.csv, <model>.png, all_models.csv
  simulation/               simulated_dpHdT.csv, si_tables.csv, sim_vs_measured.png
  delta_learning/           parity.png, pareto.png, predictions.csv
docs/                   supplementary notes (parameters and equations)
legacy/                 archived earlier code, data and figures (see legacy/README.md)
```

## Data provenance

Every row of `data/buffer_database.csv` comes from the literature: the 25 °C thermodynamic parameters (pKa, ΔG, ΔH, ΔCp)
are literature values, not quantum-chemical results. BTP is the only measured buffer without a literature ΔH; it enters
the delta learning as a data point only, with a pKa from the literature and a ΔH predicted by XGBoost.
