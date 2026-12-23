# buffer-net

Code repository for the manuscript:

**Machine-learning-guided buffer-enabled pH regulation in aqueous carbonates for energy-efficient carbon capture**

Yi Chen<sup>1</sup>, Junyuan Lu<sup>2</sup>, Jingang Li<sup>2</sup>, T. Alan Hatton<sup>3</sup>, and Youhong Guo<sup>1,*</sup>

Repository: <https://github.com/jingang-li-lab/buffer-net>

## Overview

Screening of buffers for temperature-swing CO2 capture with 0.2 M K2CO3 + 0.6 M buffer. Two quantities matter, both
larger = better: the CO2 uptake Q at 25 °C (absorption) and −dpH/dT, the fall of the pH on heating that drives the
regeneration. The analysis has two steps:

1. **ML** (`buffer_ml/ml.py`): predicts the pKa and the enthalpy of ionisation ΔH of 145 buffers from their structure
   (unfolded Morgan count fingerprints). Five regressors are compared (XGBoost, Random Forest, SVR, GPR, Elastic Net);
   XGBoost is the model of the paper. The CO2 capacity follows from the predicted (pKa, ΔH) through an equilibrium
   model (`buffer_ml/equilibrium.py`). Errors are the RMSE of the (pKa, ΔH) vector with each component in units of its SD.
   SHAP values are computed for pKa and ΔH, and for Q and −dpH/dT evaluated on the predicted (pKa, ΔH).
2. **Delta learning** (`buffer_ml/delta_learning.py`): the equilibrium models of absorption Q and of −dpH/dT (`buffer_ml/simulation.py`)
   are corrected with the ten measured buffers (Gaussian-process model discrepancy), and the probability that an untested
   buffer improves the measured Pareto front is estimated. The analysis runs twice: with literature (pKa, ΔH) and with
   (pKa, ΔH) predicted from structure alone (XGBoost, out of fold).

Before the correction, the two chemical models are checked against the measurements with literature parameters
(`main.py simulation`).

ΔCp is not predicted: a buffer uses its literature ΔCp, otherwise the mean literature ΔCp of the database buffers of the
same charge class (acid-form charge +1, 0, ≤ −1; `simulation.dcp_default`), taken over the training buffers only when
(pKa, ΔH) come from structure. Absorption at 25 °C does not depend on ΔCp; −dpH/dT changes by ~3 × 10⁻⁴ K⁻¹ on average.

All equations and parameters: [docs/SI_ml_delta_learning.typ](docs/SI_ml_delta_learning.typ) (compiled: [docs/SI_ml_delta_learning.pdf](docs/SI_ml_delta_learning.pdf); `typst compile docs/SI_ml_delta_learning.typ`).

## Usage

Requires Python ≥ 3.13 and [uv](https://docs.astral.sh/uv/). The versions used are pinned in `uv.lock`.

```bash
uv sync
uv run main.py                         # whole pipeline (the ml stage is slow: SHAP of five models)
uv run main.py ml compare              # selected stages: ml, compare, ablation, simulation, delta
uv run main.py ml ablation --models xgboost
uv run main.py delta --recompute       # redo the delta learning after changing its code
```

`compare` reads the predictions of all five models, so `ml` has to have run for each of them. `delta` caches its
computed data and only replots from the cache unless a file in `data/` is newer or `--recompute` is given.

## Layout

```
main.py                 entry point (runs all stages by default)
buffer_ml/
  config.py             paths and ML settings
  data.py               database, fingerprints, ionisation sites
  equilibrium.py        CO2 equilibrium model (CT, co2_per_cycle)
  ml.py                 five models: fit, SHAP, plots, predictions
  compare.py            model comparison figures (RMSE, violin, APE, Taylor)
  ablation.py           full-factorial hyper-parameter ablation (train / test / CV RMSE)
  simulation.py         −dpH/dT model with B-dot activities; check of both chemical models against the measurements
  candidates.py         candidate table (literature / structure pKa, dH, dCp) for delta learning
  delta_learning.py     delta learning and Pareto analysis
  plots.py              common figure style; parity, t-SNE and Taylor-diagram helpers
  utils.py              root finding
data/                   inputs
  buffer_database.csv       145 buffers (SMILES, pKa, ΔH, ΔCp; source: buffer_database_source.pptx)
  buffer_database_source.pptx
  experiments.xlsx          measured capture-capacity curves and pH at 25 / 60 °C (−dpH/dT)
  vendor_buffers.csv        lab stock list (measured buffers outside the database: BTP, Meglumine)
  ionization_sites.csv      ionisation site of each buffer
results/                outputs (written by main.py)
  ml/<model>/               predictions.csv, shap_values.npz, plots/, substructures/<target>/
  ml/comparison/            rmse.png, violin_residuals.png, ape.png, taylor.png, rmse.csv
  ml/ablation/              <model>.csv
  simulation/               chemical_model.csv, si_tables.csv, chemical_model_vs_measured.png
  delta_learning/           parity_{Q,D}.png, learning_curve_{Q,D}.png, pareto_*.png, predictions{,_structure}.csv, cache.pkl
docs/                   supplementary notes (parameters and equations): SI_ml_delta_learning.typ / .pdf
```

## Data provenance

Every row of `data/buffer_database.csv` comes from the literature: the 25 °C thermodynamic parameters (pKa, ΔG, ΔH, ΔCp)
are literature values, not quantum-chemical results; ΔCp is missing for 5 amines (filled with the class mean, see above).
BTP and Meglumine are the measured buffers outside the database and have no literature ΔH; they enter the delta learning
as data points only, with a pKa from the literature and a ΔH predicted by XGBoost.

## License

GNU Affero General Public License v3.0, see [LICENSE](LICENSE).
