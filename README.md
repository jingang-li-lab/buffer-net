# buffer-net

Code repository for the manuscript:

**Machine-learning-guided buffer-enabled pH regulation in aqueous carbonates for energy-efficient carbon capture**

Yi Chen<sup>1</sup>, Junyuan Lu<sup>2</sup>, Jingang Li<sup>2</sup>, T. Alan Hatton<sup>3</sup>, and Youhong Guo<sup>1,*</sup>

This repository contains the dataset, code, and instructions needed to reproduce the machine-learning results and
figures reported in the manuscript.

Repository: <https://github.com/jingang-li-lab/buffer-net>

## Overview

Machine-learning models that predict the performance of 22 biological buffers (AMP, Tris, HEPES, MES, ...) from
their chemical structure (Morgan fingerprints) and thermodynamic / acid–base properties (pKa, temperature
coefficient of pKa, Gibbs energy, usable pH range, enthalpy). Five regressors are compared (Random Forest, XGBoost,
SVR, Gaussian Process Regression, Elastic Net) using leave-one-out (LOO) cross-validation, and SHAP is used to
identify the most influential fingerprint bits and thermal descriptors.

## Repository structure

```
buffer-net/
├── main.py            # Train one model, run LOO-CV, SHAP analysis, save everything to data/formal/<model>_<bits>/
├── data.py            # The dataset (buffer names, SMILES, performance values, properties) + feature construction
├── plot.py            # Reads data/formal/*_32/data.csv and generates the model-comparison figures in figures/
├── sample.py          # Taylor diagram class (Y. Copin, public domain), imported by plot.py
├── misc/              # Exploratory scripts (ExtraTrees, Ridge, GPR variants, RF with dropped features); not needed for the results
├── data/
│   └── formal/        # Outputs of main.py (one sub-folder per model / fingerprint size)
├── figures/           # Final model-comparison figures produced by plot.py
├── pyproject.toml     # Dependencies
├── uv.lock            # Locked dependency versions
└── .python-version    # Python 3.13
```

### Dataset (`data.py`)

The dataset is embedded directly in [data.py](data.py), so no download is needed:

| Name in `data.py`            | Content |
|------------------------------|---------|
| `BUFFE_NAMES`, `BUFFER_SMILES` | 24 buffers and their SMILES strings (from PubChem) |
| `PERFORMS`                   | Measured performance value (the regression target) for the 22 buffers that have a label |
| `PARAMS`                     | Per-buffer descriptors: `pka`, `pka_c`, `gibbs`, `low_ph`, `high_ph`, `enthalpy` |

`buffer_dataset(radius, feature_size)` builds the feature matrix: a Morgan fingerprint (radius 2, `feature_size` bits,
columns `bit_0 ... bit_N`) concatenated with the six descriptors min–max scaled to [0, 1]. Only the 22 buffers that appear in
`PERFORMS` are used (BTP and POPSO have no measured label and are excluded).

### Result files in `data/formal/`

Each sub-folder is named `<model>_<fingerprint bits>` and corresponds to one run of `main.py`:

| Folder                          | Model | Fingerprint bits |
|---------------------------------|-------|------------------|
| `data/formal/random_forest_32/`  | Random Forest | 32 |
| `data/formal/random_forest_64/`  | Random Forest | 64 |
| `data/formal/random_forest_128/` | Random Forest | 128 |
| `data/formal/xgboost_32/`        | XGBoost | 32 |
| `data/formal/svr_32/`            | SVR | 32 |
| `data/formal/gpr_32/`            | Gaussian Process | 32 |
| `data/formal/elastic_net_32/`    | Elastic Net | 32 |

Each folder contains:

- `data.csv` – index = buffer name; the (scaled) features, `Actual`, `Predicted` (fit on all data) and `LOO_Predicted` (leave-one-out prediction).
- `shap_values.npz` – SHAP values, feature names and buffer names.
- `plots/` – `predicted_vs_actual.png` (LOO), `predicted_vs_actual_no_loo.png`, `shap_summary_plot.png`, `shap_summary_chemical.png`, `shap_summary_thermal.png`.
- `features/` – `bit_<i>_structure.svg`, the substructure behind each of the top-32 SHAP-ranked fingerprint bits.

`plot.py` only reads the five `*_32/data.csv` files (random_forest, elastic_net, xgboost, gpr, svr).

## Environment setup (uv)

The project is managed with [uv](https://docs.astral.sh/uv/) and needs Python ≥ 3.13 (pinned in `.python-version`).

```bash
# 1. Install uv (skip if already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh      # or: brew install uv

# 2. Clone the repository
git clone https://github.com/jingang-li-lab/buffer-net.git
cd buffer-net

# 3. Create the virtual environment and install the locked dependencies
uv sync
```

`uv sync` creates `.venv/` (downloading Python 3.13 if necessary) and installs matplotlib, rdkit, scikit-learn, shap,
and xgboost (plus numpy and pandas as transitive dependencies) at the versions recorded in `uv.lock`. Every command
below is run through `uv run`, so the environment does not need to be activated manually.

## Running the code

### 1. Train a model and generate results — `main.py`

The model and fingerprint size are set by two variables at the top of [main.py](main.py):

```python
model = "XGBoost"  # Options: "random_forest", "XGBoost", "SVR", "GPR", "elastic_net"
feature_size = 32
```

Edit them, then run:

```bash
uv run main.py
```

The script writes to `data/formal/<model lowercased>_<feature_size>/` (e.g. `data/formal/xgboost_32/`), producing the
files listed above. **Note:** this overwrites the existing results in that folder.

To reproduce all results in the repository, run `main.py` once per row of the table above, i.e.:

| `model`           | `feature_size` |
|-------------------|----------------|
| `"random_forest"` | 32, 64, 128    |
| `"XGBoost"`       | 32             |
| `"SVR"`           | 32             |
| `"GPR"`           | 32             |
| `"elastic_net"`   | 32             |

Tree models run quickly; SVR, GPR and Elastic Net are slower because they use the SHAP `KernelExplainer`. Random forest, XGBoost and Elastic Net use fixed seeds (`random_state=42`); GPR uses
random optimizer restarts, so its numbers may differ slightly between runs.

### 2. Generate the comparison figures — `plot.py`

After the five `*_32` result folders exist (they are already provided in the repository):

```bash
uv run plot.py
```

This overwrites the six PNG files in `figures/`. The script uses the Arial font (matplotlib falls back to a default
sans-serif font with a warning if Arial is not installed) and `Axes.grouped_bar`, which requires matplotlib ≥ 3.11
(provided by `uv.lock`).

## Comparing with the figures in `figures/`

| Figure in `figures/`                      | Content | Generated from |
|-------------------------------------------|---------|----------------|
| `model_comparison_mae.png`                | MAE (fit on all data) and LOO-MAE per model | `Predicted`, `LOO_Predicted` vs `Actual` in each `data.csv` |
| `model_comparison_r2.png`                 | R² (fit) and LOO-R² per model | same |
| `model_comparison_violin_residuals.png`   | Distribution of residuals (`Predicted − Actual`) | `Predicted`, `Actual` |
| `model_comparison_ape.png`                | Absolute percentage error vs. true value, one panel per model | `Predicted`, `Actual` |
| `model_comparison_correlations.png`       | Feature correlation matrices per model | feature columns of each `data.csv` |
| `model_comparison_taylor.png`             | Taylor diagram of LOO predictions (std. dev. and correlation vs. actual) | `LOO_Predicted`, `Actual` |

To verify a reproduction:

1. Run `main.py` for the models you want to check, then `uv run plot.py`.
2. Compare the regenerated PNGs in `figures/` with the committed versions (e.g. `git diff --stat figures/`, or open
   the old and new images side by side; PNG bytes can differ slightly across platforms/library versions, so compare the
   visuals and numbers rather than file hashes).
3. For numerical comparison, check the `Actual`, `Predicted` and `LOO_Predicted` columns of the regenerated
   `data/formal/<model>_32/data.csv` against the committed versions (`git diff data/formal/<model>_32/data.csv`).
   The MAE / R² bars in `model_comparison_mae.png` and `model_comparison_r2.png` are computed directly from these
   columns.
4. Per-model plots in `data/formal/<model>_<bits>/plots/` (LOO predicted vs. actual, SHAP summaries) show the same LOO
   MSE / MAE values that feed the comparison figures.

Exact agreement is expected for Random Forest, XGBoost and Elastic Net on the same package versions (`uv.lock`); small
deviations are possible for GPR (random restarts) and across operating systems.

## License

See [LICENSE](LICENSE).
