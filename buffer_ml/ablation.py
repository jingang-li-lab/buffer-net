"""Hyper-parameter ablation of the ML part (ml.py): structure -> (pKa, dH) vector. Full factorial, no SHAP, no plots.

  * Input and split as ml.py: min-max scaled sparse Morgan count fingerprint, 80:20, seed 11.
  * Five models; one independent model per target, targets standardised on the train set.
  * The 2-3 most influential hyper-parameters of each model, 3 values each, all combinations (9 or 27 per model).
    The configuration used in ml.py (DEPLOYED) is one of them and has the lowest test RMSE of its grid; parameters not in
    the grid stay at the ml.py values (GPR: alpha = 1e-2, which is inert because WhiteKernel absorbs the noise).
Metrics (train / test): RMSE of the vector, each component in units of its SD over the 145 buffers (ml.vector_rmse),
and the matching R2 = 1 - SSE / SST, both sums over the two components in the same units (vector_r2).
cv_rmse: the same RMSE from 5-fold cross-validation within the train set (basis for judging the hyper-parameters; the
test set is not used).
rmse_gap = test_rmse - train_rmse: degree of overfitting.
Output: results/ml/ablation/<model>.csv
"""
from itertools import product

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from tqdm import tqdm
from xgboost import XGBRegressor

from .config import MODELS, RESULTS, SEED, TEST_SIZE
from .ml import SCALE, load_dataset, vector_rmse

OUT = RESULTS / "ml" / "ablation"


def gpr(kernel, **p):
    k = {"matern05": Matern(nu=0.5), "matern15": Matern(nu=1.5), "matern25": Matern(nu=2.5), "rbf": RBF()}[kernel]
    return GaussianProcessRegressor(kernel=ConstantKernel() * k + WhiteKernel(), alpha=1e-2,
                                    normalize_y=True, random_state=0, **p)


# model -> (factory with the fixed parameters, {param: 3 values})
GRIDS = {
    "xgboost": (lambda **p: XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1, **p),
                {"max_depth": [3, 5, 7], "learning_rate": [0.03, 0.1, 0.3], "reg_lambda": [0.1, 1.0, 10.0]}),
    "random_forest": (lambda **p: RandomForestRegressor(random_state=42, n_jobs=-1, **p),
                      {"n_estimators": [50, 100, 200], "max_depth": [3, 5, 10], "min_samples_leaf": [1, 3, 5]}),
    "svr": (lambda **p: SVR(kernel="rbf", epsilon=1e-4, **p), {"C": [1.0, 10.0, 100.0], "gamma": [0.03, 0.1, 0.3]}),
    "gpr": (gpr, {"kernel": ["matern25", "rbf", "matern05"], "n_restarts_optimizer": [0, 5, 10]}),
    "elastic_net": (lambda **p: ElasticNet(random_state=42, max_iter=100000, **p),
                    {"alpha": [5e-4, 1e-3, 5e-3], "l1_ratio": [0.01, 0.05, 0.1]}),
}

# configuration used in ml.py (reference only: ml.py has its own copy)
DEPLOYED = {
    "xgboost": {"max_depth": 7, "learning_rate": 0.1, "reg_lambda": 10.0},
    "random_forest": {"n_estimators": 200, "max_depth": 10, "min_samples_leaf": 1},
    "svr": {"C": 10.0, "gamma": 0.03},
    "gpr": {"kernel": "matern25", "n_restarts_optimizer": 0},
    "elastic_net": {"alpha": 5e-3, "l1_ratio": 0.1},
}


def vector_r2(Y, P):
    """R2 of the (pKa, dH) vector, components in units of their SD (same weighting as ml.vector_rmse)."""
    Y, P = np.asarray(Y) / SCALE, np.asarray(P) / SCALE
    return float(1 - np.sum((P - Y) ** 2) / np.sum((Y - Y.mean(axis=0)) ** 2))


def build(name, params):
    """One standardised-target model per output."""
    return MultiOutputRegressor(TransformedTargetRegressor(GRIDS[name][0](**params), transformer=StandardScaler()))


def combinations(name):
    grid = GRIDS[name][1]
    combos = [dict(zip(grid, values)) for values in product(*grid.values())]
    assert DEPLOYED[name] in combos, f"{name}: the ml.py configuration is not in the ablation grid"
    return combos


def evaluate(name, params, data):
    X_tr, X_te, Y_tr, Y_te = data
    model = build(name, params).fit(X_tr, Y_tr)
    P_tr, P_te = model.predict(X_tr), model.predict(X_te)
    P_cv = cross_val_predict(build(name, params), X_tr, Y_tr, cv=KFold(5, shuffle=True, random_state=SEED))
    train, test = vector_rmse(Y_tr, P_tr), vector_rmse(Y_te, P_te)
    return {"train_r2": vector_r2(Y_tr, P_tr), "test_r2": vector_r2(Y_te, P_te), "train_rmse": train, "test_rmse": test,
            "rmse_gap": test - train, "cv_rmse": vector_rmse(Y_tr, P_cv)}


def run(models=MODELS):
    """Ablation of `models`; writes one csv per model and returns {model: table}."""
    OUT.mkdir(parents=True, exist_ok=True)
    X, Y, _ = load_dataset()
    data = train_test_split(X.values, Y.values, test_size=TEST_SIZE, random_state=SEED)
    tables = {}
    for name in models:
        rows = [{**p, **evaluate(name, p, data)} for p in tqdm(combinations(name), desc=f"ablation/{name}", leave=False)]
        tables[name] = pd.DataFrame(rows)
        tables[name].to_csv(OUT / f"{name}.csv", index=False, float_format="%.6g")
    return tables
