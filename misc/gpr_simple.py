import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator, Draw
import shap
import pandas as pd
import warnings
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import LeaveOneOut, cross_val_predict


def main():
    print("Hello from buffer-ml!")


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
    "Bicine"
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
    "C(CO)N(CCO)CC(=O)O"
]  # From PubChem

BUFFERS = {
    name: smiles for name, smiles in zip(BUFFE_NAMES, BUFFER_SMILES)
}

PERFORMS = {
    "Tris": 0.721,
    "Tricine": 0.401,
    "TAPS": 0.577,
    "Gly-Gly": 0.421,
    "Bicine": 0.34,
    "BTP": 0.627,
    "ACES": 0.34,
    "AMPSO": 0.3,
    "AMPD": 0.52,
    "AMP": 0.309
}

PARAMS = {
    "pka": [9.85, 8.96, 9.72, 8.21, 9.1, 8.39, 8.55, 8.23, 8.23, 8.41],
    "pka_c": [-0.032, -0.029, -0.027, -0.029, -0.03, -0.026, -0.024, -0.019, -0.019, -0.016],
    "gibbs": [55.334, 50.237, 52.160, 46.075, 51.94, 47.177, 48.18, 46.435, 39.083, 47.571],
    "low_ph": [7.0, 6.1, 7.7, 7.5, 7.6, 6.3, 6.1, 8.3, 7.8, 9.0],
    "high_ph": [9.0, 7.5, 9.7, 8.9, 9.0, 9.5, 7.5, 9.7, 9.7, 10.5],
    "enthalpy": [47.45, 31.37, 40.4, 43.4, 26.34, 30, 30.43, 43.19, 49.85, 54.05]
}

save_folder = "data/figures/gpr_new"
# Samples for test
test_samples = []

morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=128)
ao = rdFingerprintGenerator.AdditionalOutput()
ao.AllocateBitInfoMap()

if __name__ == "__main__":
    mols = {}
    codes = {}
    bit_infos = {}
    for name, smiles in BUFFERS.items():
        mol = Chem.MolFromSmiles(smiles)
        mols[name] = mol
        code = morgan_gen.GetFingerprint(mol, additionalOutput=ao)
        codes[name] = np.array(code)
        bit_infos[name] = ao.GetBitInfoMap()
    print("Buffer names:", list(BUFFERS.keys()))
    print("Morgan fingerprint shape:", codes[BUFFE_NAMES[0]].shape)

    # Simple feature extraction based on functional groups for interpretability check
    patterns = {
        "NH2": Chem.MolFromSmarts("[NX3;H2]"),
        "NH": Chem.MolFromSmarts("[NX3;H1]"),
        "OH": Chem.MolFromSmarts("[OX2H]"),
        "COOH": Chem.MolFromSmarts("C(=O)[OH]"),
        "SO3H": Chem.MolFromSmarts("S(=O)(=O)[OH]"),
        "Amide_C=O": Chem.MolFromSmarts("C(=O)N"),
        "Carbonyl_total": Chem.MolFromSmarts("[CX3]=O")
    }
    simple_features = {}
    for name, mol in mols.items():
        features = []
        for feat_name, pattern in patterns.items():
            matches = mol.GetSubstructMatches(pattern)
            features.append(len(matches))
        simple_features[name] = features


    data = {}
    for name in BUFFE_NAMES:
        params = np.array([PARAMS["pka"][BUFFE_NAMES.index(name)],
                           PARAMS["pka_c"][BUFFE_NAMES.index(name)],
                           PARAMS["gibbs"][BUFFE_NAMES.index(name)],
                           PARAMS["low_ph"][BUFFE_NAMES.index(name)],
                           PARAMS["high_ph"][BUFFE_NAMES.index(name)],
                           PARAMS["enthalpy"][BUFFE_NAMES.index(name)]])
        data[name] = np.concatenate((simple_features[name], params))
    data_matrix = np.array([data[name] for name in BUFFE_NAMES])
    labels = np.array([PERFORMS[name] for name in BUFFE_NAMES])
    print("Data matrix shape:", data_matrix.shape)
    print("Labels shape:", labels.shape)

    X_all = pd.DataFrame(
        data_matrix,
        columns=list(patterns.keys()) + ["pka", "pka_c", "gibbs", "low_ph", "high_ph", "enthalpy"],
        index=BUFFE_NAMES,
    )
    y_all = pd.Series(labels, index=BUFFE_NAMES)

    missing_samples = [name for name in test_samples if name not in X_all.index]
    if missing_samples:
        raise ValueError(f"Unknown test sample(s): {missing_samples}")

    train_names = [name for name in BUFFE_NAMES if name not in test_samples]
    X = X_all.loc[train_names]
    y = y_all.loc[train_names]
    X_test = X_all.loc[test_samples]
    y_test = y_all.loc[test_samples]

    # Tune key regularization-related hyperparameters with LOOCV to reduce overfitting.
    # Use fixed kernel values during search so each grid point is genuinely different.
    def build_kernel(length_scale: float, noise_level: float, constant_value: float):
        return ConstantKernel(constant_value, constant_value_bounds="fixed") * RBF(
            length_scale=length_scale,
            length_scale_bounds="fixed",
        ) + WhiteKernel(
            noise_level=noise_level,
            noise_level_bounds="fixed",
        )

    length_scale_grid = [0.3, 1.0, 3.0, 10.0]
    noise_level_grid = [1e-4, 1e-3, 1e-2, 5e-2]
    constant_value_grid = [0.3, 1.0, 3.0]
    alpha_grid = [1e-4, 1e-3, 1e-2]

    tune_loo = LeaveOneOut()
    best_params = None
    best_mse = np.inf

    print("Start GPR hyperparameter tuning (LOOCV)...")
    for length_scale in length_scale_grid:
        for noise_level in noise_level_grid:
            for constant_value in constant_value_grid:
                for alpha in alpha_grid:
                    candidate_kernel = build_kernel(length_scale, noise_level, constant_value)
                    candidate_model = GaussianProcessRegressor(
                        kernel=candidate_kernel,
                        alpha=alpha,
                        optimizer=None,
                        random_state=42,
                        normalize_y=True,
                    )
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", category=ConvergenceWarning)
                        candidate_pred = cross_val_predict(candidate_model, X, y, cv=tune_loo)
                    candidate_mse = np.mean((candidate_pred - y.values) ** 2)
                    print(
                        "  ls={:.3g}, noise={:.3g}, const={:.3g}, alpha={:.3g} -> LOOCV MSE={:.6f}".format(
                            length_scale,
                            noise_level,
                            constant_value,
                            alpha,
                            candidate_mse,
                        )
                    )
                    if candidate_mse < best_mse:
                        best_mse = candidate_mse
                        best_params = {
                            "length_scale": length_scale,
                            "noise_level": noise_level,
                            "constant_value": constant_value,
                            "alpha": alpha,
                        }

    if best_params is None:
        raise RuntimeError("Hyperparameter tuning failed: no valid parameter set found.")

    best_kernel = build_kernel(
        best_params["length_scale"],
        best_params["noise_level"],
        best_params["constant_value"],
    )
    model = GaussianProcessRegressor(
        kernel=best_kernel,
        alpha=best_params["alpha"],
        optimizer=None,
        random_state=42,
        normalize_y=True,
    )
    model.fit(X, y)
    print(f"Best params from LOOCV tuning: {best_params}, best MSE={best_mse:.6f}")
    print(f"Optimized training kernel: {model.kernel_}")

    # Use model-agnostic SHAP so the output files remain consistent with main.py.
    background_size = min(len(X), 10)
    background = shap.sample(X, background_size, random_state=42)
    explainer = shap.KernelExplainer(model.predict, background)
    shap_values = explainer.shap_values(X, nsamples=100)

    shap.summary_plot(shap_values, X, show=False)
    plt.savefig(f"{save_folder}/shap_summary_plot.png", dpi=300, bbox_inches="tight")
    plt.close()
    # Make a force plot for all training samples
    for i in range(len(X)):
        shap.force_plot(
            explainer.expected_value,
            shap_values[i, :],
            X.iloc[i, :],
            matplotlib=True,
            show=False,
        )  # type: ignore
        # Save the force plot as an image
        plt.savefig(f"{save_folder}/force_plot_sample_{X.index[i]}.png", dpi=300, bbox_inches="tight")
        plt.close()

    # Select the top 12 most influential bit features based on mean absolute SHAP value.
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    ranked_feature_indices = np.argsort(mean_abs_shap)[::-1]
    bits_to_plot = []
    for idx in ranked_feature_indices:
        feature_name = X.columns[idx]
        if feature_name.startswith("bit_"):
            bits_to_plot.append(int(feature_name.split("_")[1]))
        if len(bits_to_plot) == 12:
            break
    print(f"Top SHAP bits to plot: {bits_to_plot}")

    for bit in bits_to_plot:
        if bit >= 128:
            print(f"Skip bit {bit}: out of range for fpSize=128.")
            continue
        source_name = next((name for name in BUFFE_NAMES if bit in bit_infos[name]), None)
        if source_name is None:
            print(f"Skip bit {bit}: not found in any buffer fingerprint.")
            continue
        folder = "data/features/gpr"
        img = Draw.DrawMorganBit(mols[source_name], bit, bit_infos[source_name])
        with open(f"{folder}/bit_{bit}_structure.svg", "w") as f:
            f.write(img)
        print(f"Saved bit {bit} as SVG (from {source_name}).")
    if test_samples:
        test_pred = model.predict(X_test)
        print("Test predictions:")
        for name, pred, actual in zip(X_test.index, test_pred, y_test.values):
            print(f"{name}: predicted={pred:.6f}, actual={actual:.6f}")

    # LOOCV MSE on all samples for a less biased estimate than training error.
    loo = LeaveOneOut()
    final_kernel = build_kernel(
        best_params["length_scale"],
        best_params["noise_level"],
        best_params["constant_value"],
    )
    loo_model = GaussianProcessRegressor(
        kernel=final_kernel,
        alpha=best_params["alpha"],
        optimizer=None,
        random_state=42,
        normalize_y=True,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        loo_pred = cross_val_predict(loo_model, X_all, y_all, cv=loo)
    loocv_mse = np.mean((loo_pred - labels) ** 2)
    predicted_performances = loo_pred

    # Plot a bar plot of predicted vs actual performances
    plt.figure(figsize=(10, 6))
    x = np.arange(len(BUFFE_NAMES))
    width = 0.35
    plt.bar(x - width / 2, labels, width, label="Actual", color="tab:blue", alpha=0.7, edgecolor="black")
    plt.bar(
        x + width / 2,
        predicted_performances,
        width,
        label="Predicted (LOOCV)",
        color="tab:red",
        alpha=0.7,
        edgecolor="black",
    )
    plt.xticks(x, BUFFE_NAMES, rotation=45)
    plt.ylabel("Performance")
    plt.title("Actual vs Predicted Buffer Performances")
    plt.legend()
    # Add LOOCV MSE value as text on the plot
    plt.text(
        0.5,
        0.95,
        f"LOOCV MSE: {loocv_mse:.4f}",
        transform=plt.gca().transAxes,
        ha="center",
        fontsize=12,
        bbox=dict(facecolor="white", alpha=0.5, edgecolor="black"),
    )
    plt.tight_layout()
    plt.savefig(f"{save_folder}/predicted_vs_actual.png", dpi=300, bbox_inches="tight")
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.close()
