import numpy as np
import os
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import Draw
import shap
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from data import buffer_dataset

save_folder = "data/gpr"
os.makedirs(save_folder, exist_ok=True)
os.makedirs(os.path.join(save_folder, "features"), exist_ok=True)
os.makedirs(os.path.join(save_folder, "plots"), exist_ok=True)

if __name__ == "__main__":
    X_all, y_all, bit_infos, buffer_properties = buffer_dataset(radius=2, feature_size=32)
    mols = {name: Chem.MolFromSmiles(d.smiles) for d in buffer_properties for name in [d.name]}

    # Save the table X_all as a CSV file for reference
    X_all.to_csv(os.path.join(save_folder, "buffer_features.csv"), index=True)

    buffer_names = [d.name for d in buffer_properties]
    labels = y_all.tolist()

    # Define a simpler isotropic GPR kernel
    # By using a single length_scale, we prevent overfitting on small datasets
    kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
        length_scale=1.0, 
        length_scale_bounds=(1e-2, 1e2), 
        nu=1.5
    )
    
    # We use alpha=0.05 for regularization (equivalent to adding WhiteKernel variance 
    # directly to the diagonal of the kernel matrix) to prevent strict interpolation.
    model = GaussianProcessRegressor(
        kernel=kernel, 
        alpha=0.05,
        n_restarts_optimizer=10, 
        normalize_y=True, 
        random_state=42
    )
    model.fit(X_all, y_all)

    # Use KernelExplainer for GPR
    explainer = shap.KernelExplainer(model.predict, shap.kmeans(X_all, 10))
    shap_values = explainer.shap_values(X_all)

    shap.summary_plot(shap_values, X_all, show=False)
    plt.savefig(f"{os.path.join(save_folder, 'plots')}/shap_summary_plot.png", dpi=300, bbox_inches="tight")
    plt.close()
    
    # Make a force plot for all training samples
    expected_value = explainer.expected_value
    if isinstance(expected_value, (list, np.ndarray)):
        expected_value = expected_value[0]

    # Select the top 12 most influential bit features based on mean absolute SHAP value.
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    ranked_feature_indices = np.argsort(mean_abs_shap)[::-1]
    bits_to_plot = []
    for idx in ranked_feature_indices:
        feature_name = X_all.columns[idx]
        if feature_name.startswith("bit_"):
            bits_to_plot.append(int(feature_name.split("_")[1]))
        if len(bits_to_plot) == 12:
            break
    print(f"Top SHAP bits to plot: {bits_to_plot}")
    for bit in bits_to_plot:
        source_name = next((name for name in buffer_names if bit in bit_infos[name]), None)
        if source_name is None:
            print(f"Skip bit {bit}: not found in any buffer fingerprint.")
            continue
        folder = os.path.join(save_folder, "features")
        img = Draw.DrawMorganBit(mols[source_name], bit, bit_infos[source_name])
        with open(f"{folder}/bit_{bit}_structure.svg", "w") as f:
            f.write(img)
        print(f"Saved bit {bit} as SVG (from {source_name}).")
    
    loo = LeaveOneOut()
    loo_model = GaussianProcessRegressor(
        kernel=kernel, 
        alpha=0.05,
        n_restarts_optimizer=10, 
        normalize_y=True, 
        random_state=42
    )
    predicted_performances = cross_val_predict(loo_model, X_all, y_all, cv=loo)
    
    plt.figure(figsize=(10, 6))
    x = np.arange(len(buffer_names))
    width = 0.35
    plt.bar(x - width/2, labels, width, label="Actual", color="tab:blue", alpha=0.7, edgecolor="black")
    plt.bar(x + width/2, predicted_performances, width, label="Predicted (LOO)", color="tab:red", alpha=0.7, edgecolor="black")
    plt.xticks(x, buffer_names, rotation=45)
    plt.ylabel("Performance")
    plt.title("Actual vs Predicted Buffer Performances")
    plt.legend()
    mse = np.mean((predicted_performances - labels) ** 2)
    plt.text(0.5, 0.95, f"LOO MSE: {mse:.2e}", transform=plt.gca().transAxes, ha="center", fontsize=12, bbox=dict(facecolor="white", alpha=0.5, edgecolor="black"))
    plt.tight_layout()
    plt.savefig(f"{os.path.join(save_folder, 'plots')}/predicted_vs_actual.png", dpi=300, bbox_inches="tight")
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.close()
