import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import Draw
import shap
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.linear_model import ElasticNet, ElasticNetCV
from sklearn.base import clone
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from data import buffer_dataset

model = "XGBoost"  # Options: "random_forest", "XGBoost", "SVR", "GPR", "elastic_net"

feature_size = 32
save_folder = f"data/formal/{model.lower()}_{feature_size}"
os.makedirs(save_folder, exist_ok=True)
os.makedirs(os.path.join(save_folder, "features"), exist_ok=True)
os.makedirs(os.path.join(save_folder, "plots"), exist_ok=True)

if __name__ == "__main__":
    X_all, y_all, bit_infos, buffer_properties = buffer_dataset(radius=2, feature_size=feature_size)
    mols = {name: Chem.MolFromSmiles(d.smiles) for d in buffer_properties for name in [d.name]}

    # Normalize each column; keep zero-variance columns as 0
    for col in X_all.columns:
        col_min, col_max = X_all[col].min(), X_all[col].max()
        if col_max != col_min:
            X_all[col] = (X_all[col] - col_min) / (col_max - col_min)

    # Detect whether X_all contains any nan values
    if X_all.isnull().values.any():
        print("Warning: X_all contains NaN values. Filling with zeros.")
        X_all = X_all.fillna(0)

    buffer_names = [d.name for d in buffer_properties]
    labels = y_all.tolist()

    if model == "random_forest":
        model = RandomForestRegressor(
            n_estimators=200, random_state=42, max_depth=5)
        model.fit(X_all, y_all)
    elif model == "XGBoost":
        from xgboost import XGBRegressor
        model = XGBRegressor(n_estimators=100, random_state=42, max_depth=5)
        model.fit(X_all, y_all)
    elif model == "SVR":
        model = SVR(epsilon=1e-3)
        model.fit(X_all, y_all)
    elif model == "GPR":
        from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
        kernel = ConstantKernel() * Matern(nu=2.5) + WhiteKernel()
        model = GaussianProcessRegressor(kernel=kernel, alpha=1e-1, n_restarts_optimizer=5, normalize_y=True)
        model.fit(X_all, y_all)
    elif model == "elastic_net":
        cv_model = ElasticNetCV(l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9, 1.0], alphas=np.logspace(-6, 0, 50), cv=LeaveOneOut(), random_state=42)
        cv_model.fit(X_all, y_all)
        model = ElasticNet(alpha=cv_model.alpha_, l1_ratio=cv_model.l1_ratio_, random_state=42)
        model.fit(X_all, y_all)
        print(f"ElasticNetCV best alpha={cv_model.alpha_:.2e}, l1_ratio={cv_model.l1_ratio_}")
    else:
        raise ValueError(f"Unsupported model: {model}")

    if isinstance(model, (SVR, GaussianProcessRegressor, ElasticNet)):
        explainer = shap.KernelExplainer(model.predict, X_all)
        shap_values = explainer.shap_values(X_all)
    else:
        explainer = shap.Explainer(model)
        shap_values = explainer.shap_values(X_all) # type: ignore

    shap.summary_plot(shap_values, X_all, show=False)
    plt.savefig(f"{os.path.join(save_folder, "plots")}/shap_summary_plot.png", dpi=300, bbox_inches="tight")
    plt.close()

    X_chemical = X_all[[col for col in X_all.columns if col.startswith("bit_")]]
    X_thermal = X_all[[col for col in X_all.columns if not col.startswith("bit_")]]

    shap.summary_plot(shap_values[:, :X_chemical.shape[1]], X_chemical, show=False)
    plt.savefig(f"{os.path.join(save_folder, "plots")}/shap_summary_chemical.png", dpi=300, bbox_inches="tight")
    plt.close()

    shap.summary_plot(shap_values[:, X_chemical.shape[1]:], X_thermal, show=False)
    plt.savefig(f"{os.path.join(save_folder, "plots")}/shap_summary_thermal.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Plot predict vs actual without loo
    predicted = model.predict(X_all)
    plt.figure(figsize=(10, 6))
    x = np.arange(len(buffer_names))
    width = 0.35
    plt.bar(x - width/2, labels, width, label="Actual", color="tab:blue", alpha=0.7, edgecolor="black")
    plt.bar(x + width/2, predicted, width, label="Predicted", color="tab:red", alpha=0.7, edgecolor="black")
    plt.xticks(x, buffer_names, rotation=45)
    plt.ylabel("Performance")
    plt.title("Actual vs Predicted Buffer Performances")
    plt.legend()
    mse = np.mean((predicted - labels) ** 2)
    plt.text(0.5, 0.95, f"MSE: {mse:.2e}", transform=plt.gca().transAxes, ha="center", fontsize=12, bbox=dict(facecolor="white", alpha=0.5, edgecolor="black"))
    plt.tight_layout()
    plt.savefig(f"{os.path.join(save_folder, "plots")}/predicted_vs_actual_no_loo.png", dpi=300, bbox_inches="tight")
    plt.close()

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    ranked_feature_indices = np.argsort(mean_abs_shap)[::-1]
    bits_to_plot = []
    for idx in ranked_feature_indices:
        feature_name = X_all.columns[idx]
        if feature_name.startswith("bit_"):
            bits_to_plot.append(int(feature_name.split("_")[1]))
        if len(bits_to_plot) == 32:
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
    loo_model = clone(model)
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
    mae = np.mean(np.abs(predicted_performances - labels))
    plt.text(0.5, 0.95, f"LOO MSE: {mse:.2e}", transform=plt.gca().transAxes, ha="center", fontsize=12, bbox=dict(facecolor="white", alpha=0.5, edgecolor="black"))
    plt.text(0.5, 0.90, f"LOO MAE: {mae:.2e}", transform=plt.gca().transAxes, ha="center", fontsize=12, bbox=dict(facecolor="white", alpha=0.5, edgecolor="black"))
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig(f"{os.path.join(save_folder, "plots")}/predicted_vs_actual.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Save SHAP data
    np.savez(os.path.join(save_folder, "shap_values.npz"), shap_values=shap_values, feature_names=X_all.columns.values, buffer_names=buffer_names)
    # Save all X, Y and Y_hat to a CSV file for reference
    data = pd.DataFrame(X_all)
    data["Actual"] = y_all
    data["Predicted"] = predicted
    data["LOO_Predicted"] = predicted_performances
    data.to_csv(os.path.join(save_folder, "data.csv"), index=True)
