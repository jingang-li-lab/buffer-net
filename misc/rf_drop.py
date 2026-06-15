import numpy as np
import os
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import Draw
import shap
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from data import buffer_dataset

save_folder = "data/rf_drop"
os.makedirs(save_folder, exist_ok=True)
os.makedirs(os.path.join(save_folder, "features"), exist_ok=True)
os.makedirs(os.path.join(save_folder, "plots"), exist_ok=True)

if __name__ == "__main__":
    # 1. 提取维度为1024的特征
    X_all, y_all, bit_infos, buffer_properties = buffer_dataset(radius=2, feature_size=1024)
    mols = {name: Chem.MolFromSmiles(d.smiles) for d in buffer_properties for name in [d.name]}

    # 保存原始的1024特征数据
    X_all.to_csv(os.path.join(save_folder, "buffer_features.csv"), index=True)

    buffer_names = [d.name for d in buffer_properties]
    labels = y_all.tolist()

    # 2. 第一次训练和SHAP分析
    model = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=3)
    model.fit(X_all, y_all)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_all)

    shap.summary_plot(shap_values, X_all, show=False)
    plt.savefig(f"{os.path.join(save_folder, 'plots')}/shap_summary_plot.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 获取每个特征的绝对SHAP平均值以评估重要性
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
        try:
            img = Draw.DrawMorganBit(mols[source_name], bit, bit_infos[source_name])
            with open(f"{folder}/bit_{bit}_structure.svg", "w") as f:
                f.write(img)
            print(f"Saved bit {bit} as SVG (from {source_name}).")
        except Exception as e:
            print(f"Failed to save bit {bit}: {e}")

    # 3. 剔除不重要的特征 (这里直接过滤掉平均SHAP重要性为0的特征)
    important_feature_mask = mean_abs_shap > 0
    X_reduced = X_all.loc[:, important_feature_mask]
    print(f"Reduced features from {X_all.shape[1]} to {X_reduced.shape[1]}")
    
    # 保存被缩减后的特征文件
    X_reduced.to_csv(os.path.join(save_folder, "buffer_features_reduced.csv"), index=True)

    # 4. 使用筛选后的重要特征再进行一次 LOO 评估预测
    loo = LeaveOneOut()
    loo_model = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=5)
    predicted_performances = cross_val_predict(loo_model, X_reduced, y_all, cv=loo)
    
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
