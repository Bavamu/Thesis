import matplotlib.pyplot as plt
import pandas as pd
import os
import xgboost
import joblib

import Classification.Boosting.shapely as shapely

def beeswarm_shap(ax, shap_values, class_index, variable_indices:tuple):
    imin, imax = variable_indices
    shapely.plots.beeswarm(shap_values[:, imin:imax, class_index], ax=ax, plot_size=None)

    class_labels = {0: "Outside", 1: "Periphery", 2: "Core"}
    ax.set_title(f"SHAP {class_labels[class_index]}")


# Load SHAP values
model_path = "/nethome/6281281/Thesis/Results/Classification/XGBoost/2026-01-28_12:32:30_test/"

shap_values = joblib.load(os.path.join(model_path, "shap_values.joblib")) # Shape: (n_samples, n_variables, n_classes (3))

for cl in range(3):
    fig, ax = plt.subplots(figsize=(8, 6))
    beeswarm_shap(ax, shap_values, cl, (0, 4))
    fig.tight_layout()
    fig.savefig(f"{model_path}shapely_inside_eddy={cl}.jpg", dpi=300)