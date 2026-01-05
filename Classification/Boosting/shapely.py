#import numpy as np
import matplotlib.pyplot as plt
import xarray as xr
import os
#import xgboost
import joblib

import shap

import sys
sys.path.insert(1, '/nethome/6281281/Thesis/Classification')
from functions_ml import train_test_split, get_accuracy, get_accuracy_hyperparameter, grid_search, acc_hyperparameter_plot, saver
sys.path.insert(2, '/nethome/6281281/Thesis/')
from variable_plot_settings import plot_settings_variables

## Data preprocessing
load_folder = '/nethome/6281281/Thesis/Data'

#variables = ['dudx_linear', 'dvdx_linear', 'dudy_linear','dvdy_linear', 'T', 'S', 'zoo2', 'zoo', 'alk', 'bfe', 'caco3', 'chl', 'dchl', 'dfe', 'dic', 'doc', 'dsi', 'fe', 'goc', 'gsi', 'nchl', 'nfe', 'nh4', 'no3', 'nppv', 'o2', 'par', 'ph', 'phy2', 'phyc', 'phy', 'po4', 'poc', 'sfe']
variables = ['dudx_linear', 'dvdx_linear', 'dudy_linear','dvdy_linear']

model_path = "/nethome/6281281/Thesis/Results/Classification/XGBoost/2026-01-02_16:32:58/"
model = joblib.load(os.path.join(model_path, "model.joblib"))

# Real data
N_total = 339145920
N_peri = 1575188
N_core = 3794968
df = xr.open_mfdataset(os.path.join(load_folder, 'particles_2019-01-01.zarr')).to_dask_dataframe().dropna(how='any')


# Test data
# N_total = 4320
# N_peri = 1237
# N_core = 1464
# df = xr.open_mfdataset(os.path.join(load_folder, 'ds_test_ML.zarr')).to_dask_dataframe().dropna(how='any')

# Drop unwanted columns from df
columns_to_drop = ['trajectory', 'obs']  # adjust as needed
df = df.drop(columns=[col for col in columns_to_drop if col in df.columns]) 
X_train, X_test, Y_train, Y_test = train_test_split(df, variables, (0.75, 0.25), n_peri=N_peri, n_core=N_core, N=N_total) 
X_test, Y_test = X_test.compute(), Y_test.compute()
del df 

#X_br = shap.utils.sample(X_test[variables], 100) # Background distribution

explainer = shap.TreeExplainer(model)
shap_values = explainer(X_test[variables]) # Shape: (n_samples, n_variables, n_classes (3))

# Get shap values directly from xgboost model
# n_jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
# shap_values = model.predict(X_test[variables], pred_contribs=True, n_jobs=n_jobs)

var_symbols = [plot_settings_variables[var].get_symbol() for var in variables]
shap_values.feature_names = var_symbols

# Separate plots for each class
for cl in range(3):
    fig, ax = plt.subplots(figsize=(8, 6))
    shap.plots.beeswarm(shap_values[:, :, cl], ax=ax, plot_size=None)
    fig.tight_layout()
    fig.savefig(f"{model_path}shapely_inside_eddy={cl}.jpg", dpi=300)
# fig, ax = plt.subplots(figsize=(8, 6))
# shap.plots.beeswarm(shap_values[:, :, 1], ax=ax, plot_size=None)  # For class 1
# fig.tight_layout()
# fig.savefig(f"{model_path}shapely.png", dpi=300)


