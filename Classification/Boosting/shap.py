#import numpy as np
import matplotlib.pyplot as plt
import xarray as xr
import pandas as pd
import os
import xgboost
import joblib

import shap

import sys
sys.path.insert(1, '/nethome/6281281/Thesis/Classification')
from functions_ml import train_test_split, get_accuracy, get_accuracy_hyperparameter, grid_search, acc_hyperparameter_plot, saver
#sys.path.insert(2, '/nethome/6281281/Thesis/')
#from functions import VariableLabelFormatter

variable_settings = pd.read_csv("/nethome/6281281/Thesis/variables.csv", sep=";").fillna("")
variable_settings.set_index('variable_name', inplace=True)

## Load model
#------------------------------------------------------------------------------------------------------
# Model trained on real data
model_path = "/nethome/6281281/Thesis/Results/Classification/XGBoost/2026-01-15_14:43:00/"
model = joblib.load(os.path.join(model_path, "model.joblib"))

# Model trained on test data
# model_path = "/nethome/6281281/Thesis/Results/Classification/XGBoost/2026-01-28_12:32:30_test/"
# model = joblib.load(os.path.join(model_path, "model.joblib"))

## Preprocessed Parquet data loading
#------------------------------------------------------------------------------------------------------
# Real data
load_folder = '/nethome/6281281/Thesis/Data/'
variables = ['conservative_temperature', 'absolute_salinity', 'zoo_meso', 'zoo_micro', 'alka', 'Fe_big', 'CaCO3', 'CHL', 'dia_chl', 'dia_Fe','DIC', 'DOC', 'dia_Si', 'Fe', 'GOC', 'GSI', 'CHL_nano', 'nanophyto_Fe', 'NH4', 'NO3', 'PP', 'O2', 'PAR', 'PH', 'dia', 'phyto', 'nanophyto', 'PO4', 'POC', 'Fe_small']
df = pd.read_parquet(os.path.join(load_folder, 'obs_preprocessed_2020-01-01.parquet'))
train_test_ratio = (0.75, 0.25)
X_train, X_val, Y_train, Y_val = train_test_split(df, train_test_ratio, variables)
del df, X_train, Y_train

# Test
# load_folder = '/nethome/6281281/Thesis/Data/'
# variables = ['conservative_temperature', 'absolute_salinity', 'zoo_meso', 'zoo_micro', 'alka', 'Fe_big', 'CaCO3', 'CHL', 'dia_chl', 'dia_Fe','DIC', 'DOC', 'dia_Si', 'Fe', 'GOC', 'GSI', 'CHL_nano', 'nanophyto_Fe', 'NH4', 'NO3', 'PP', 'O2', 'PAR', 'PH', 'dia', 'phyto', 'nanophyto', 'PO4', 'POC', 'Fe_small']
# df = pd.read_parquet(os.path.join(load_folder, 'obs_test_2020-01-01.parquet'))
# train_test_ratio = (0.75, 0.25)
# X_train, X_val, Y_train, Y_val = train_test_split(df, train_test_ratio, variables)

#------------------------------------------------------------------------------------------------------

#X_br = shap.utils.sample(X_test[variables], 100) # Background distribution

## Gives error
explainer = shap.TreeExplainer(model)
shap_values = explainer(X_val[variables]) # Shape: (n_samples, n_variables, n_classes (3))

#shap_values = explainer(X_train[variables])

## Get shap values directly from xgboost model (doesn't work with sklearn wrapper)
# n_jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
# shap_values = model.predict(X_val[variables], pred_contribs=True, n_jobs=n_jobs)

var_symbols = []
for ii, var in enumerate(variables):
    symbol = "${}$".format(variable_settings.loc[var, 'symbol'])
    match symbol:
        case "$$": var_symbols.append(var)
        case _: var_symbols.append(symbol)

shap_values.feature_names = var_symbols

# Save shap_values to model_path
joblib.dump(shap_values, os.path.join(model_path, "shap_values.joblib"))


# Separate plots for each class
# for cl in range(3):
#     fig, ax = plt.subplots(figsize=(8, 6))
#     shap.plots.beeswarm(shap_values[:, :, cl], ax=ax, plot_size=None)
#     fig.tight_layout()
#     fig.savefig(f"{model_path}shapely_inside_eddy={cl}.jpg", dpi=300)
# fig, ax = plt.subplots(figsize=(8, 6))
# shap.plots.beeswarm(shap_values[:, :, 1], ax=ax, plot_size=None)  # For class 1
# fig.tight_layout()
# fig.savefig(f"{model_path}shapely.png", dpi=300)


