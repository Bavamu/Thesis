#import numpy as np
import matplotlib.pyplot as plt
import xarray as xr
import os
import pandas as pd
#import xgboost
import joblib

from sklearn.inspection import permutation_importance

import sys
sys.path.insert(1, '/nethome/6281281/Thesis/Classification')
from functions_ml import train_test_split, get_accuracy, get_accuracy_hyperparameter, grid_search, acc_hyperparameter_plot, saver
sys.path.insert(2, '/nethome/6281281/Thesis/')
from variable_plot_settings import plot_settings_variables


## Data preprocessing

# Real data
# load_folder = '/storage/shared/oceanparcels/output_data/data_Arjen/'

# variables = ['T', 'S', 'zoo2', 'zoo', 'alk', 'bfe', 'caco3', 'chl', 'dchl', 'dfe', 'dic', 'doc', 'dsi', 'fe', 'goc', 'gsi', 'nchl', 'nfe', 'nh4', 'no3', 'nppv', 'o2', 'par', 'ph', 'phy2', 'phyc', 'phy', 'po4', 'poc', 'sfe']
# model_path = "/nethome/6281281/Thesis/Results/Classification/XGBoost/2026-01-01_16:32:58/"
# model = joblib.load(os.path.join(model_path, "model.joblib"))
# N_total = 339145920
# N_peri = 1575188
# N_core = 3794968
# df = xr.open_mfdataset(os.path.join(load_folder, 'particles_2019-01-01.zarr')).to_dask_dataframe().dropna(how='any')


# Test data
load_folder = '/nethome/6281281/Thesis/Data'
variables = ['dudx_linear', 'dvdx_linear', 'dudy_linear','dvdy_linear']

model_path = "/nethome/6281281/Thesis/Results/Classification/XGBoost/2026-01-02_14:50:57/"
model = joblib.load(os.path.join(model_path, "model.joblib"))

N_total = 4320
N_peri = 1237
N_core = 1464
df = xr.open_mfdataset(os.path.join(load_folder, 'ds_test_ML.zarr')).to_dask_dataframe().dropna(how='any')

# Drop unwanted columns from df
columns_to_drop = ['trajectory', 'obs']  # adjust as needed
df = df.drop(columns=[col for col in columns_to_drop if col in df.columns]) 
X_train, X_test, Y_train, Y_test = train_test_split(df, variables, (0.75, 0.25), n_peri=N_peri, n_core=N_core, N=N_total) 
X_test, Y_test = X_test.compute(), Y_test.compute()
del df 


result = permutation_importance(
    model, X_test[variables], Y_test, n_repeats=10, random_state=42, n_jobs=int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
)

sorted_importances_idx = result.importances_mean.argsort()
importances = pd.DataFrame(
    result.importances[sorted_importances_idx].T,
    columns=X_test[variables].columns[sorted_importances_idx],
)
ax = importances.plot.box(vert=False, whis=10)
ax.set_title("Permutation Importances (test set)")
ax.axvline(x=0, color="k", linestyle="--")
ax.set_xlabel("Decrease in accuracy score")
ax.figure.tight_layout()

ax.figure.savefig(os.path.join(model_path, "permutation_importance.png"), dpi=300)


