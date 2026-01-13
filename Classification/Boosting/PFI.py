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


variables = ['T', 'S', 'zoo2', 'zoo', 'alk', 'bfe', 'caco3', 'chl', 'dchl', 'dfe', 'dic', 'doc', 'dsi', 'fe', 'goc', 'gsi', 'nchl', 'nfe', 'nh4', 'no3', 'nppv', 'o2', 'par', 'ph', 'phy2', 'phyc', 'phy', 'po4', 'poc', 'sfe']


### Data preprocessing
## Preprocessed data loading
#------------------------------------------------------------------------------------------------------

# Real data
load_folder = '/nethome/6281281/Thesis/Data/'
variables = ['zoo_meso', 'zoo_micro', 'alka', 'dia_Fe', 'CaCO3', 'CHL', 'dia_chl', 'dia_Fe2','DIC', 'DOC', 'dia_Si', 'Fe', 'GOC', 'GSI', 'CHL_nano', 'nanophyto_Fe', 'NH4', 'NO3', 'PP', 'O2', 'PAR', 'PH', 'dia', 'phyto', 'nanophyto', 'PO4', 'POC', 'Fe_small']
df = pd.read_parquet(os.path.join(load_folder, 'preprocessed_2020-01-01.parquet'))
train_test_ratio = (0.75, 0.25)
X_train, X_val, Y_train, Y_val = train_test_split(df, train_test_ratio, variables)
del df

model_path = "/nethome/6281281/Thesis/Results/Classification/XGBoost/2026-01-13_13:45:53"
model = joblib.load(os.path.join(model_path, "model.joblib"))

# Test
# load_folder = '/nethome/6281281/Thesis/Data/'
# variables = ['zoo_meso', 'zoo_micro', 'alka', 'dia_Fe', 'CaCO3', 'CHL', 'dia_chl', 'dia_Fe2','DIC', 'DOC', 'dia_Si', 'Fe', 'GOC', 'GSI', 'CHL_nano', 'nanophyto_Fe', 'NH4', 'NO3', 'PP', 'O2', 'PAR', 'PH', 'dia', 'phyto', 'nanophyto', 'PO4', 'POC', 'Fe_small']
# df = pd.read_parquet(os.path.join(load_folder, 'preprocessed_test_ML.parquet'))

# train_test_ratio = (0.75, 0.25)
# _, X_val, _, Y_val = train_test_split(df, train_test_ratio, variables)
# del df

# model_path = "/nethome/6281281/Thesis/Results/Classification/XGBoost/2026-01-02_14:50:57/"
# model = joblib.load(os.path.join(model_path, "model.joblib"))

#------------------------------------------------------------------------------------------------------
### Machine learning

result = permutation_importance(
    model, X_val[variables], Y_val, n_repeats=100, random_state=42, n_jobs=int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
)

sorted_importances_idx = result.importances_mean.argsort()
importances = pd.DataFrame(
    result.importances[sorted_importances_idx].T,
    columns=X_val[variables].columns[sorted_importances_idx],
)
ax = importances.plot.box(vert=False, whis=10)
ax.set_title("Permutation Importances (validation set)")
ax.axvline(x=0, color="k", linestyle="--")
ax.set_xlabel("Decrease in accuracy score")
ax.figure.tight_layout()

ax.figure.savefig(os.path.join(model_path, "permutation_importance.png"), dpi=300)


