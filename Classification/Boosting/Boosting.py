# Script to train a boosting classifier given a specific set of hyperparameters.
import xarray as xr
import os
import pandas as pd

import sys
sys.path.insert(1, '/nethome/6281281/Thesis/Classification')
from functions_ml import train_test_split, get_accuracy, saver

from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import log_loss

variables = ['conservative_temperature', 'absolute_salinity', 'zoo_meso', 'zoo_micro', 'alka', 'dia_Fe', 'CaCO3', 'CHL', 'dia_chl', 'dia_Fe2','DIC', 'DOC', 'dia_Si', 'Fe', 'GOC', 'GSI', 'CHL_nano', 'nanophyto_Fe', 'NH4', 'NO3', 'PP', 'O2', 'PAR', 'PH', 'dia', 'phyto', 'nanophyto', 'PO4', 'POC', 'Fe_small']


# Real data
load_folder = '/nethome/6281281/Thesis/Data/'
variables = ['conservative_temperature', 'absolute_salinity', 'zoo_meso', 'zoo_micro', 'alka', 'dia_Fe', 'CaCO3', 'CHL', 'dia_chl', 'dia_Fe2','DIC', 'DOC', 'dia_Si', 'Fe', 'GOC', 'GSI', 'CHL_nano', 'nanophyto_Fe', 'NH4', 'NO3', 'PP', 'O2', 'PAR', 'PH', 'dia', 'phyto', 'nanophyto', 'PO4', 'POC', 'Fe_small']
df = pd.read_parquet(os.path.join(load_folder, 'obs_preprocessed_2020-01-01.parquet'))
train_test_ratio = (0.75, 0.25)
X_train, X_val, Y_train, Y_val = train_test_split(df, train_test_ratio, variables)
del df

# Test
# load_folder = '/nethome/6281281/Thesis/Data/'
# variables = ['conservative_temperature', 'absolute_salinity']
# df = pd.read_parquet(os.path.join(load_folder, 'obs_test_2020-01-01.parquet'))
# train_test_ratio = (0.75, 0.25)
# X_train, X_val, Y_train, Y_val = train_test_split(df, train_test_ratio, variables)

param = {
        'objective': 'multi:softprob',
        'num_class': 3,
        'eval_metric': 'mlogloss',
        'max_depth': 9,
        'n_estimators': 1428,
        'colsample_bytree': 0.8420682026174398,
        'eta': 0.054011719000642104,
        'reg_lambda': 15.831881297525936,
        "tree_method": "hist",  # use "gpu_hist" if available
        "n_jobs": int(os.environ.get("SLURM_CPUS_PER_TASK", 1)),
        "random_state": 26,
        }

clf = XGBClassifier(**param)

results_classification_folder = '/nethome/6281281/Thesis/Results/Classification/'
Saver = saver(results_classification_folder, model_type='XGBoost')

clf.fit(
        X_train, Y_train,
        verbose=False,
                        )

accuracy = get_accuracy(clf, X_val[variables], Y_val)

Saver.save_model(clf)
Saver.save_hp(param, accuracy=accuracy)

