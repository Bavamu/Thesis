#import numpy as np
import matplotlib.pyplot as plt
import xarray as xr
import os
from pathlib import Path
import pandas as pd
import xgboost
import joblib

from sklearn.inspection import permutation_importance

import sys
project_root = Path(__file__).absolute().parents[2]
sys.path.insert(0, str(project_root))

from functions import load_obs_dataset
from Classification.functions_ml import splitter, get_accuracy, get_accuracy_hyperparameter, grid_search, acc_hyperparameter_plot




### Data preprocessing
## Preprocessed data loading
#------------------------------------------------------------------------------------------------------
test = False

base_path = project_root / "Results" / "Classification" / "XGBoost"

model_paths = ["NotRegridded/EqualClassPerTime/trained_models/2026-05-02_21_10_37_XGB_seed=42",
               "NotRegridded/EqualClassPerTime/trained_models/2026-05-05_10_45_51_XGB_seed=26",
               "NotRegridded/EqualClassPerTime/trained_models/2026-05-05_10_46_03_XGB_seed=37",
               "NotRegridded/EqualClassPerTime/trained_models/2026-05-05_10_46_16_XGB_seed=78",
               "NotRegridded/EqualClassPerTime/trained_models/2026-05-05_10_46_28_XGB_seed=93",
               ]

#model_paths = ["NotRegridded/EqualClassPerTime/trained_models/2026-05-25_11_17_44_sel_vars_XGB_seed=42",
            #    "NotRegridded/EqualClassPerTime/trained_models/2026-05-25_11_17_53_sel_vars_XGB_seed=26",
            #    "NotRegridded/EqualClassPerTime/trained_models/2026-05-25_11_18_01_sel_vars_XGB_seed=37",
            #    "NotRegridded/EqualClassPerTime/trained_models/2026-05-25_11_18_10_sel_vars_XGB_seed=78",
            #    "NotRegridded/EqualClassPerTime/trained_models/2026-05-25_11_18_19_sel_vars_XGB_seed=93",
            #    "Regridded/EqualClassPerTime/trained_models/2026-05-25_11_17_02_sel_vars_XGB_seed=42",
            #    "Regridded/EqualClassPerTime/trained_models/2026-05-25_11_17_10_sel_vars_XGB_seed=26",
            #    "Regridded/EqualClassPerTime/trained_models/2026-05-25_11_17_19_sel_vars_XGB_seed=37",
            #    "Regridded/EqualClassPerTime/trained_models/2026-05-25_11_17_27_sel_vars_XGB_seed=78",
            #    "Regridded/EqualClassPerTime/trained_models/2026-05-25_11_17_36_sel_vars_XGB_seed=93",
            #   ]

## Dataset 
regridded = [False, False, False, False, False]#True, True,True,True] # Whether the dataset was regridded or not. This parameter is only used to save the model to the correct folder
sampling_strategy = ["equal class per time"] * len(model_paths) 
#cv_strategy = "StratifiedKFold" #"StratifiedKFold" or "TemporalStratifiedKFold". This parameter is only used to save the model to the correct folder

variables = ['conservative_temperature', 'absolute_salinity', 'zoo_meso', 'zoo_micro', 'alka', 'Fe_big', 'CaCO3', 'CHL', 'dia_chl', 'dia_Fe','DIC', 'DOC', 'dia_Si', 'Fe', 'GOC', 'GSI', 'CHL_nano', 'nanophyto_Fe', 'NH4', 'NO3', 'PP', 'O2', 'PAR', 'PH', 'dia', 'phyto', 'nanophyto', 'PO4', 'POC', 'Fe_small']
#variables = ["phyto", "zoo_meso", "GOC", "POC", "NO3", "PAR", "alka", "O2", "conservative_temperature", "absolute_salinity"]

## Machine learning
# Train-test split
train_test_ratio = (0.75, 0.25)

n_trials = 100 # Number of PFI trials 

#------------------------------------------------------------------------------------------------------
### Execution
## Data preprocessing
for _path, _regrid, _sampling in zip(model_paths, regridded, sampling_strategy):
    print(f"Processing model: {_path}")
    res_folder = base_path / _path

    model = xgboost.XGBClassifier()
    # Problem: XGBClassifier trained with libxgboost v. 3.1.2, which causes "AttributeError: 'XGBClassifier' object has no attribute '_estimator_type'" when trying to save the model with joblib, because XGBClassifier does not have the attribute "_estimator_type" that is required for sklearn classifiers.
    # Solution below is a hack and should be removed if models trained with xgboost >= v.3.1.3 
    model._estimator_type = "classifier"
    model.load_model(res_folder / "model.json")

    df = load_obs_dataset(root_folder=project_root, regrid=_regrid, sampling_strategy=_sampling, date="2020-01-01")

    if test:
            df = df.sample(n=1000, random_state=42)
            n_trials = 2

    X_train, X_val, Y_train, Y_val = splitter.split(df, train_test_ratio, _sampling)
    del df
    del X_train, Y_train

    # Default random state is 42
    result = permutation_importance(
        model, X_val[variables], Y_val, n_repeats=n_trials, random_state=42, n_jobs=13)
    

    sorted_importances_idx = result.importances_mean.argsort()
    importances = pd.DataFrame(
        result.importances[sorted_importances_idx].T,
        columns=X_val[variables].columns[sorted_importances_idx],
    )

    file_name = "permutation_importances_TEST.csv" if test else "permutation_importances.csv"
    importances.to_csv(res_folder / file_name, index=False)

# model_path = "/nethome/6281281/Thesis/Results/Classification/XGBoost/2026-01-27_12:51:48/"
# model = joblib.load(os.path.join(model_path, "model.joblib"))



