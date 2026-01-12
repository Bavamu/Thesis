#Optuna settings
import xarray as xr
import os
import numpy as np
import matplotlib.pyplot as plt

import optuna
from optuna.visualization.matplotlib import plot_param_importances
from optuna.visualization.matplotlib import plot_slice
#import logging

import sys
sys.path.insert(1, '/nethome/6281281/Thesis/Classification')
from functions_ml import train_test_split, get_accuracy, saver

from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold

"""
In the optimize_hyperparameters function, the 'objective' in the param dictionary refers to the XGBoost model's internal loss 
function used during training (here, 'multi:softprob' for multiclass classification). The "scoring" criterion 
(used in cross_val_score as 'neg_log_loss') is the metric Optuna uses to evaluate and compare different hyperparameter sets 
during optimization."""
def optimize_hyperparameters(X_train, y_train, X_test, y_test, n_trials=50, cv_folds: int=None):

    if cv_folds:
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    # Optuna Objective XGB
    def objective(trial):
        param = {
            'objective': 'multi:softprob',
            'num_class': 3,
            'eval_metric': 'mlogloss',
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'n_estimators': trial.suggest_int('n_estimators', 500, 1500),
            'colsample_bytree': trial.suggest_float("colsample_bytree", 0.6, 1.0),
            'eta': trial.suggest_float('eta', 0.01, 0.1),
            'reg_lambda': trial.suggest_float("reg_lambda", 1, 20),
            "tree_method": "hist",  # use "gpu_hist" if available
            "n_jobs": 1,
            "random_state": 42,
        }

        clf = XGBClassifier(**param)
        
        if cv_folds:
            #score = -cross_val_score(clf, X_train, y_train, cv=cv_folds, scoring='neg_log_loss').mean() 
            score = -cross_val_score(clf, X_train, y_train, cv=cv, scoring='neg_log_loss').mean()
        else: 
            clf.fit(
                    X_train, y_train,
                    verbose=False,
                )
            proba = clf.predict_proba(X_test)
            score = log_loss(y_test, proba, labels=[0, 1, 2])
        return score

    # Not specifying a sampler will result in default sample being used (TPE)
    study = optuna.create_study(
        study_name='XGBoost_optimization', 
        direction='minimize')
    study.optimize(objective, n_trials=n_trials, n_jobs=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)), timeout=3600)

    return study 

#------------------- Main script -----------------------

if __name__ == '__main__':
    ## Data preprocessing

    # Temporary solution: nrows and percentages of observations in eddy periphery and core should be saved in a file!
    # # Real data
    load_folder = '/storage/shared/oceanparcels/output_data/data_Arjen/'

    # #variables = ['dudx_linear', 'dvdx_linear', 'dudy_linear','dvdy_linear']
    variables = variables = ['zoo_meso', 'zoo_micro', 'alka', 'dia_Fe', 'CaCO3', 'CHL', 'dia_chl', 'dia_Fe2','DIC', 'DOC', 'dia_Si', 'Fe', 'GOC', 'GSI', 'CHL_nano', 'nanophyto_Fe', 'NH4', 'NO3', 'PP', 'O2', 'PAR', 'PH', 'dia', 'phyto', 'nanophyto', 'PO4', 'POC', 'Fe_small']
    N_total = 339145920
    N_peri = 4413926
    N_core = 6460810
    df = xr.open_mfdataset(os.path.join(load_folder, 'particles_2020-01-01.zarr')).to_dask_dataframe().dropna(how='any')

    # Test data
    # load_folder = '/nethome/6281281/Thesis/Data'
    # #variables = ['dudx_linear', 'dvdx_linear', 'dudy_linear','dvdy_linear']
    # variables = ['zoo_meso', 'zoo_micro', 'alka', 'dia_Fe', 'CaCO3', 'CHL', 'dia_chl', 'dia_Fe2','DIC', 'DOC', 'dia_Si', 'Fe', 'GOC', 'GSI', 'CHL_nano', 'nanophyto_Fe', 'NH4', 'NO3', 'PP', 'O2', 'PAR', 'PH', 'dia', 'phyto', 'nanophyto', 'PO4', 'POC', 'Fe_small']
    # N_total = 4320
    # N_peri = 1213
    # N_core = 1197
    # df = xr.open_mfdataset(os.path.join(load_folder, 'ds_test_ML_2020.zarr')).to_dask_dataframe().dropna(how='any')

    # Drop unwanted columns from df
    columns_to_drop = ['trajectory', 'obs']  # adjust as needed
    df = df.drop(columns=[col for col in columns_to_drop if col in df.columns]) 
    X_train, X_test, Y_train, Y_test = train_test_split(df, variables, (0.75, 0.25), n_peri=N_peri, n_core=N_core, N=N_total) 
    X_train, X_test, Y_train, Y_test = X_train.compute(), X_test.compute(), Y_train.compute(), Y_test.compute()
    del df 

    #------------------------------------------------------------------------------------------------------
    ### Machine learning
    results_classification_folder = '/nethome/6281281/Thesis/Results/Classification/'
    Saver = saver(results_classification_folder, model_type='XGBoost')

    study = optimize_hyperparameters(X_train[variables], Y_train, X_test[variables], Y_test, n_trials=500, cv_folds=5)

    # Optuna params
    # Note that this only includes hyperparameters over which Optuna iterated 
    best_params = study.best_trial.params
    
    # Add fixed hyperparameters
    fixed_hyperparameters = {
        'objective': 'multi:softprob',
        'num_class': 3,
        'eval_metric': 'mlogloss',
        "tree_method": "hist",  # use "gpu_hist" if available
        "n_jobs": int(os.environ.get("SLURM_CPUS_PER_TASK", 1)),
        "random_state": 42,
    }

    best_params.update(fixed_hyperparameters)

    # Train final model with best hyperparameters
    final_model = XGBClassifier(**best_params)
    final_model.fit(X_train[variables], Y_train, verbose=False)

    accuracy = get_accuracy(final_model, X_test[variables], Y_test)

    Saver.save_model(final_model)
    Saver.save_hp_tuning_info_to_txt(study, train_test_ratio=(0.75, 0.25), accuracy=accuracy)

    plot_param_importances(study)
    plt.savefig(os.path.join(Saver.folder_path, 'optuna_param_importances.png'), dpi=300)

    plot_slice(study)
    plt.savefig(os.path.join(Saver.folder_path, 'optuna_slice.png'), dpi=300)