#Optuna settings
import xarray as xr
import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

import optuna
from optuna.visualization.matplotlib import plot_param_importances
from optuna.visualization.matplotlib import plot_slice
#import logging

import sys
sys.path.insert(1, '/nethome/6281281/Thesis/Classification')
from functions_ml import train_test_split, get_accuracy, MLModelSaver, TemporalStratifiedKFold
sys.path.insert(1, '/nethome/6281281/Thesis/')
from functions import load_obs_dataset

from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score, cross_validate
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold

"""
In the optimize_hyperparameters function, the 'objective' in the param dictionary refers to the XGBoost model's internal loss 
function used during training (here, 'multi:softprob' for multiclass classification). The "scoring" criterion 
(used in cross_val_score as 'neg_log_loss') is the metric Optuna uses to evaluate and compare different hyperparameter sets 
during optimization."""
def optimize_hyperparameters(X_train, y_train, X_test, y_test, **kwargs):

    n_trials = kwargs.get('n_trials', 200)
    cv = kwargs.get('cv', None)
    random_state = kwargs.get('random_state', 42) 
    n_jobs_boosting = kwargs.get('n_jobs_boosting', int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))  # Use number of physical cores
    n_jobs_trials = kwargs.get('n_jobs_trials', 1)  # Optuna trials in parallel
    timeout = kwargs.get('timeout', 24*3600)  # in seconds

    # Optuna Objective XGB
    def objective(trial):
        param = {
            'objective': 'multi:softprob',
            'num_class': 3,
            'eval_metric': 'mlogloss',
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'n_estimators': trial.suggest_int('n_estimators', 10, 2000),
            'colsample_bytree': trial.suggest_float("colsample_bytree", 0.2, 1.0),
            'eta': trial.suggest_float("eta", 0.01, 0.5),
            'reg_lambda': trial.suggest_float("reg_lambda", 1, 20),
            "tree_method": "hist",  # use "gpu_hist" if available
            "n_jobs": n_jobs_boosting,
            "random_state": random_state,
        }

        clf = XGBClassifier(**param)
        
        if cv:
            #score = -cross_val_score(clf, X_train, y_train, cv=cv_folds, scoring='neg_log_loss').mean() 
            # score = -cross_val_score(clf, X_train, y_train, cv=cv, scoring='neg_log_loss').mean()
            #score = -cross_val_score(clf, X_train, y_train, cv=cv, scoring=['neg_log_loss', 'accuracy']).mean()

            score_dict = cross_validate(clf, X_train, y_train, scoring=['neg_log_loss', 'accuracy'], cv=cv, n_jobs=n_jobs_boosting)
            score = -score_dict['test_neg_log_loss'].mean()  # Use mean log loss across folds as optimization metric
            acc = score_dict['test_accuracy'].mean()  # Get mean accuracy across folds for reference
            trial.set_user_attr("cv_accuracy", acc)  # Store CV accuracy as user attribute in Optuna trial
        else: 
            clf.fit(
                    X_train, y_train,
                    verbose=False,
                )
            proba = clf.predict_proba(X_test)
            score = log_loss(y_test, proba, labels=[0, 1, 2])
            acc = get_accuracy(clf, X_test, y_test)
            trial.set_user_attr("test_accuracy", acc)  # Store test accuracy as user attribute
        return score

    # Not specifying a sampler will result in default sample being used (TPE)
    study = optuna.create_study(
        study_name='XGBoost_optimization', 
        direction='minimize')
    study.optimize(objective, n_trials=n_trials, n_jobs=n_jobs_trials, timeout=timeout)

    return study 

#------------------- Main script -----------------------

if __name__ == '__main__':
    ### Settings
    test = False

    ## Dataset 
    regridded = False
    sampling_strategy = 'equal class per time' # 'equal class' or 'equal class per time'
    pca = False

    variables = ['conservative_temperature', 'absolute_salinity', 'zoo_meso', 'zoo_micro', 'alka', 'Fe_big', 'CaCO3', 'CHL', 'dia_chl', 'dia_Fe','DIC', 'DOC', 'dia_Si', 'Fe', 'GOC', 'GSI', 'CHL_nano', 'nanophyto_Fe', 'NH4', 'NO3', 'PP', 'O2', 'PAR', 'PH', 'dia', 'phyto', 'nanophyto', 'PO4', 'POC', 'Fe_small']
    #variables = ['conservative_temperature', 'absolute_salinity']

    ## Machine learning
    # Cross-validation
    cv_folds = 5
    cv_type = 'TemporalStratifiedKFold' # 'StratifiedKFold' or 'TemporalStratifiedKFold'

    # Train-test split
    train_test_ratio = (0.75, 0.25)
    
    # Optuna settings (these parameters aren't used if test=True)
    n_trials = 200 # Default is 200
    random_state = 42 
    n_jobs_boosting = 8
    n_jobs_trials = 4
    timeout = 72*3600  # in seconds

    #------------------------------------------------------------------------------------------------------
    ### Data preprocessing
    df = load_obs_dataset(regrid=regridded, sampling_strategy=sampling_strategy, date="2020-01-01", pca=pca)

    if test:
        df = df.sample(n=1000, random_state=random_state)
        n_trials = 5
        n_jobs_boosting = 1
        n_jobs_trials = 1

    X_train, X_val, Y_train, Y_val = train_test_split(df, train_test_ratio)
    del df 

    ## Set cross-validator
    if cv_type == 'StratifiedKFold':
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    elif cv_type == 'TemporalStratifiedKFold':
        cv = TemporalStratifiedKFold(n_splits=cv_folds, random_state=random_state)
        cv.get_block_indices(X_train)

    #------------------------------------------------------------------------------------------------------
    # STILL NEEDS TO BE ADJUSTED TO NEW FOLDER STRUCTURE/FOLDER MANAGER CLASS

    ### Machine learning
    # results_classification_folder = '/nethome/6281281/Thesis/Results/Classification/XGBoost/'
    Saver = MLModelSaver(model_type='XGBoost', regrid=regridded, sampling_strategy=sampling_strategy, pca=pca, test=test)

    study = optimize_hyperparameters(X_train[variables], Y_train, X_val[variables], Y_val, 
                                     n_trials=n_trials, 
                                     cv = cv, 
                                     random_state=random_state, 
                                     n_jobs_boosting=n_jobs_boosting, 
                                     n_jobs_trials=n_jobs_trials,
                                     timeout=timeout)

    # Optuna params
    # Note that this only includes hyperparameters over which Optuna iterated 
    best_params = study.best_trial.params
    
    # Add fixed hyperparameters
    fixed_hyperparameters = {
        'objective': 'multi:softprob',
        'num_class': 3,
        'eval_metric': 'mlogloss',
        "tree_method": "hist",  # use "gpu_hist" if available
        "random_state": random_state,
    }

    best_params.update(fixed_hyperparameters)

    # Train final model with best hyperparameters
    final_model = XGBClassifier(**best_params)
    final_model.fit(X_train[variables], Y_train, verbose=False)

    accuracy = get_accuracy(final_model, X_val[variables], Y_val)

    Saver.save_model(final_model)
    Saver.save_hp_tuning_info_to_txt(study, train_test_ratio=train_test_ratio, accuracy=accuracy, cv_folds=cv_folds, random_state=random_state, timeout=timeout)

    plot_param_importances(study)
    plt.savefig(os.path.join(Saver.folder_path, 'optuna_param_importances.png'), dpi=300)

    plot_slice(study)
    plt.savefig(os.path.join(Saver.folder_path, 'optuna_slice.png'), dpi=300)