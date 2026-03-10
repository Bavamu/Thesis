# Script to choose the number of trees for the boosting algorithm 
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import sys
sys.path.insert(1, '/nethome/6281281/Thesis/Classification')
from functions_ml import train_test_split, TemporalStratifiedKFold
sys.path.insert(1, '/nethome/6281281/Thesis/')
from functions import load_obs_dataset

from sklearn.model_selection import StratifiedKFold

from BoostingIterative import BoostingTrainer

def tune_hyperparameter(results_folder, hp_name, hp_values, N_trees, fixed_hp, cv_par, X_train, Y_train):
    
    nr_of_trees = np.arange(1, N_trees + 1, 1)

    for hp_val in hp_values:
        fixed_hp[hp_name] = hp_val
        trainer = BoostingTrainer(N_trees, fixed_hp, X_train[variables], Y_train, cv_parameters=cv_par, n_jobs_xgb=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))

        trainer.cv_train_models()

        eval_metric_train_mean = trainer.get_mean_cv_eval_metric(type="train")
        eval_metric_test_mean = trainer.get_mean_cv_eval_metric(type="test")
        acc_train_mean = trainer.get_mean_cv_accuracy(type="train")
        acc_test_mean = trainer.get_mean_cv_accuracy(type="test")

        df_train = pd.DataFrame({"eval_metric": eval_metric_train_mean, "accuracy": acc_train_mean}, index=nr_of_trees)
        df_test = pd.DataFrame({"eval_metric": eval_metric_test_mean, "accuracy": acc_test_mean}, index=nr_of_trees)
        
        df_train.to_csv(os.path.join(results_folder, f"mean_cv_train_evalMet_and_acc_{hp_name}={hp_val}.csv"))
        df_test.to_csv(os.path.join(results_folder, f"mean_cv_test_evalMet_and_acc_{hp_name}={hp_val}.csv"))
    
def results_folder(model_type:str, regrid:bool, sampling_strategy:str, pca = False, test=False):
    results_folder = '/nethome/6281281/Thesis/Results/Classification/'
    
    regrid_folder = "Regridded" if regrid else "NotRegridded"
    if pca:
        regrid_folder += "_PCA/"
    else:
        regrid_folder += "/"
    match sampling_strategy:
        case 'equal class': sampling_folder = "EqualClass/"
        case 'equal class per time': sampling_folder = "EqualClassPerTime/"
    if test:
        return f"{results_folder}{model_type}/{regrid_folder}{sampling_folder}/TEST_Hyperparameter_tuning/"
    else:
        return f"{results_folder}{model_type}/{regrid_folder}{sampling_folder}/Hyperparameter_tuning/"

if __name__ == '__main__':
    #------------------------------------------------------------------------------------------------------
    ### Settings
    test = True

    ## Dataset 
    regridded = False
    sampling_strategy = 'equal class' # 'equal class' or 'equal class per time'
    pca = False

    variables = ['conservative_temperature', 'absolute_salinity', 'zoo_meso', 'zoo_micro', 'alka', 'Fe_big', 'CaCO3', 'CHL', 'dia_chl', 'dia_Fe','DIC', 'DOC', 'dia_Si', 'Fe', 'GOC', 'GSI', 'CHL_nano', 'nanophyto_Fe', 'NH4', 'NO3', 'PP', 'O2', 'PAR', 'PH', 'dia', 'phyto', 'nanophyto', 'PO4', 'POC', 'Fe_small']
    #variables = ['conservative_temperature', 'absolute_salinity']

    ## Machine learning
    # Cross-validation
    cv_parameters = {
                    "k_folds": 4,
                    "type": "StratifiedKFold",
                    "random_state": 42
                    }

    # Train-test split
    train_test_ratio = (0.75, 0.25)
    
    # Boosting settings 
    # Add fixed hyperparameters
    fixed_hyperparameters = {
                            'objective': 'multi:softprob',
                            'num_class': 3,
                            'eval_metric': 'mlogloss',
                            'max_depth': 6,
                            'colsample_bytree': 0.8,
                            'eta': 0.01,
                            'reg_lambda': 1,
                            "tree_method": "hist",  # use "gpu_hist" if available
                            "random_state": 42,
                            }
    n_trees = 10
    n_jobs_xgb = 1

    #------------------------------------------------------------------------------------------------------
    ### Data preprocessing

    df = load_obs_dataset(regrid=regridded, sampling_strategy=sampling_strategy, date="2020-01-01", pca=pca)

    if test:
        df = df.sample(n=100, random_state=42)

    X_train, X_val, Y_train, Y_val = train_test_split(df, train_test_ratio)
    del df 

    #------------------------------------------------------------------------------------------------------
    ### 
    res_folder = results_folder(model_type='XGBoost', regrid=regridded, sampling_strategy=sampling_strategy, pca=pca, test=test)
    os.makedirs(res_folder, exist_ok=True)
    tune_hyperparameter(res_folder, hp_name="max_depth", hp_values=[6, 8, 10], N_trees=n_trees, fixed_hp=fixed_hyperparameters, cv_par=cv_parameters, X_train=X_train[variables], Y_train=Y_train)


