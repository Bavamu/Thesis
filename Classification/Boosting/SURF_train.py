# Script to train a boosting classifier given a specific set of hyperparameters.
import os
from pathlib import Path
import pandas as pd

from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import log_loss

import sys
project_root = Path(__file__).absolute().parents[2]
sys.path.insert(0, str(project_root))

from functions import load_obs_dataset
from Classification.functions_ml import get_accuracy, splitter, folderManager


# Methods to save a single trained model's hyperparameters to txt. 
def save_model_hp(save_path: Path, params: dict, accuracy: float = None, model_name: str = None):
    with open(save_path / "hyperparameters.txt", "w") as f:
        for key, value in params.items():
            f.write(f"{key}: {value}\n")
        if accuracy:
            f.write(f"\n Accuracy on test data: {accuracy}\n")

for reg in [True, False]:
        for xgb_s in [42, 26, 37, 78, 93]:
                #------------------------------------------------------------------------------------------------------
                ### Settings
                test = False

                ## Dataset 
                # When using train_multiple.sh
                regridded = reg # True or False. 
                sampling_strategy = "equal class per time"
                pca = False
                xgb_seed = xgb_s # int, e.g. 42
                add_to_filename = f"sel_vars_XGB_seed={xgb_seed}"

                # regridded = True
                # sampling_strategy = "equal class per time"
                # pca = False
                # xgb_seed = 42
                # add_to_filename = f"sel_vars_XGB_seed={xgb_seed}"
                
                #variables = ['conservative_temperature', 'absolute_salinity', 'zoo_meso', 'zoo_micro', 'alka', 'Fe_big', 'CaCO3', 'CHL', 'dia_chl', 'dia_Fe','DIC', 'DOC', 'dia_Si', 'Fe', 'GOC', 'GSI', 'CHL_nano', 'nanophyto_Fe', 'NH4', 'NO3', 'PP', 'O2', 'PAR', 'PH', 'dia', 'phyto', 'nanophyto', 'PO4', 'POC', 'Fe_small']
                #variables = ['conservative_temperature', 'absolute_salinity']
                variables = ["phyto", "zoo_meso", "GOC", "POC", "NO3", "PAR", "alka", "O2", "conservative_temperature", "absolute_salinity"]

                ## Machine learning
                # Train-test split
                train_test_ratio = (0.75, 0.25)

                # Model hyperparameters
                param = {
                        'objective': 'multi:softprob',
                        'num_class': 3,
                        'eval_metric': 'mlogloss',
                        'max_depth': 10,
                        'n_estimators': 35,
                        'colsample_bytree': 0.8,
                        'eta': 0.1,
                        'reg_lambda': 1.0,
                        "tree_method": "hist",  # use "gpu_hist" if available
                        "n_jobs": 12,
                        "random_state": xgb_seed,
                        }
                
                #------------------------------------------------------------------------------------------------------
                ### Execution
                ## Data preprocessing
                df = load_obs_dataset(root_folder=project_root, regrid=regridded, sampling_strategy=sampling_strategy, date="2020-01-01", pca=pca)

                if test:
                        param["n_estimators"] = 10
                        param["max_depth"] = 3
                        df = df.sample(n=10000, random_state=42)

                X_train, X_val, Y_train, Y_val = splitter.split(df, train_test_ratio, sampling_strategy)
                del df

                #------------------------------------------------------------------------------------------------------
                # Create folder to save results in.
                folder_manager = folderManager(root_folder=project_root, ml_task="Classification", model_type="XGBoost", regrid=regridded, sampling_strategy=sampling_strategy)

                add_to_filename += "_TEST" if test else ""

                res_folder = folder_manager.single_model_folder(add_to_name=add_to_filename)
                res_folder.mkdir(parents=True, exist_ok=True)

                ## Train model
                clf = XGBClassifier(**param)

                clf.fit(
                        X_train[variables], Y_train,
                        verbose=False,
                                        )

                accuracy = get_accuracy(clf, X_val[variables], Y_val)

                # Problem: using XGBClassifier in a sklearn pipeline causes an error when trying to save the model with joblib, because XGBClassifier does not have the attribute "_estimator_type" that is required for sklearn classifiers.
                # Solution: add the attribute "_estimator_type" to the XGBClassifier object before saving the model. This is a workaround and should be done with caution, as it may cause issues
                #clf._estimator_type = "classifier"
                clf.save_model(res_folder / "model.json")
                save_model_hp(res_folder, param, accuracy=accuracy)

