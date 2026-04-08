# Script to train a boosting classifier given a specific set of hyperparameters.
import os
import pandas as pd

import sys
sys.path.insert(1, '/nethome/6281281/Thesis/Classification')
from functions_ml import splitter, get_accuracy, folderManager

from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import log_loss

import sys
sys.path.insert(1, '/nethome/6281281/Thesis/')
from functions import load_obs_dataset


# Methods to save a single trained model's hyperparameters to txt. 
def save_model_hp(save_path: str, params: dict, accuracy: float = None, model_name: str = None):
    with open(f"{save_path}hyperparameters.txt", "w") as f:
        for key, value in params.items():
            f.write(f"{key}: {value}\n")
        if accuracy:
            f.write(f"\n Accuracy on test data: {accuracy}\n")

if __name__ == '__main__':
        #------------------------------------------------------------------------------------------------------
        ### Settings
        test = True

        ## Dataset 
        regridded = True
        sampling_strategy = 'equal class' # 'equal class' or 'equal class per time'
        cv_strategy = "StratifiedKFold" #"StratifiedKFold" or "TemporalStratifiedKFold". This parameter is only used to save the model to the correct folder
        pca = False

        add_to_filename = ""
        
        variables = ['conservative_temperature', 'absolute_salinity', 'zoo_meso', 'zoo_micro', 'alka', 'Fe_big', 'CaCO3', 'CHL', 'dia_chl', 'dia_Fe','DIC', 'DOC', 'dia_Si', 'Fe', 'GOC', 'GSI', 'CHL_nano', 'nanophyto_Fe', 'NH4', 'NO3', 'PP', 'O2', 'PAR', 'PH', 'dia', 'phyto', 'nanophyto', 'PO4', 'POC', 'Fe_small']
        #variables = ['conservative_temperature', 'absolute_salinity']

        ## Machine learning
        # Train-test split
        train_test_ratio = (0.75, 0.25)

        # Model hyperparameters
        param = {
                'objective': 'multi:softprob',
                'num_class': 3,
                'eval_metric': 'mlogloss',
                'max_depth': 9,
                'n_estimators': 10,
                'colsample_bytree': 0.8420682026174398,
                'eta': 0.054011719000642104,
                'reg_lambda': 15.831881297525936,
                "tree_method": "hist",  # use "gpu_hist" if available
                "n_jobs": int(os.environ.get("SLURM_CPUS_PER_TASK", 1)),
                "random_state": 42,
                }
        
        #------------------------------------------------------------------------------------------------------
        ### Execution
        ## Data preprocessing
        df = load_obs_dataset(regrid=regridded, sampling_strategy=sampling_strategy, date="2020-01-01", pca=pca)

        if test:
                df = df.sample(n=1000, random_state=42)

        X_train, X_val, Y_train, Y_val = splitter.split(df, train_test_ratio, sampling_strategy)
        del df

        #------------------------------------------------------------------------------------------------------
        # Create folder to save results in.
        folder_manager = folderManager(ml_task="Classification", model_type="XGBoost", regrid=regridded, sampling_strategy=sampling_strategy)

        add_to_filename += "TEST" if test else add_to_filename

        res_folder = folder_manager.single_model_folder()
        os.makedirs(res_folder, exist_ok=True)

        ## Train model
        clf = XGBClassifier(**param)

        clf.fit(
                X_train[variables], Y_train,
                verbose=False,
                                )

        accuracy = get_accuracy(clf, X_val[variables], Y_val)

        save_model_hp(res_folder, param, accuracy=accuracy)

