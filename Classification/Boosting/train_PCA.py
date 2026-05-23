# Script to train a boosting classifier given a specific set of hyperparameters.
import os
from pathlib import Path
import pandas as pd
import numpy as np

from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import log_loss
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import sys
project_root = Path(__file__).absolute().parents[2]
sys.path.insert(0, str(project_root))

from functions import load_obs_dataset
from Classification.functions_ml import splitter, get_accuracy, folderManager, TemporalStratifiedKFold


def train(X_train, Y_train, X_val, Y_val, fixed_hp:dict, n_pcs:np.ndarray, **kwargs):

    n_jobs_cv = kwargs.get("n_jobs_cv", 1)
    n_jobs_xgb = kwargs.get("n_jobs_xgb", int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))  # Use number of physical cores
    fixed_hp["n_jobs"] = n_jobs_xgb
    
    results = []
    for i in n_pcs:
        clf = XGBClassifier(**fixed_hp)
        clf.fit(
                X_train[:, :i], Y_train,
                verbose=False,
        )
        accuracy = get_accuracy(clf, X_val[:, :i], Y_val)

        ## Get CV log loss & accuracy
        score_dict = cross_validate(clf, X_train[:, :i], Y_train, scoring=['neg_log_loss', 'accuracy'], cv=cv, n_jobs=n_jobs_cv)
        score = -score_dict['test_neg_log_loss'].mean()  # Use mean log loss across folds as optimization metric
        acc = score_dict['test_accuracy'].mean()  # Get mean accuracy across folds for reference

        # Store results in a list of dicts
        results.append({
                'num_pcs': i,
                'cv_log_loss': score,
                'cv_accuracy': acc,
                'accuracy': accuracy
        })
    # Save all results to a DataFrame
    results_df = pd.DataFrame(results)
    return results_df

def save_fixed_hp(results_folder:Path, fixed_hp, cv_parameters):
        file_path = results_folder / f"fixed_hyperparameters.txt"
        with open(file_path, "w") as f:
            f.write("DEFAULT HYPERPARAMETERS\n")
            for key, value in fixed_hp.items():
                    f.write(f'\t {key}: {value}\n')
            
            f.write("CROSS-VALIDATION SETTINGS\n")
            for key, value in cv_parameters.items():
                    f.write(f'\t {key}: {value}\n')

if __name__ == '__main__':
        #------------------------------------------------------------------------------------------------------
        ### Settings
        test = True

        ## Dataset 
        regridded = True
        sampling_strategy = 'equal class per time' # 'equal class' or 'equal class per time'

        n_pca_components = np.arange(11, 31, 1)

        add_to_filename = ""

        variables = ['conservative_temperature', 'absolute_salinity', 'zoo_meso', 'zoo_micro', 'alka', 'Fe_big', 'CaCO3', 'CHL', 'dia_chl', 'dia_Fe','DIC', 'DOC', 'dia_Si', 'Fe', 'GOC', 'GSI', 'CHL_nano', 'nanophyto_Fe', 'NH4', 'NO3', 'PP', 'O2', 'PAR', 'PH', 'dia', 'phyto', 'nanophyto', 'PO4', 'POC', 'Fe_small']

        ## Machine learning
        # Cross-validation
        cv_parameters = {
                        "k_folds": 5,
                        "type": "TemporalStratifiedKFold", #"StratifiedKFold" or "TemporalStratifiedKFold"
                        "random_state": 42
                        }

        # Train-test split
        train_test_ratio = (0.75, 0.25)
        
        # Boosting settings 
        # Parameter below corresponds to default values hyperparameters. 
        fixed_hyperparameters = {
                                'objective': 'multi:softprob',
                                'num_class': 3,
                                'eval_metric': 'mlogloss',
                                'max_depth': 6,
                                'n_estimators': 100,
                                'colsample_bytree': 0.8,
                                'eta': 0.1,
                                'reg_lambda': 1,
                                "tree_method": "hist",  # use "gpu_hist" if available
                                "random_state": 42,
                                }
        
        #------------------------------------------------------------------------------------------------------
        ### Execution
        ## Data preprocessing
        df = load_obs_dataset(root_folder=project_root, regrid=regridded, sampling_strategy=sampling_strategy, date="2020-01-01", pca=True)


        if test:
                df = df.sample(n=10000, random_state=42)

        X_train, X_val, Y_train, Y_val = splitter.split(df, train_test_ratio, sampling_strategy=sampling_strategy)
        #del df

        ## CV setup 
        if cv_parameters["type"] == "StratifiedKFold":
            cv = StratifiedKFold(n_splits=cv_parameters["k_folds"], shuffle=True, random_state=cv_parameters["random_state"])
        elif cv_parameters["type"] == "TemporalStratifiedKFold":
            cv = TemporalStratifiedKFold(n_splits=cv_parameters["k_folds"], random_state=cv_parameters["random_state"])
            cv.get_block_indices(X_train)

        ## PCA analysis
        scaler = StandardScaler()
        scaler = scaler.fit(X_train[variables].values)

        X_train_scaled = scaler.transform(X_train[variables].values)
        X_val_scaled = scaler.transform(X_val[variables].values)

        # Perform PCA
        pca = PCA(n_components=X_train_scaled.shape[1])
        pca = pca.fit(X_train_scaled) # numpy array principal components (n_samples, n_components)

        pcs_train = pca.transform(X_train_scaled) # numpy array principal components (n_samples, n_components)
        pcs_val = pca.transform(X_val_scaled) # numpy array principal components (n_samples

        #------------------------------------------------------------------------------------------------------
        # Create folder to save results in.
        folder_manager = folderManager(root_folder=project_root, ml_task="Classification", model_type="XGBoost", regrid=regridded, sampling_strategy=sampling_strategy)

        add_to_filename += cv_parameters["type"]
        add_to_filename += "TEST" if test else add_to_filename

        res_folder = folder_manager.single_model_folder(model_name = "PCA", add_to_name=add_to_filename)
        Path(res_folder).mkdir(parents=True, exist_ok=True)

        ## Train models on n PCA components
        results_df = train(pcs_train, Y_train, pcs_val, Y_val, fixed_hyperparameters, n_pca_components, 
                               n_jobs_cv=4,
                               n_jobs_xgb=8)
        
        ## Save results
        results_df.to_csv(Path(res_folder) / f'accuracies.csv', index=False)

        # Save fixed hyperparameters
        save_fixed_hp(res_folder, fixed_hyperparameters, cv_parameters)


