from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, StratifiedKFold, GridSearchCV, ParameterGrid

import matplotlib.pyplot as plt
#import dask.dataframe as dd
import xarray as xr
import os
import numpy as np
import joblib
import time

import sys
sys.path.insert(1, '/nethome/6281281/Thesis/Classification')
from functions_ml import train_test_split, get_accuracy, get_accuracy_hyperparameter, grid_search, acc_hyperparameter_plot

class saver:
    def __init__(self, base_folder, model_type):
        self.time_str = time.strftime('%Y-%m-%d_%H:%M:%S')
        self.folder_path = f"{base_folder}/{model_type}/{self.time_str}/"

    def save_model(self, model):
        os.makedirs(self.folder_path, exist_ok=True)
        joblib.dump(model, f"{self.folder_path}model.joblib")

    def save_model_info(self, variables:list, hyperparameters:dict, train_test_ratio:tuple, accuracy:float=None):
        os.makedirs(self.folder_path, exist_ok=True)
        with open(f"{self.folder_path}model_info.txt", "w") as f:
            f.write("Variables used:\n")
            for var in variables:
                f.write(f"- {var}\n")
            f.write("\nHyperparameters:\n")
            for param, value in hyperparameters.items():
                f.write(f"- {param}: {value}\n")
            f.write(f"\nTrain-test split ratio: {train_test_ratio}\n")
            if accuracy is not None:
                f.write(f"\n Accuracy on test data: {accuracy}\n")

    def save_fig(self, fig, filename, dpi=300):
        os.makedirs(self.folder_path, exist_ok=True)
        fig.savefig(f"{self.folder_path}{filename}", dpi=300)


#------------------- Main script -----------------------
if __name__ == '__main__':
    ## Data preprocessing
    load_folder = '/nethome/6281281/Thesis/Data'

    #variables = ['dudx_linear', 'dvdx_linear', 'dudy_linear','dvdy_linear', 'T', 'S', 'zoo2', 'zoo', 'alk', 'bfe', 'caco3', 'chl', 'dchl', 'dfe', 'dic', 'doc', 'dsi', 'fe', 'goc', 'gsi', 'nchl', 'nfe', 'nh4', 'no3', 'nppv', 'o2', 'par', 'ph', 'phy2', 'phyc', 'phy', 'po4', 'poc', 'sfe']
    variables = ['dudx_linear', 'dvdx_linear', 'dudy_linear','dvdy_linear']

    # Temporary solution: nrows and percentages of observations in eddy periphery and core should be saved in a file!
    # # Real data
    # N_total = 339145920
    # N_peri = 1575188
    # N_core = 3794968
    # df = xr.open_mfdataset(os.path.join(load_folder, 'particles_2019-01-01.zarr')).to_dask_dataframe().dropna(how='any')

    # Test data
    N_total = 4320
    N_peri = 1237
    N_core = 1464
    df = xr.open_mfdataset(os.path.join(load_folder, 'ds_test_ML.zarr')).to_dask_dataframe().dropna(how='any')

    # Drop unwanted columns from df
    columns_to_drop = ['trajectory', 'obs']  # adjust as needed
    df = df.drop(columns=[col for col in columns_to_drop if col in df.columns]) 
    X_train, X_test, Y_train, Y_test = train_test_split(df, variables, (0.75, 0.25), n_peri=N_peri, n_core=N_core, N=N_total) 
    X_train, X_test, Y_train, Y_test = X_train.compute(), X_test.compute(), Y_train.compute(), Y_test.compute()
    del df 

    #------------------------------------------------------------------------------------------------------
    ### Machine learning
    results_classification_folder = '/nethome/6281281/Thesis/Results/Classification/'

    Saver = saver(results_classification_folder, model_type='RandomForest')

    #------------------------------------------------------------------------------------------------------
    ## Plot accuracy vs a hyperparameter while keeping other hyperparameters constant

    # Default hyperparameters
    default_hyperparameters = {
        'n_estimators': 100,
        'max_depth': 10
    }

    # Range of hyperparameters to test
    n_estimators_arr = np.array([10, 50, 100, 200, 500, 1000])
    n_estimators_dict = {'n_estimators': n_estimators_arr}
    max_depth_arr = np.array([5, 10, 15, 20, 25, 30, 35])
    max_depth_dict = {'max_depth': max_depth_arr}

    # Accuracy vs n_estimators
    accuracy_n_estimators = get_accuracy_hyperparameter(
        model_constructor=RandomForestClassifier,
        X_train=X_train[variables],
        Y_train=Y_train,
        X_test=X_test[variables],
        Y_test=Y_test,
        hp_range=n_estimators_dict,
        hp_default=default_hyperparameters
    )

    # Accuracy vs max_depth
    accuracy_max_depth = get_accuracy_hyperparameter(
        model_constructor=RandomForestClassifier,
        X_train=X_train[variables],
        Y_train=Y_train,
        X_test=X_test[variables],
        Y_test=Y_test,
        hp_range=max_depth_dict,
        hp_default=default_hyperparameters
    )

    fig, axs = plt.subplots(1, 2, figsize=(10, 6))
    acc_hyperparameter_plot(axs[0], 'Number of trees', n_estimators_arr, accuracy_n_estimators)
    acc_hyperparameter_plot(axs[1], 'Max depth', max_depth_arr, accuracy_max_depth)

    fig.tight_layout()
    Saver.save_fig(fig, 'hyperparameter_tuning.png')

    #------------------------------------------------------------------------------------------------------
    ## Grid search for hyperparameter tuning
    param_grid = {
        #'n_estimators': np.arange(10, 50, 10),
        'n_estimators': np.array([10, 50, 100, 200, 500]),
        'max_depth': np.arange(5, 26, 5),
    }

    model, best_params, best_score = grid_search(
        model_constructor=RandomForestClassifier,
        X_train=X_train[variables],
        Y_train=Y_train,
        X_test=X_test[variables],
        Y_test=Y_test,
        param_grid=param_grid
    )
  
    Saver.save_model(model)
    Saver.save_model_info(variables, best_params, train_test_ratio=(0.75, 0.25), accuracy=best_score)

    # Get confusion matrix for the best model
    Y_pred = model.predict(X_test[variables])
    cm = confusion_matrix(Y_test, Y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                display_labels=model.classes_)
    disp.plot()
    Saver.save_fig(disp.figure_, 'confusion_matrix.png')

