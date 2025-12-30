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

import sys
sys.path.insert(1, '/nethome/6281281/Thesis/Classification')
from preprocess import train_test_split

#import time

n_jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
#print(f"Using n_jobs = {n_jobs} for parallel processing.")

# def score_rf(X_train, Y_train, n_estimators, max_depth, min_samples_split, kfolds=5):
#     pipeline = make_pipeline(
#         StandardScaler(),
#         RandomForestClassifier(
#             n_estimators=n_estimators,
#             max_depth=max_depth,
#             min_samples_split=min_samples_split,
#             random_state=42,
#             n_jobs=n_jobs
#         )
#     )
#     scores = cross_val_score(
#         pipeline,
#         X_train,
#         Y_train,
#         cv=kfolds,
#         scoring='accuracy',
#         #n_jobs=n_jobs
#     )
#     return scores.mean()

# Function to get accuracy of the model for a given set of hyperparameters.
def get_accuracy(model_constructor, X_train, Y_train, X_test, Y_test, hyperparameters:dict):
    hyperparameters['n_jobs'] = n_jobs

    model = model_constructor(**hyperparameters)
    model.fit(X_train, Y_train)
    y_pred = model.predict(X_test)
    accuracy = np.mean(y_pred == Y_test)
    return model, accuracy

# Function to perform grid search for hyperparameter tuning, by just training on train data and 
# getting accuracy based on test data. Intended for large datasets in which train data is 
# representative enough of overall data distribution and cross-validation is computationally too expensive.
def grid_search(model_constructor, X_train, Y_train, X_test, Y_test, param_grid:dict):
    best_score = -np.inf
    best_params = None
    best_model = None

    for params in ParameterGrid(param_grid):
        model, accuracy = get_accuracy(
            model_constructor,
            X_train, Y_train,
            X_test, Y_test,
            hyperparameters=params
        )
        if accuracy > best_score:
            best_score = accuracy
            best_params = params
            best_model = model
    return best_model,best_params, best_score


# Function to get the accuracy the model for a range of hyperparameter values, while keeping other hyperparameters constant.
def get_accuracy_hyperparameter(model_constructor, X_train, Y_train, X_test, Y_test, hp_range:dict, hp_default:dict):
    hp_values = list(hp_range.values())[0]
    hp_name = list(hp_range.keys())[0]

    accuracy_values = np.zeros_like(hp_values, dtype=float)

    for i, hp_value in enumerate(hp_values):
        params = hp_default.copy()
        params[hp_name] = hp_value
        _, accuracy_values[i] = get_accuracy(
            model_constructor,
            X_train, Y_train,
            X_test, Y_test,
            hyperparameters=params
        )

    return accuracy_values

def acc_hyperparameter_plot(ax, hp_name, hp_values, acc_values):
    ax.plot(hp_values, acc_values, marker='o')
    ax.set_xlabel(hp_name)
    ax.set_ylabel('Test Accuracy')


#------------------- Main script -----------------------

if __name__ == '__main__':
    ## Data preprocessing
    load_folder = '/nethome/6281281/Thesis/Data'

    #variables = ['dudx_linear', 'dvdx_linear', 'dudy_linear','dvdy_linear', 'T', 'S', 'zoo2', 'zoo', 'alk', 'bfe', 'caco3', 'chl', 'dchl', 'dfe', 'dic', 'doc', 'dsi', 'fe', 'goc', 'gsi', 'nchl', 'nfe', 'nh4', 'no3', 'nppv', 'o2', 'par', 'ph', 'phy2', 'phyc', 'phy', 'po4', 'poc', 'sfe']
    variables = ['dudx_linear', 'dvdx_linear', 'dudy_linear','dvdy_linear']

    # Temporary solution: nrows and percentages of observations in eddy periphery and core should be saved in a file!
    # Real data
    N_total = 339145920
    N_peri = 1575188
    N_core = 3794968
    df = xr.open_mfdataset(os.path.join(load_folder, 'particles_2019-01-01.zarr')).to_dask_dataframe().dropna(how='any')

    # # Test data
    # N_total = 4320
    # N_peri = 1237
    # N_core = 1464
    # df = xr.open_mfdataset(os.path.join(load_folder, 'ds_test_ML.zarr')).to_dask_dataframe().dropna(how='any')

    # # Drop unwanted columns from df
    columns_to_drop = ['trajectory', 'obs']  # adjust as needed
    df = df.drop(columns=[col for col in columns_to_drop if col in df.columns]) 
    X_train, X_test, Y_train, Y_test = train_test_split(df, variables, (0.75, 0.25), n_peri=N_peri, n_core=N_core, N=N_total) 
    del df 

    #------------------------------------------------------------------------------------------------------
    ## Plot accuracy vs a hyperparameter while keeping other hyperparameters constant

    # # Default hyperparameters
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
    fig.savefig('rf_hyperparameter_tuning.png', dpi=300)


    #------------------------------------------------------------------------------------------------------
    ## Grid search for hyperparameter tuning

    # Note on parallelism:
    # n_jobs in GridSearchCV: Number of parameter settings (i.e., grid search splits) to run in parallel.
    # n_jobs in RandomForestClassifier: Number of trees in the forest to train in parallel for each fit.
    # It’s usually best to set n_jobs for only one of them (typically GridSearchCV) and leave the other at its default (1 or None).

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
  
    print("Best parameters found:", best_params)
    print("Best cross-validation accuracy:", best_score)

    # Get confusion matrix for the best model
    Y_pred = model.predict(X_test[variables])
    cm = confusion_matrix(Y_test, Y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                display_labels=model.classes_)
    disp.plot()
    plt.savefig('confusion_matrix.png', dpi=300)
    plt.show()

