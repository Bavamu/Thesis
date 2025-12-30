import xgboost as xgb

from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, StratifiedKFold, GridSearchCV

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

def score(X_train, Y_train, model, kfolds=5):
    pipeline = make_pipeline(
        StandardScaler(),
        model
    )
    scores = cross_val_score(
        pipeline,
        X_train,
        Y_train,
        cv=kfolds,
        scoring='accuracy',
        n_jobs=1
    )
    return scores.mean()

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
    del df 

    #------------------------------------------------------------------------------------------------------
    ## Plot accuracy vs a hyperparameter while keeping other hyperparameters constant

    # Default hyperparameters
    n_estimators = 100
    max_depth = 10
    learning_rate = 0.1
    reg_lambda = 1.0 # Used for L2 regularization
    reg_alpha = 0.0  # Used for L1 regularization.
    # L1 regularization encourages weights to be zero, i.e. leads to some form of feature selection.
    # Since tree models already perform feature selection, L1 regularization is often not necessary.

    # Range of hyperparameters to test
    n_estimators_arr = np.array([10, 50, 100, 200, 500, 1000])
    max_depth_arr = np.array([2, 3, 5, 10, 15, 20, 25, 30, 35])
    learning_rate_arr = np.array([0.01, 0.05, 0.1, 0.2, 0.3])
    reg_lambda_arr = np.array([0.0, 0.1, 1.0, 10.0])

    fig, axs = plt.subplots(2, 2, figsize=(10, 10))

    # Accuracy vs number of trees
    accuracy_n_estimators = np.zeros_like(n_estimators_arr, dtype=float)
    for i, n_est in enumerate(n_estimators_arr):
        model = xgb.XGBClassifier(objective='multi:softmax', num_class=3, 
                                  n_estimators=n_est, 
                                  max_depth=max_depth, 
                                  learning_rate=learning_rate, 
                                  reg_lambda=reg_lambda, 
                                  reg_alpha=reg_alpha,
                                  n_jobs=n_jobs)

        accuracy_n_estimators[i] = score(
            X_train[variables], Y_train,
            model=model
        )

    acc_hyperparameter_plot(axs[0, 0], 'Number of trees', n_estimators_arr, accuracy_n_estimators)

    # Accuracy vs max_depth
    accuracy_max_depth = np.zeros_like(max_depth_arr, dtype=float)
    for i, max_d in enumerate(max_depth_arr):
        model = xgb.XGBClassifier(objective='multi:softmax', num_class=3, 
                                  n_estimators=n_est, 
                                  max_depth=max_d, 
                                  learning_rate=learning_rate, 
                                  reg_lambda=reg_lambda, 
                                  reg_alpha=reg_alpha,
                                  n_jobs=n_jobs)

        accuracy_max_depth[i] = score(
            X_train[variables], Y_train,
            model=model
        )

    acc_hyperparameter_plot(axs[0, 1], 'Max Depth', max_depth_arr, accuracy_max_depth)

    # Accuracy vs learning rate
    accuracy_learning_rate = np.zeros_like(learning_rate_arr, dtype=float)
    for i, lr in enumerate(learning_rate_arr):
        model = xgb.XGBClassifier(objective='multi:softmax', num_class=3, 
                                  n_estimators=n_est, 
                                  max_depth=max_d, 
                                  learning_rate=lr, 
                                  reg_lambda=reg_lambda, 
                                  reg_alpha=reg_alpha,
                                  n_jobs=n_jobs)

        accuracy_learning_rate[i] = score(
            X_train[variables], Y_train,
            model=model
        )


    # Accuracy vs lambda
    accuracy_reg_lambda = np.zeros_like(reg_lambda_arr, dtype=float)
    for i, reg_l in enumerate(reg_lambda_arr):
        model = xgb.XGBClassifier(objective='multi:softmax', num_class=3, 
                                  n_estimators=n_est, 
                                  max_depth=max_d, 
                                  learning_rate=lr, 
                                  reg_lambda=reg_l, 
                                  reg_alpha=reg_alpha,
                                  n_jobs=n_jobs)

        accuracy_reg_lambda[i] = score(
            X_train[variables], Y_train,
            model=model
        )

    acc_hyperparameter_plot(axs[1, 0], 'Regularization $\\lambda$', reg_lambda_arr, accuracy_reg_lambda)

    fig.tight_layout()
    fig.savefig('xgb_hyperparameter_tuning.png', dpi=300)


    #------------------------------------------------------------------------------------------------------
    ## Grid search for hyperparameter tuning

    # Note on parallelism:
    # n_jobs in GridSearchCV: Number of parameter settings (i.e., grid search splits) to run in parallel.
    # n_jobs in RandomForestClassifier: Number of trees in the forest to train in parallel for each fit.

    # param_grid = {
    #     'randomforestclassifier__n_estimators': np.arange(10, 201, 10),
    #     'randomforestclassifier__max_depth': np.arange(5, 26, 5),
    #     # 'randomforestclassifier__min_samples_leaf': [1, 2, 4]
    # }

    # pipeline = make_pipeline(
    #     #StandardScaler(),
    #     RandomForestClassifier(n_estimators=100, random_state=42)
    # )

    # cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # grid_search = GridSearchCV(
    #     pipeline,
    #     param_grid,
    #     cv=cv,
    #     scoring='accuracy',
    #     n_jobs=n_jobs,
    #     #verbose=2
    # )

    # grid_search.fit(X_train[variables], Y_train)

    # print("Best parameters found:", grid_search.best_params_)
    # print("Best cross-validation accuracy:", grid_search.best_score_)

    # #------------------------------------------------------------------------------------------------------
    # ## Train the best model and evaluate on test set
    # # n_estimators = 140
    # # max_depth = 20
    # ## If you run after grid search
    # n_estimators = grid_search.best_params_['randomforestclassifier__n_estimators']
    # max_depth = grid_search.best_params_['randomforestclassifier__max_depth']


    # pipeline = make_pipeline(
    #     StandardScaler(),
    #     RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, min_samples_split=2, random_state=42, n_jobs=n_jobs)
    # )

    # pipeline.fit(X_train[variables], Y_train)
    # Y_pred = pipeline.predict(X_test[variables])


    # cm = confusion_matrix(Y_test, Y_pred)
    # disp = ConfusionMatrixDisplay(confusion_matrix=cm,
    #                             display_labels=pipeline.named_steps['randomforestclassifier'].classes_)
    # disp.plot()
    # plt.savefig('confusion_matrix.png', dpi=300)
    # plt.show()