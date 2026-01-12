import xgboost as xgb
from xgboost.callback import EarlyStopping
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, log_loss
import optuna
from optuna.integration import XGBoostPruningCallback

import matplotlib.pyplot as plt
#import dask.dataframe as dd
import xarray as xr
import os
import numpy as np

import sys
sys.path.insert(1, '/nethome/6281281/Thesis/Classification')
from functions_ml import train_test_split, get_accuracy, get_accuracy_hyperparameter, grid_search, acc_hyperparameter_plot, saver


#------------------- Main script -----------------------

if __name__ == '__main__':
    ## Data preprocessing
    load_folder = '/nethome/6281281/Thesis/Data'

    #variables = ['dudx_linear', 'dvdx_linear', 'dudy_linear','dvdy_linear', 'T', 'S', 'zoo2', 'zoo', 'alk', 'bfe', 'caco3', 'chl', 'dchl', 'dfe', 'dic', 'doc', 'dsi', 'fe', 'goc', 'gsi', 'nchl', 'nfe', 'nh4', 'no3', 'nppv', 'o2', 'par', 'ph', 'phy2', 'phyc', 'phy', 'po4', 'poc', 'sfe']
    variables = ['dudx_linear', 'dvdx_linear', 'dudy_linear','dvdy_linear']

    # Temporary solution: nrows and percentages of observations in eddy periphery and core should be saved in a file!
    # Real data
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

    Saver = saver(results_classification_folder, model_type='XGBoost')

    #------------------------------------------------------------------------------------------------------
    ## Plot accuracy vs a hyperparameter while keeping other hyperparameters constant

    # # Default hyperparameters
    # default_hyperparameters = {
    #     'objective': 'multi:softmax',
    #     'num_class': 3,
    #     'n_estimators': 100,
    #     'max_depth': 10,
    #     'learning_rate': 0.1,
    #     'reg_lambda': 1.0,  # Used for L2 regularization
    #     'reg_alpha': 0.0    # Used for L1 regularization
    # }
    # # L1 regularization encourages weights to be zero, i.e. leads to some form of feature selection.
    # # Since tree models already perform feature selection, L1 regularization is often not necessary.

    # # Range of hyperparameters to test
    # n_estimators_arr = np.array([10, 50, 100, 200, 500, 1000])
    # n_estimators_dict = {'n_estimators': n_estimators_arr}
    # max_depth_arr = np.array([2, 3, 5, 10, 15, 20, 25, 30, 35])
    # max_depth_dict = {'max_depth': max_depth_arr}
    # learning_rate_arr = np.array([0.01, 0.05, 0.1, 0.2, 0.3])
    # learning_rate_dict = {'learning_rate': learning_rate_arr}
    # reg_lambda_arr = np.array([0.0, 0.1, 1.0, 10.0])
    # reg_lambda_dict = {'reg_lambda': reg_lambda_arr}

    # fig, axs = plt.subplots(2, 2, figsize=(10, 10))

    # # Accuracy vs number of trees
    # accuracy_n_estimators = get_accuracy_hyperparameter(
    #     model_constructor=xgb.XGBClassifier,
    #     X_train=X_train[variables],
    #     Y_train=Y_train,
    #     X_test=X_test[variables],
    #     Y_test=Y_test,
    #     hp_range=n_estimators_dict,
    #     hp_default=default_hyperparameters
    # )

    # acc_hyperparameter_plot(axs[0, 0], 'Number of trees', n_estimators_arr, accuracy_n_estimators)

    # # Accuracy vs max_depth
    # accuracy_max_depth = get_accuracy_hyperparameter(
    #     model_constructor=xgb.XGBClassifier,
    #     X_train=X_train[variables],
    #     Y_train=Y_train,
    #     X_test=X_test[variables],
    #     Y_test=Y_test,
    #     hp_range=max_depth_dict,
    #     hp_default=default_hyperparameters
    # )
    # acc_hyperparameter_plot(axs[0, 1], 'Max Depth', max_depth_arr, accuracy_max_depth)

    # # Accuracy vs learning rate
    # accuracy_learning_rate = get_accuracy_hyperparameter(
    #     model_constructor=xgb.XGBClassifier,
    #     X_train=X_train[variables],
    #     Y_train=Y_train,
    #     X_test=X_test[variables],
    #     Y_test=Y_test,
    #     hp_range=learning_rate_dict,
    #     hp_default=default_hyperparameters
    # )
    # acc_hyperparameter_plot(axs[1, 0], 'Learning Rate', learning_rate_arr, accuracy_learning_rate)

    # # Accuracy vs lambda
    # accuracy_reg_lambda = get_accuracy_hyperparameter(
    #     model_constructor=xgb.XGBClassifier,
    #     X_train=X_train[variables],
    #     Y_train=Y_train,
    #     X_test=X_test[variables],
    #     Y_test=Y_test,
    #     hp_range=reg_lambda_dict,
    #     hp_default=default_hyperparameters
    # )
    # acc_hyperparameter_plot(axs[1, 1], 'Regularization $\\lambda$', reg_lambda_arr, accuracy_reg_lambda)

    # fig.tight_layout()
    # Saver.save_fig(fig, 'hyperparameter_tuning.png')


    #------------------------------------------------------------------------------------------------------
    ## Grid search for hyperparameter tuning

    # param_grid = {
    #     'objective': ['multi:softmax'],
    #     'num_class': [3],
    #     'n_estimators': np.array([10, 50, 100, 200, 500]),
    #     'max_depth': np.array([2, 3, 5]),
    #     'learning_rate': np.array([0.01, 0.05, 0.1, 0.2, 0.3]),
    #     'reg_lambda': np.array([0.0, 0.1, 1.0]),  # Used for L2 regularization
    #     'reg_alpha': [0.0]    # Used for L1 regularization
    # }

    # model, best_params, best_score = grid_search(
    #     model_constructor=xgb.XGBClassifier,
    #     X_train=X_train[variables],
    #     Y_train=Y_train,
    #     X_test=X_test[variables],
    #     Y_test=Y_test,
    #     param_grid=param_grid
    # )
  
    # Saver.save_model(model)
    # Saver.save_model_info(variables, best_params, train_test_ratio=(0.75, 0.25), accuracy=best_score)

    # # Get confusion matrix for the best model
    # Y_pred = model.predict(X_test[variables])
    # cm = confusion_matrix(Y_test, Y_pred)
    # disp = ConfusionMatrixDisplay(confusion_matrix=cm,
    #                             display_labels=model.classes_)
    # disp.plot()
    # Saver.save_fig(disp.figure_, 'confusion_matrix.png')


    def tune_xgb_multiclass(X_tr, y_tr, X_va, y_va, n_trials=80, random_state=42):

        def objective(trial):
            params = {
                # core
                "n_estimators": 5000,  # large; early stopping decides
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "min_child_weight": trial.suggest_float("min_child_weight", 1e-2, 30.0, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0), # Ratio of features to consider at each split

                # regularization
                #"reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 50.0, log=True),
                #"gamma": trial.suggest_float("gamma", 1e-8, 5.0, log=True),

                # multiclass
                "objective": "multi:softprob",
                "num_class": 3,
                "eval_metric": "mlogloss",

                # speed
                "tree_method": "hist",  # use "gpu_hist" if available
                "n_jobs": int(os.environ.get("SLURM_CPUS_PER_TASK", 1)),
                "random_state": random_state,

                # put early stopping + callbacks here (NOT in fit)
                "early_stopping_rounds": 100,
                "callbacks": [
                    XGBoostPruningCallback(trial, "validation_0-mlogloss"),
                    # optional: explicit early stopping behavior
                    # xgb.callback.EarlyStopping(rounds=100, save_best=True),
                ],
            }

            model = xgb.XGBClassifier(**params)

            model.fit(
                X_tr, y_tr,
                eval_set=[(X_va, y_va)],
                verbose=False,
            )

            proba = model.predict_proba(X_va)
            return log_loss(y_va, proba, labels=[0, 1, 2])

        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
        return study.best_params, study.best_value, study

    # usage:
    best_params, best_logloss, study = tune_xgb_multiclass(X_train[variables], Y_train, X_test[variables], Y_test, n_trials=100)

    # Get the best number of estimators (best_iteration) from the study's best trial
    best_n_estimators = study.best_trial.user_attrs.get("best_iteration")
    if best_n_estimators is not None:
        best_params["n_estimators"] = best_n_estimators
 
    best_model = xgb.XGBClassifier(**best_params)
    best_model.fit(X_train[variables], Y_train)

    y_pred = best_model.predict(X_test[variables])
    accuracy = np.mean(y_pred == Y_test)

    Saver.save_model(best_model)
    Saver.save_model_info(variables, best_params, train_test_ratio=(0.75, 0.25), accuracy=accuracy)