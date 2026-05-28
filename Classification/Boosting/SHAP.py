## Note: don't name this file "shap.py" (= name of the imported library) or "shapely.py" (in functions.py, cartopy is imported, which imports the geospatial library shapely)

import numpy as np
import matplotlib.pyplot as plt
import xarray as xr
import pandas as pd
import os
from pathlib import Path
import xgboost
import joblib

import shap

import sys
project_root = Path(__file__).absolute().parents[2]
sys.path.insert(0, str(project_root))

from functions import load_obs_dataset
from Classification.functions_ml import splitter, get_accuracy, get_accuracy_hyperparameter, grid_search, acc_hyperparameter_plot

variable_settings = pd.read_csv(project_root / "variables.csv", sep=",").fillna("")
variable_settings.set_index('variable_name', inplace=True)

def get_background_dataset(X_test, Y_test, n_samples_per_class):
    def group_sample(df_group, n): # Function to sample one random observation per class 
            indices = df_group.index.to_numpy(copy=True) 
            rand_ind = np.random.randint(n, size=(1))
            return indices[rand_ind[0]]

    df = X_test.copy()
    df["inside_eddy"] = Y_test

    # Count the number of samples per class per observation
    N = df[(df["obs"] == 0) & (df["inside_eddy"] == 0)].shape[0]

    indices = np.zeros((3, n_samples_per_class), dtype=int)

    for cl in range(3):
        df_grouped = df[df.inside_eddy == cl].groupby(by=["obs"])
        ind = df_grouped.apply(lambda group: group_sample(group, N))

        indices[cl] = ind[np.random.choice(range(381), size=(n_samples_per_class), replace=False)].values

    indices = indices.flatten()

    df_bg = df.loc[indices] # df of samples in background
    df_test = df.drop(indices)

    X_bg = df_bg.drop(columns=["inside_eddy"])
    X_tst = df_test.drop(columns=["inside_eddy"])
    Y_bg = df_bg['inside_eddy'].astype("int64")
    Y_tst = df_test['inside_eddy'].astype("int64")

    return X_bg, X_tst, Y_bg, Y_tst

    # X_test.groupby(by=["obs")

    # for cl in range(3):
    #     obs_background = rng.choice(381, size=n_samples_per_class, replace=False) # 381 is the number of observations in each class in the test set
    #     mask = X_test.obs.isin(obs_background) & (Y_test == cl)




#------------------------------------------------------------------------------------------------------

### Execution
if __name__ == '__main__':
    ### Data preprocessing
    ## Preprocessed data loading
    #------------------------------------------------------------------------------------------------------
    test = False

    base_path = project_root / "Results" / "Classification" / "XGBoost"
    #model_paths = ["NotRegridded/EqualClassPerTime/trained_models/2026-05-02_21_10_37_XGB_seed=42"]
    model_paths = ["NotRegridded/EqualClassPerTime/trained_models/2026-05-25_11_17_44_sel_vars_XGB_seed=42"]

    ## Dataset 
    regridded = ["False"]
    sampling_strategy = ["equal class per time"]
    #cv_strategy = "StratifiedKFold" #"StratifiedKFold" or "TemporalStratifiedKFold". This parameter is only used to save the model to the correct folder

    #variables = ['conservative_temperature', 'absolute_salinity', 'zoo_meso', 'zoo_micro', 'alka', 'Fe_big', 'CaCO3', 'CHL', 'dia_chl', 'dia_Fe','DIC', 'DOC', 'dia_Si', 'Fe', 'GOC', 'GSI', 'CHL_nano', 'nanophyto_Fe', 'NH4', 'NO3', 'PP', 'O2', 'PAR', 'PH', 'dia', 'phyto', 'nanophyto', 'PO4', 'POC', 'Fe_small']
    variables = ["phyto", "zoo_meso", "GOC", "POC", "NO3", "PAR", "alka", "O2", "conservative_temperature", "absolute_salinity"]

    #variables = ['conservative_temperature', 'absolute_salinity']

    ## SHAP type
    shap_type = "interventional" # "interventional" or "tree_path_dependent". 

    ## Machine learning
    # Train-test split
    train_test_ratio = (0.75, 0.25)
    for _path, _regrid, _sampling in zip(model_paths, regridded, sampling_strategy):
        ## Load model and data
        print(f"Processing model: {_path}")
        res_folder = base_path / _path

        model = xgboost.XGBClassifier()
        model.load_model(res_folder / "model.json")

        df = load_obs_dataset(root_folder=project_root, regrid=_regrid, sampling_strategy=_sampling, date="2020-01-01")

        # if test:
        #     df = df.sample(n=500000, random_state=42)

        X_train, X_val, Y_train, Y_val = splitter.split(df, train_test_ratio, _sampling)
        del df
        del X_train, Y_train

        if shap_type == "interventional":
            X_bg, X_val, Y_bg, Y_val = get_background_dataset(X_val, Y_val, n_samples_per_class=100)
            explainer = shap.TreeExplainer(model, data=X_bg[variables], feature_perturbation="interventional")
            shap_values = explainer(X_val[variables]) # Shape: (n_samples, n_variables, n_classes (3))
            file_name = "shap_interventional"

        elif shap_type == "tree_path_dependent":
            ## Calculate SHAP values
            explainer = shap.TreeExplainer(model)
            shap_values = explainer(X_val[variables]) # Shape: (n_samples, n_variables, n_classes (3))
            file_name = "shap_tree_path_dependent"

        # var_symbols = []
        # for ii, var in enumerate(variables):
        #     symbol = "${}$".format(variable_settings.loc[var, 'symbol'])
        #     match symbol:
        #         case "$$": var_symbols.append(var)
        #         case _: var_symbols.append(symbol)

        # shap_values.feature_names = var_symbols

        # Save shap_values to model_path
        file_name += "_TEST.joblib" if test else ".joblib"
        joblib.dump(shap_values, res_folder / file_name)


# Separate plots for each class
# for cl in range(3):
#     fig, ax = plt.subplots(figsize=(8, 6))
#     shap.plots.beeswarm(shap_values[:, :, cl], ax=ax, plot_size=None)
#     fig.tight_layout()
#     fig.savefig(f"{model_path}shapely_inside_eddy={cl}.jpg", dpi=300)
# fig, ax = plt.subplots(figsize=(8, 6))
# shap.plots.beeswarm(shap_values[:, :, 1], ax=ax, plot_size=None)  # For class 1
# fig.tight_layout()
# fig.savefig(f"{model_path}shapely.png", dpi=300)


