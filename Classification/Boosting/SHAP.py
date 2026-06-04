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
from Classification.functions_ml import splitter, get_SHAP_background_dataset

variable_settings = pd.read_csv(project_root / "variables.csv", sep=",").fillna("")
variable_settings.set_index('variable_name', inplace=True)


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
    regridded = [False]
    sampling_strategy = ["equal class per time"]
    #cv_strategy = "StratifiedKFold" #"StratifiedKFold" or "TemporalStratifiedKFold". This parameter is only used to save the model to the correct folder

    #variables = ['conservative_temperature', 'absolute_salinity', 'zoo_meso', 'zoo_micro', 'alka', 'Fe_big', 'CaCO3', 'CHL', 'dia_chl', 'dia_Fe','DIC', 'DOC', 'dia_Si', 'Fe', 'GOC', 'GSI', 'CHL_nano', 'nanophyto_Fe', 'NH4', 'NO3', 'PP', 'O2', 'PAR', 'PH', 'dia', 'phyto', 'nanophyto', 'PO4', 'POC', 'Fe_small']
    variables = ["phyto", "zoo_meso", "GOC", "POC", "NO3", "PAR", "alka", "O2", "conservative_temperature", "absolute_salinity"]

    #variables = ['conservative_temperature', 'absolute_salinity']

    ## SHAP type
    shap_type = "interventional" # "interventional" or "tree path dependent". 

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

        X_train, X_val, Y_train, Y_val = splitter.split(df, train_test_ratio, _sampling)
        del df
        del X_train, Y_train

        # To use get_SHAP_background_dataset, we need a dataset with equal number of samples per class per time. Hence, we can't use random sampling for testing purposes. Instead, we use get_SHAP_background_dataset itself to create a test set with equal number of samples per class per time. 
        if test:
            X_val, _, Y_val, _ = get_SHAP_background_dataset(X_val, Y_val, n_samples_per_class=380) 

        if shap_type == "interventional":
            X_bg, X_val, Y_bg, Y_val = get_SHAP_background_dataset(X_val, Y_val, n_samples_per_class=100)
            explainer = shap.TreeExplainer(model, data=X_bg[variables], feature_perturbation="interventional")
            shap_values = explainer(X_val[variables]) # Shape: (n_samples, n_variables, n_classes (3))
            file_name = "shap_interventional"

        elif shap_type == "tree path dependent":
            ## Calculate SHAP values
            explainer = shap.TreeExplainer(model)
            shap_values = explainer(X_val[variables]) # Shape: (n_samples, n_variables, n_classes (3))
            file_name = "shap_tree_path_dependent"

        # Save shap_values to model_path
        file_name += "_TEST.joblib" if test else ".joblib"
        joblib.dump(shap_values, res_folder / file_name)

        # Save the indices of the validation set to model_path
        indices = X_val.index.values.astype(int)
        fn_ind = "indices_shap_interventional_TEST.txt" if test else "indices_shap_interventional.txt"

        np.savetxt(res_folder / fn_ind, indices)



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


