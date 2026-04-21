## Note: don't name this file "shap.py" (= name of the imported library) or "shapely.py" (in functions.py, cartopy is imported, which imports the geospatial library shapely)

#import numpy as np
import matplotlib.pyplot as plt
import xarray as xr
import pandas as pd
import os
import xgboost
import joblib

import shap

import sys
sys.path.insert(1, '/nethome/6281281/Thesis/Classification')
from functions_ml import splitter, get_accuracy, get_accuracy_hyperparameter, grid_search, acc_hyperparameter_plot
sys.path.insert(1, '/nethome/6281281/Thesis/')

variable_settings = pd.read_csv("/nethome/6281281/Thesis/variables.csv", sep=";").fillna("")
variable_settings.set_index('variable_name', inplace=True)

# For some reason, importing load_obs_dataset from functions causes a circular import error. So I copy the function here.
def load_obs_dataset(regrid:bool, sampling_strategy:str, date:str, pca=False):
    data_folder = "/nethome/6281281/Thesis/Data/Observations/"

    regrid_folder = "Regridded" if regrid else "NotRegridded"
    if pca:
        regrid_folder += "_PCA/"
    else:
        regrid_folder += "/"

    match sampling_strategy:
        case 'equal class': sampling_folder = "EqualClass/"
        case 'equal class per time': sampling_folder = "EqualClassPerTime/"

    file_name = f"{date}_principal_components.parquet" if pca else f"{date}.parquet"

    file_path = os.path.join(data_folder, regrid_folder, sampling_folder, file_name)
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"No file found at {file_path}. Please check the path and filename.")
    
    df = pd.read_parquet(file_path)
    return df

### Data preprocessing
## Preprocessed data loading
#------------------------------------------------------------------------------------------------------
test = False

base_path = "/nethome/6281281/Thesis/Results/Classification/XGBoost/"
model_paths = ["NotRegridded/EqualClass/trained_models/2026-04-21_11:02:53", 
               "NotRegridded/EqualClassPerTime/trained_models/2026-04-21_11:02:26",
               "Regridded/EqualClass/trained_models/2026-04-21_11:01:50", 
               "Regridded/EqualClassPerTime/trained_models/2026-04-21_11:01:24"
            ]

## Dataset 
regridded = ["False", "False", "True", "True"]
sampling_strategy = ["equal class", "equal class per time", "equal class", "equal class per time"]
#cv_strategy = "StratifiedKFold" #"StratifiedKFold" or "TemporalStratifiedKFold". This parameter is only used to save the model to the correct folder

variables = ['conservative_temperature', 'absolute_salinity', 'zoo_meso', 'zoo_micro', 'alka', 'Fe_big', 'CaCO3', 'CHL', 'dia_chl', 'dia_Fe','DIC', 'DOC', 'dia_Si', 'Fe', 'GOC', 'GSI', 'CHL_nano', 'nanophyto_Fe', 'NH4', 'NO3', 'PP', 'O2', 'PAR', 'PH', 'dia', 'phyto', 'nanophyto', 'PO4', 'POC', 'Fe_small']
#variables = ['conservative_temperature', 'absolute_salinity']

## Machine learning
# Train-test split
train_test_ratio = (0.75, 0.25)

#------------------------------------------------------------------------------------------------------
### Execution
for _path, _regrid, _sampling in zip(model_paths, regridded, sampling_strategy):
    ## Load model and data
    print(f"Processing model: {_path}")
    res_folder = os.path.join(base_path, _path)

    model = xgboost.XGBClassifier()
    model.load_model(os.path.join(res_folder, "model.json"))

    df = load_obs_dataset(regrid=_regrid, sampling_strategy=_sampling, date="2020-01-01")

    if test:
            df = df.sample(n=1000, random_state=42)

    X_train, X_val, Y_train, Y_val = splitter.split(df, train_test_ratio, _sampling)
    del df
    del X_train, Y_train


    #------------------------------------------------------------------------------------------------------
    ## Calculate SHAP values
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_val[variables]) # Shape: (n_samples, n_variables, n_classes (3))

    ## Get shap values directly from xgboost model (doesn't work with sklearn wrapper)
    # n_jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
    # shap_values = model.predict(X_val[variables], pred_contribs=True, n_jobs=n_jobs)

    var_symbols = []
    for ii, var in enumerate(variables):
        symbol = "${}$".format(variable_settings.loc[var, 'symbol'])
        match symbol:
            case "$$": var_symbols.append(var)
            case _: var_symbols.append(symbol)

    shap_values.feature_names = var_symbols

    # Save shap_values to model_path
    file_name = "shap_values_TEST.joblib" if test else "shap_values.joblib"
    joblib.dump(shap_values, os.path.join(res_folder, file_name))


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


