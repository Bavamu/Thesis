# Script to correct wrong variables name in data files. 
# Note: for .zarr files you need to use the ParcelsShared environment 
# and for .parquet files you need to use the ml_py312 environment.

import joblib
import numpy as np
import pandas as pd
import xarray as xr
from pathlib import Path

project_root = Path(__file__).absolute()

# file_path = os.path.join(data_folder, file_name)

def rename(data_folder, file_name, names:dict):
    file_path = os.path.join(data_folder, file_name)

    _, file_extension = os.path.splitext(file_name)

    if file_extension == '.zarr':
        # Open the zarr file as an xarray dataset
        ds = xr.open_zarr(file_path, consolidated=True)
        # Rename a variable, for example, change 'old_var_name' to 'new_var_name'
        ds = ds.rename(names)
        # Save the modified dataset back to a new zarr file
        ds.to_zarr(file_path, mode='w', consolidated=True)
    elif file_extension == '.nc':
        # Open the netCDF file as an xarray dataset
        ds = xr.open_dataset(file_path)
        # Rename a variable, for example, change 'old_var_name' to 'new_var_name'
        ds = ds.rename(names)
        # Save the modified dataset back to a new netCDF file
        ds.to_netcdf(file_path, mode='w')
    elif file_extension == '.parquet':
        # Open the parquet file as a pandas DataFrame
        df = pd.read_parquet(file_path)
        # Rename columns based on the provided dictionary
        df = df.rename(columns=names)
        # Save the modified DataFrame back to a new parquet file
        df.to_parquet(file_path, index=False)
    else:
        raise ValueError("Unsupported file format. Please provide a .zarr, .nc, or .parquet file.")

#def rename_model_features():

rename_dict = {"dia_Fe": "Fe_big",
               "dia_Fe2": "dia_Fe"}

#-------------------------------------------------------------------------------------------------------
## Change variable names in data. 
#-------------------------------------------------------------------------------------------------------

# # Change variable name in traj test data. 
# data_folder = '/nethome/6281281/Thesis/Data/'
# file_name = 'traj_test_2020-01-01.zarr'

# Change variable name in traj test data. 
# data_folder = '/nethome/6281281/Thesis/Data/'
# file_name = 'obs_test_2020-01-01.parquet'

# Change variable name in preprocessed obs data. 
# data_folder = '/nethome/6281281/Thesis/Data/'
# file_name = 'obs_preprocessed_2020-01-01.parquet'

# Change variable name in preprocessed traj data. 
# data_folder = '/nethome/6281281/Thesis/Data/'
# file_name = 'traj_preprocessed_2020-01-01.nc'

## Change variable name in simulation data. 
# data_folder = '/storage/shared/oceanparcels/output_data/data_Arjen/'
# file_name = 'particles_2020-01-01.zarr'

#rename(data_folder, file_name, rename_dict)

# test = pd.read_parquet(os.path.join(data_folder, file_name))
# print(test.columns)

# test = xr.open_dataset(os.path.join(data_folder, file_name))
# print(test.data_vars) 

#-------------------------------------------------------------------------------------------------------
## Change variable names in model feature names. 
#-------------------------------------------------------------------------------------------------------
model_path = project_root / "Thesis" / "Results" / "Classification" / "XGBoost" / "2026-01-15_14_43_00"
model = joblib.load(model_path / "model.joblib")
feature_names = model.get_booster().feature_names.copy()
for ii, feature_name in enumerate(feature_names):
    if feature_name in rename_dict.keys():
        feature_names[ii] = rename_dict[feature_name]

model.get_booster().feature_names = feature_names
joblib.dump(model, model_path / "_model.joblib")