'''
Script to apply a VAR whitening filter to the preprocessed trajectory data. 
'''
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.api import VAR

import sys
project_root = Path(__file__).absolute().parents[2]
sys.path.insert(0, str(project_root))

from functions import load_prep_traj_dataset

## Whitening filter
def VAR_whitening_filter(X: np.ndarray, print_p=False) -> np.ndarray:
    # X is the data of one trajectory and must have shape: (time, variables)
    model = VAR(X)

    ## Automatically select lag order
    # lag_order = model.select_order(maxlags=14)
    # p = lag_order.aic
    # if print_p:
    #     print(f"Selected lag order (p) for VAR model using AIC: {p}")

    # Automatic order selection not necessary, we know the max lag time, which is far larger than the largest value of maxlags that we can use (=14)
    # fit model
    p = 14
    model_fit = model.fit(p)

    # residuals (prewhitened multivariate data)
    return model_fit.resid


def filter_trajectories(ds):
    num_trajectories = ds.sizes['trajectory']

    # Apply VAR whitening filter to each trajectory in the dataset
    filtered_data = []
    for traj in ds.trajectory:
        traj_data = ds.sel(trajectory=traj)[variables].to_array().T.values  # shape: (time, variables)
        filtered_traj_data = VAR_whitening_filter(traj_data)
        filtered_data.append(filtered_traj_data)

    return np.array(filtered_data)  # shape: (num_trajectories, time, variables)

#-----------------------------------------------------------------------------
### Settings
test = True

## Dataset 
regridded = False
date = "2020-01-01"

variables = ['conservative_temperature', 'absolute_salinity', 'zoo_meso', 'zoo_micro', 'alka', 'Fe_big', 'CaCO3', 'CHL', 'dia_chl', 'dia_Fe','DIC', 'DOC', 'dia_Si', 'Fe', 'GOC', 'GSI', 'CHL_nano', 'nanophyto_Fe', 'NH4', 'NO3', 'PP', 'O2', 'PAR', 'PH', 'dia', 'phyto', 'nanophyto', 'PO4', 'POC', 'Fe_small']

#variables = ['conservative_temperature', 'absolute_salinity', 'Fe_small']

#--------------------------------------------------------------------------------------
## Get autocorrelation times
# Open dataset 
ds = load_prep_traj_dataset(root_folder=project_root, regrid=regridded, date=date) 

if test:
    ds = ds.isel(trajectory=slice(0, 10)) # Use only first 10 trajectories for testing

## Test for one trajectory 
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import acf

data = ds.isel(trajectory=0)[variables].to_array().T.values
scaler = StandardScaler()
scaled_data = scaler.fit_transform(data)

fig, axs = plt.subplots(2, 2, figsize=(10, 10))
filtered_data = VAR_whitening_filter(scaled_data, print_p=True)

axf = axs.flatten()
lag_val = np.arange(0, 151, 1, dtype=int)
for i, var in enumerate(variables[:4]):
    autocor_original = acf(scaled_data[:, i], nlags=150, fft=True)
    autocor_filtered = acf(filtered_data[:, i], nlags=150, fft=True)
    axf[i].scatter(lag_val, autocor_original, label='Original')
    axf[i].scatter(lag_val, autocor_filtered, label='Filtered')
    axf[i].set_title(f'Autocorrelation of {var}')
    axf[i].legend()

fig.savefig('whitening_filter_test.png')
