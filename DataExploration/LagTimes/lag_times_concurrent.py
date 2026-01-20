import xarray as xr
import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from argparse import ArgumentParser
from statsmodels.tsa.stattools import acf
#from sample_trajectories import trajectorySampler

def sample_eddy_class(ds, eddy_class):
    inside_eddy_mask = ds['inside_eddy'] == eddy_class
    traj_mask = inside_eddy_mask.all(dim='obs')

    return ds.isel(trajectory=traj_mask.values)

def get_autocorr_trends(ds, variable, n_lags=None):
    df = ds[variable].to_dataframe().dropna(how='any')

    traj_ids = df.index.get_level_values(0).unique()
    Ntraj = len(traj_ids)
    Nobs = df.index.get_level_values(1).nunique()

    if n_lags:
        Nlags = n_lags
    else:
        Nlags = Nobs
    time = 3*np.arange(Nlags)
    
    autocorr_arr = np.zeros((Ntraj, Nlags))
    for i, traj in enumerate(traj_ids):
        # Is it necessary to demean the data before computing autocorrelation?
        # var_values = df_var.loc[traj].values
        # var_mean = np.nanmean(var_values)
        # var_values_centered = var_values - var_mean
        # autocorr_arr[i, :] = acf(var_values_centered, nlags=Nlags-1, fft=True)

        var_values = df.loc[traj].values
        autocorr_arr[i, :] = acf(var_values, nlags=Nlags-1, fft=True)

    return pd.DataFrame({"corr": np.nanmean(autocorr_arr, axis=0), "std": np.nanstd(autocorr_arr, axis=0)}, index=time)
    
def find_tau(t, y):
    """
    Interpolates to find the value of t where y(t) = 1/e.
    Assumes y is monotonically decreasing and t, y are 1D arrays of the same length.
    Returns np.nan if 1/e is not within the range of y.
    """
    target = 1 / np.e
    if np.any((y[:-1] >= target) & (y[1:] <= target)):
        idx = np.where((y[:-1] >= target) & (y[1:] <= target))[0][0]
        t0, t1 = t[idx], t[idx+1]
        y0, y1 = y[idx], y[idx+1]
        # Linear interpolation
        tau = t0 + (target - y0) * (t1 - t0) / (y1 - y0)
        return tau
    else:
            return np.nan

def get_autocorr_times(time:np.ndarray, df_corr:pd.DataFrame):
    autocorr_times = {}
    for var in df_corr.columns:
        acf_vals = df_corr[var].values
        # Multiply by 3 to get lag time in hours. 
        tau = find_tau(time, acf_vals)
        autocorr_times[var] = tau
    
    df = pd.DataFrame.from_dict(autocorr_times, orient='index', columns=['autocorr_time'])
    return df

def plot_autocorr(ax, time, df_corr, variables):
    for var in variables:
        acf_vals = df_corr[var].values
        ax.plot(time, acf_vals, label=var)

    ax.axhline(1/np.e, color='k', linestyle='--', label='1/e threshold')
    ax.set_xlabel('Time [h]')
    ax.set_ylabel('Autocorrelation')
    ax.legend()



parser = ArgumentParser(description="""Calculate autocorrelation concurrently for multiple trajectories""")
parser.add_argument('--variable', type=str, required=True)
args = parser.parse_args()

# Real data
# load_folder = '/nethome/6281281/Thesis/Data/'
# ds_path = os.path.join(load_folder, 'ds_preprocessed_2020-01-01.zarr')

# Test data
load_folder = '/nethome/6281281/Thesis/Data/'
ds_path = os.path.join(load_folder, 'ds_test_ML_2020.zarr')

# Open dataset and convert to DataFrame
ds = xr.open_mfdataset(ds_path)

## Get autocorrelation trends for entire dataset
corr_df = get_autocorr_trends(ds, args.variable, n_lags=150)

var_results_folder = '/nethome/6281281/Thesis/Results/DataExploration/LagTimes/Test/VarResults'
os.makedirs(var_results_folder, exist_ok=True)

corr_df.to_csv(os.path.join(var_results_folder, f'lag_{args.variable}.csv'))
