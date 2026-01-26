import xarray as xr
import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from statsmodels.tsa.stattools import acf
#from sample_trajectories import trajectorySampler

def sample_eddy_class(ds, eddy_class):
    inside_eddy_mask = ds['inside_eddy'] == eddy_class
    traj_mask = inside_eddy_mask.all(dim='obs')

    return ds.isel(trajectory=traj_mask.values)
    

def get_autocorr_trends(ds, variables, n_lags=None):
    #df = df[variables]#.reset_index(drop=True)
    corr_dict = {}
    std_dict = {}

    for j, var in enumerate(variables):
        df = ds[var].to_dataframe().dropna(how='any')
        
        traj_ids = df.index.get_level_values(0).unique()
        Ntraj = len(traj_ids)
        Nobs = df.index.get_level_values(1).nunique()

        if n_lags:
            Nlags = n_lags
        else:
            Nlags = Nobs
        time = 3*np.arange(Nlags)

        corr_dict["time"] = time if j==0 else corr_dict["time"]
        std_dict["time"] = time if j==0 else std_dict["time"]
    
        autocorr_arr = np.zeros((Ntraj, Nlags))
        for i, traj in enumerate(traj_ids):
            # Is it necessary to demean the data before computing autocorrelation?
            # var_values = df_var.loc[traj].values
            # var_mean = np.nanmean(var_values)
            # var_values_centered = var_values - var_mean
            # autocorr_arr[i, :] = acf(var_values_centered, nlags=Nlags-1, fft=True)

            var_values = df.loc[traj].values
            autocorr_arr[i, :] = acf(var_values, nlags=Nlags-1, fft=True)

        corr_dict[var] = np.nanmean(autocorr_arr, axis=0)
        std_dict[var] = np.nanstd(autocorr_arr, axis=0)
    corr_df = pd.DataFrame.from_dict(corr_dict).set_index('time')
    std_df = pd.DataFrame.from_dict(std_dict).set_index('time')
    
    return time, corr_df, std_df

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

variables = ['conservative_temperature', 'absolute_salinity', 'zoo_meso', 'zoo_micro', 'alka', 'dia_Fe', 'CaCO3', 'CHL', 'dia_chl', 'dia_Fe2','DIC', 'DOC', 'dia_Si', 'Fe', 'GOC', 'GSI', 'CHL_nano', 'nanophyto_Fe', 'NH4', 'NO3', 'PP', 'O2', 'PAR', 'PH', 'dia', 'phyto', 'nanophyto', 'PO4', 'POC', 'Fe_small']
#variables = ['zoo_meso', 'absolute_salinity']

# Real data
load_folder = '/nethome/6281281/Thesis/Data/'
ds_path = os.path.join(load_folder, 'ds_preprocessed_2020-01-01.zarr')
results_folder = '/nethome/6281281/Thesis/Results/DataExploration/LagTimes/2020_01_01/'

# Test data
# load_folder = '/nethome/6281281/Thesis/Data/'
# ds_path = os.path.join(load_folder, 'ds_test_ML_2020.zarr')
# results_folder = '/nethome/6281281/Thesis/Results/DataExploration/LagTimes/Test/'

# Open dataset and convert to DataFrame
ds = xr.open_mfdataset(ds_path)

## Get autocorrelation trends for entire dataset
time, df_corr, df_std = get_autocorr_trends(ds, variables, n_lags=150)
df_lag_times = get_autocorr_times(time, df_corr)


os.makedirs(results_folder, exist_ok=True)
df_corr.to_csv(os.path.join(results_folder, 'df_corr.csv'))
df_std.to_csv(os.path.join(results_folder, 'df_std.csv'))
df_lag_times.to_csv(os.path.join(results_folder, 'df_lag_times.csv'))

# Get autocorrelation times for core trajectories
# ds_core = sample_eddy_class(ds, 2)
# time_core, df_corr_core, df_std_core = get_autocorr_trends(ds_core, variables, n_lags=150)
# df_lag_times_core = get_autocorr_times(time_core, df_corr_core) 
# df_corr_core.to_csv(os.path.join(results_folder, 'df_corr_core.csv'))
# df_std_core.to_csv(os.path.join(results_folder, 'df_std_core.csv'))
# df_lag_times_core.to_csv(os.path.join(results_folder, 'df_lag_times_core.csv'))

## Get autocorrelation trends for each inside eddy class
# for ii, eddy_class in enumerate(["Outside", "Periphery", "Core"]):
#     ds_eddy = sample_eddy_class(ds, ii)
#     time, df_corr, df_std = get_autocorr_trends(ds_eddy, variables, n_lags=100)
#     df_lag_times = get_autocorr_times(time, df_corr)
#     print(f"Autocorrelation times for eddy class {eddy_class}:")
#     print(df_lag_times)

## Plot all variables 
# fig, ax = plt.subplots(figsize=(10, 6))
# plot_autocorr(ax, time, df_corr, variables)
# fig.tight_layout()
# fig.savefig('/nethome/6281281/Thesis/autocorrelation_plot.png', dpi=300)


# # Order variables by autocorr_time
# ordered_vars = df_lag_times.sort_values('autocorr_time', ascending=False).index

# ## Plot only first 4 variables with shortest autocorr_time
# fig, ax = plt.subplots(figsize=(10, 6))
# plot_autocorr(ax, time, df_corr, ordered_vars[:4])
# fig.tight_layout()
# fig.savefig('/nethome/6281281/Thesis/autocorrelation_plot.png', dpi=300)

# ax.axhline(1/np.e, color='k', linestyle='--', label='1/e threshold')
# ax.set_xlabel('Time [h]')
# ax.set_ylabel('Autocorrelation')
# ax.legend()

# plt.tight_layout()
# fig.savefig('/nethome/6281281/Thesis/autocorrelation_plot.png', dpi=300)

# print("Autocorrelation times:")    
# for var, tau in autocorr_times.items():
#     print(f"{var}: {tau:.2f}")

# max_tau = max(autocorr_times.values())
# max_var = max(autocorr_times, key=autocorr_times.get)
# print(f"Max autocorrelation time: {max_tau:.2f} (variable: {max_var})")