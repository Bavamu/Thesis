import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os

import sys
sys.path.insert(1, '/nethome/6281281/Thesis/')
from functions import VariableLabelFormatter as vlf

variable_settings = pd.read_csv("/nethome/6281281/Thesis/variables.csv", sep=";").fillna("")
variable_settings.set_index('variable_name', inplace=True)

def var_depth_profile(ax, df, var, bin_width=10, plot_std=True):
    eddy_classes = {0:"Outside", 1:"Periphery", 2:"Core"}
    #colors = {2:"red", 1:"darkgreen", 0:"blue"}
    colors = {
        0: "#0044FF" ,    # blue
        1: "#00F300",  # green
        2: "#FD0000"       # orange
    }

    z_bins = np.arange(0, 510, bin_width)

    for class_key, class_name in eddy_classes.items():
        # df_class = df[df['inside_eddy'] == class_key]
        # df_mean = df_class.groupby(['z'])[var].mean().reset_index()
        # df_std = df_class.groupby(['z'])[var].std().reset_index()

        df_class = df[df['inside_eddy'] == class_key]
        for ii in range(0, len(z_bins)-1):
            z_min = z_bins[ii]
            z_max = z_bins[ii+1]
            df_class.loc[(df_class['z'] >= z_min) & (df_class['z'] < z_max), 'z_bin'] = (z_min + z_max) / 2
        df_mean = df_class.groupby(['z_bin'])[var].mean().reset_index()
        df_std = df_class.groupby(['z_bin'])[var].std().reset_index()


        ax.plot(df_mean[var][::-1], -df_mean['z_bin'][::-1], label=class_name, color=colors[class_key])
        if plot_std:
            ax.fill_betweenx(
                -df_mean['z_bin'][::-1],
                df_mean[var][::-1] - df_std[var][::-1],
                df_mean[var][::-1] + df_std[var][::-1],
                color=colors[class_key],
                alpha=0.2
        )

    ax.set_xlabel(vlf.get_label(var, variable_settings), fontsize=16)

    ax.ticklabel_format(style='plain', axis='x')
    ax.set_ylabel('z [m]', fontsize=16)

    ax.set_ylim(-500, 0)

    ax.tick_params(axis='both', labelsize=14)
    
    ax.legend(fontsize=13, loc='upper right') 
    ax.set_title(f"Depth profile of {vlf.get_desc(var, variable_settings)}", fontsize=18)



# Real data
load_folder = '/nethome/6281281/Thesis/Data/'
data_file = 'obs_preprocessed_time_2020-01-01' # Without extension! 
variables = ['conservative_temperature', 'absolute_salinity', 'zoo_meso', 'zoo_micro', 'alka', 'Fe_big', 'CaCO3', 'CHL', 'dia_chl', 'dia_Fe','DIC', 'DOC', 'dia_Si', 'Fe', 'GOC', 'GSI', 'CHL_nano', 'nanophyto_Fe', 'NH4', 'NO3', 'PP', 'O2', 'PAR', 'PH', 'dia', 'phyto', 'nanophyto', 'PO4', 'POC', 'Fe_small']
df = pd.read_parquet(os.path.join(load_folder, data_file + '.parquet'))

results_folder = '/nethome/6281281/Thesis/Results/DataExploration/' + data_file + '/' 
# Test
# import xarray as xr
# from functions import sample_traj
# load_folder = '/nethome/6281281/Thesis/Data/'
# variables = ['conservative_temperature', 'absolute_salinity']
# ds = xr.open_mfdataset(os.path.join(load_folder, 'traj_preprocessed_2020-01-01.nc'))
# ds = sample_traj(ds, 1000)
# df = ds.to_dataframe()

# results_folder = '/nethome/6281281/Thesis/Results/DataExploration/Test/'

#----------------------------------------------------------------------------------------------
# Depth profiles for specific variable
#----------------------------------------------------------------------------------------------
var = 'absolute_salinity'

fig, ax = plt.subplots(figsize=(10, 8))
var_depth_profile(ax, df, var, bin_width=10, plot_std=False)
fig.savefig(os.path.join(results_folder, f'{var}_no_std.png'), dpi=300)

#----------------------------------------------------------------------------------------------
# Depth profiles for all variables
#----------------------------------------------------------------------------------------------

# for var in variables:
#     fig, ax = plt.subplots(figsize=(10, 8))
#     var_depth_profile(ax, df, var, bin_width=10, plot_std=False)
#     fig.savefig(os.path.join(results_folder, f'{var}_no_std.png'), dpi=300)
