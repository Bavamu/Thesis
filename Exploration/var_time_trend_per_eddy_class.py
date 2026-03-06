import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os

import sys
sys.path.insert(1, '/nethome/6281281/Thesis/')
from functions import VariableLabelFormatter as vlf

variable_settings = pd.read_csv("/nethome/6281281/Thesis/variables.csv", sep=";").fillna("")
variable_settings.set_index('variable_name', inplace=True)

def var_time_trend(ax, df, var):
    eddy_classes = {0:"Outside", 1:"Periphery", 2:"Core"}
    #colors = {2:"red", 1:"darkgreen", 0:"blue"}
    colors = {
        0: "#0044FF" ,    # blue
        1: "#00F300",  # green
        2: "#FD0000"       # orange
    }

    # df_mean = df.groupby(['inside_eddy', 'time'])[var].mean().reset_index()
    # df_std = df.groupby(['inside_eddy', 'time'])[var].std().reset_index()

    for class_key, class_name in eddy_classes.items():
        df_class = df[df['inside_eddy'] == class_key]
        df_mean = df_class.groupby(['time'])[var].mean().reset_index()
        df_std = df_class.groupby(['time'])[var].std().reset_index()

        ax.plot(df_mean['time'], df_mean[var], label=class_name, color=colors[class_key])
        ax.fill_between(
            df_mean['time'],
            df_mean[var] - df_std[var],
            df_mean[var] + df_std[var],
            color=colors[class_key],
            alpha=0.2
        )

    ax.tick_params(axis='x', rotation=45)

    ax.set_xlabel('Time')
    ax.set_ylabel(vlf.get_label(var, variable_settings))
    
    ax.legend() 
    ax.set_title(f"Time trend of {vlf.get_desc(var, variable_settings)}")
    ax.legend()



# Real data
load_folder = '/nethome/6281281/Thesis/Data/'
data_file = 'obs_preprocessed_noTime_2020-01-01' # Without extension! 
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
# Time trends for specific variable
#----------------------------------------------------------------------------------------------
# var = 'conservative_temperature'

# fig, ax = plt.subplots(figsize=(10, 8))
# var_time_trend(ax, df, var)
# fig.savefig(os.path.join(results_folder, f'time_trend_{var}.png'), dpi=300)

#----------------------------------------------------------------------------------------------
# Time trends for all variables
#----------------------------------------------------------------------------------------------
for var in variables:
    fig, ax = plt.subplots(figsize=(10, 8))
    var_time_trend(ax, df, var)
    fig.savefig(os.path.join(results_folder, f'trend_{var}.png'), dpi=300)