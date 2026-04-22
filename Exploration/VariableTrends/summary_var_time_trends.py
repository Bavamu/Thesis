'''
This script contains the same functions as var_depth_profile_per_eddy_class.ipynb, but generates one large plot ("summary") with depth profiles for all variables. Creating such a plot takes a long time in a Jupyter notebook. The plot can be used to visually compare variables. 
'''

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os

import sys
sys.path.insert(1, '/nethome/6281281/Thesis/')
from functions import VariableLabelFormatter as vlf
from functions import load_obs_dataset

variable_settings = pd.read_csv('/nethome/6281281/Thesis/variables.csv', sep=';').fillna('')
variable_settings.set_index('variable_name', inplace=True)

colors = {
    2: '#FD0000',
    1: '#00F300',
    0: '#0044FF'
}

def var_time_trend(ax, df, var):
    eddy_classes = {0: 'Outside', 1: 'Periphery', 2: 'Core'}
    colors = {
        0: '#0044FF',
        1: '#00F300',
        2: '#FD0000'
    }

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
    ax.set_title(f"Time trend of {vlf.get_desc(var, variable_settings)}")
    ax.legend()
#----------------------------------------------------------------------------------
## Dataset 
regridded = True
sampling_strategy = 'equal class per time' # 'equal class' or 'equal class per time'
pca = False

# variables_ = ['conservative_temperature', 'absolute_salinity', 'zoo_meso', 'zoo_micro', 'alka', 'Fe_big', 'CaCO3', 'CHL', 'dia_chl', 'dia_Fe','DIC', 'DOC', 'dia_Si', 'Fe', 'GOC', 'GSI', 'CHL_nano', 'nanophyto_Fe', 'NH4', 'NO3', 'PP', 'O2', 'PAR', 'PH', 'dia', 'phyto', 'nanophyto', 'PO4', 'POC', 'Fe_small']

# variable ordered according to PCA groups
variables = ["CHL", "CHL_nano", "phyto", "nanophyto", "nanophyto_Fe", "dia","dia_Fe", "dia_chl", "dia_Si", "DOC", "NH4", "zoo_meso", "zoo_micro", "PH","CaCO3", "GOC", "Fe_big", "GSI", "Fe", "NO3", "PO4", "DIC", "Fe_small", "POC", "PP", "PAR", "alka", "conservative_temperature", "absolute_salinity", "O2"]


df = load_obs_dataset(regrid=regridded, sampling_strategy=sampling_strategy, date="2020-01-01", pca=pca)

## Create folder for results
reg = 'Regridded' if regridded else 'NotRegridded'
sampl = 'EqualClassPerTime' if sampling_strategy == 'equal class per time' else 'EqualClass'
# results_folder = f"/nethome/6281281/Thesis/Results/Exploration/Observations/{reg}/{sampl}/VariableDepthProfiles/"
# os.makedirs(results_folder, exist_ok=True)

fn = f"summary_time_trend_{reg}_{sampl}.png"

#----------------------------------------------------------------------------------

## Create time trend for ALL variables
fig, axs = plt.subplots(nrows=5, ncols=6, figsize=(30, 25))
axs = axs.flatten()
for i, var in enumerate(variables):
    var_time_trend(axs[i], df, var)
    axs[i].tick_params(axis='both', labelsize=12)
    axs[i].set_title(f"{vlf.get_desc(var, variable_settings)}", fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join("/nethome/6281281/Thesis/Exploration/VariableTrends", fn), dpi=300)
plt.show()