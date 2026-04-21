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

def var_depth_profile(ax, df, var, **kwargs):
    eddy_classes = {0: 'Outside', 1: 'Periphery', 2: 'Core'}
    colors = {
        0: '#0044FF',
        1: '#00F300',
        2: '#FD0000'
    }

    bin_width = kwargs.get('bin_width', 10)
    max_depth = kwargs.get('max_depth', 600)
    plot_std = kwargs.get('plot_std', True)

    z_bins = np.arange(0, max_depth + bin_width, bin_width)

    for class_key, class_name in eddy_classes.items():
        df_class = df[df['inside_eddy'] == class_key].copy()
        for ii in range(0, len(z_bins) - 1):
            z_min = z_bins[ii]
            z_max = z_bins[ii + 1]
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
    ax.set_ylim(-max_depth, 0)
    ax.tick_params(axis='both', labelsize=14)
    ax.legend(fontsize=13, loc='upper right')
    ax.set_title(f"Depth profile of {vlf.get_desc(var, variable_settings)}", fontsize=18)
#----------------------------------------------------------------------------------
## Dataset 
regridded = True
sampling_strategy = 'equal class per time' # 'equal class' or 'equal class per time'
pca = False

# variables_ = ['conservative_temperature', 'absolute_salinity', 'zoo_meso', 'zoo_micro', 'alka', 'Fe_big', 'CaCO3', 'CHL', 'dia_chl', 'dia_Fe','DIC', 'DOC', 'dia_Si', 'Fe', 'GOC', 'GSI', 'CHL_nano', 'nanophyto_Fe', 'NH4', 'NO3', 'PP', 'O2', 'PAR', 'PH', 'dia', 'phyto', 'nanophyto', 'PO4', 'POC', 'Fe_small']

# variable ordered according to PCA groups
variables = ["CHL", "CHL_nano", "phyto", "nanophyto", "nanophyto_Fe", "dia","dia_Fe", "dia_chl", "DOC", "NH4", "zoo_meso", "zoo_micro", "PH","CaCO3", "GOC", "Fe_big", "GSI", "Fe", "NO3", "PO4", "DIC", "Fe_small", "POC", "PP", "PAR", "alka", "conservative_temperature", "absolute_salinity", "dia_Si", "O2"]


df = load_obs_dataset(regrid=regridded, sampling_strategy=sampling_strategy, date="2020-01-01", pca=pca)

## Create folder for results
reg = 'Regridded' if regridded else 'NotRegridded'
sampl = 'EqualClassPerTime' if sampling_strategy == 'equal class per time' else 'EqualClass'
# results_folder = f"/nethome/6281281/Thesis/Results/Exploration/Observations/{reg}/{sampl}/VariableDepthProfiles/"
# os.makedirs(results_folder, exist_ok=True)

fn = f"summary_depth_profile_{reg}_{sampl}.png"

#----------------------------------------------------------------------------------

## Create depth profile for ALL variables
fig, axs = plt.subplots(nrows=5, ncols=6, figsize=(30, 25))
axs = axs.flatten()
for i, var in enumerate(variables):
    var_depth_profile(axs[i], df, var, bin_width=10, max_depth=600, plot_std=True)
    axs[i].tick_params(axis='both', labelsize=12)
    axs[i].set_title(f"{vlf.get_desc(var, variable_settings)}", fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join("/nethome/6281281/Thesis/Exploration/VariableTrends", fn), dpi=300)
plt.show()