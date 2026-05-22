'''
This script contains the same functions as var_hist_per_eddy_class.ipynb, but generates one large plot ("summary") with histograms for all variables. Creating such a plot takes a long time in a Jupyter notebook. The plot can be used to visually compare variables. 
'''

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os

import sys
sys.path.insert(1, '/nethome/6281281/Thesis/')
from functions import VariableLabelFormatter as vlf
from functions import load_obs_dataset

variable_settings = pd.read_csv('/nethome/6281281/Thesis/variables.csv', sep=',').fillna('')
variable_settings.set_index('variable_name', inplace=True)

colors = {
    2: '#FD0000',
    1: '#00F300',
    0: '#0044FF'
}

def hist_var(ax, df, var, nbins: int = None):
    if nbins == None:
        nbins = int(np.sqrt(len(df)))

    eddy_classes = {2: 'Core', 1: 'Periphery', 0: 'Outside'}

    for eddy_class in eddy_classes.keys():
        data = df[df['inside_eddy'] == eddy_class][var].dropna()

        bins = nbins
        if bins is None:
            bins = int(np.sqrt(len(data)))

        bin_width = (data.max() - data.min()) / bins
        #print(f'Data range: {data.min()} - {data.max()}')
        x_min = data.min() - bin_width
        x_max = data.max() + bin_width

        ax.hist(
            data,
            bins=bins,
            range=(x_min, x_max),
            alpha=0.4,
            label=eddy_classes[eddy_class],
            color=colors[eddy_class],
            edgecolor='none',
            density=False
        )

    ax.set_xlabel(vlf.get_label(var, variable_settings))
    ax.set_title(f"{vlf.get_desc(var, variable_settings)}")
    ax.legend()

def hist_time(ax, df, nbins: int = 30):
    eddy_classes = {2: 'Core', 1: 'Periphery', 0: 'Outside'}
    time_min = df['time'].min()
    time_max = df['time'].max()
    ax.set_xlim(time_min, time_max)

    for eddy_class in eddy_classes.keys():
        data = df[df['inside_eddy'] == eddy_class]['time'].dropna()
        ax.hist(
            data,
            bins=nbins,
            alpha=0.4,
            label=eddy_classes[eddy_class],
            color=colors[eddy_class],
            edgecolor='none',
            density=True
        )

    ax.xaxis.set_major_locator(plt.MaxNLocator(nbins=10))
    ax.tick_params(axis='x', rotation=30)
    ax.tick_params(axis='both', labelsize=14)
    ax.legend(fontsize=16)

def hist_coord(ax, df, coord, nbins: int = 30):
    eddy_classes = {2: 'Core', 1: 'Periphery', 0: 'Outside'}

    for eddy_class in eddy_classes.keys():
        data = df[df['inside_eddy'] == eddy_class][coord].dropna()
        ax.hist(
            data,
            bins=nbins,
            alpha=0.4,
            label=eddy_classes[eddy_class],
            color=colors[eddy_class],
            edgecolor='none',
            density=True
        )

    ax.set_xlabel(coord.capitalize(), fontsize=14)
    ax.set_title(f"Histogram of {coord.capitalize()}")
    ax.legend(fontsize=16)

#----------------------------------------------------------------------------------
## Dataset 
regridded = True
sampling_strategy = 'equal class per time' # 'equal class' or 'equal class per time'
pca = False

# variables = ['conservative_temperature', 'absolute_salinity', 'zoo_meso', 'zoo_micro', 'alka', 'Fe_big', 'CaCO3', 'CHL', 'dia_chl', 'dia_Fe','DIC', 'DOC', 'dia_Si', 'Fe', 'GOC', 'GSI', 'CHL_nano', 'nanophyto_Fe', 'NH4', 'NO3', 'PP', 'O2', 'PAR', 'PH', 'dia', 'phyto', 'nanophyto', 'PO4', 'POC', 'Fe_small']

# variable ordered according to PCA groups
#variables = ["CHL", "CHL_nano", "dia_chl", "phyto", "nanophyto", "nanophyto_Fe", "dia","dia_Fe", "dia_Si", "DOC", "NH4", "zoo_meso", "zoo_micro", "PH","CaCO3", "GOC", "Fe_big", "GSI", "Fe", "NO3", "PO4", "DIC", "Fe_small", "POC", "PP", "PAR", "alka", "conservative_temperature", "absolute_salinity", "O2"]

variables = ["absolute_salinity", "alka", "CaCO3", "CHL", "CHL_nano", "conservative_temperature", "dia", "dia_chl", "dia_Fe", "dia_Si", "DIC", "DOC", "Fe", "Fe_big", "Fe_small", "GOC", "GSI", "nanophyto", "nanophyto_Fe", "NH4", "NO3", "O2", "PAR", "PH", "phyto", "PO4", "POC", "PP", "zoo_meso", "zoo_micro"]

df = load_obs_dataset(regrid=regridded, sampling_strategy=sampling_strategy, date="2020-01-01", pca=pca)

## Create folder for results
reg = 'Regridded' if regridded else 'NotRegridded'
sampl = 'EqualClassPerTime' if sampling_strategy == 'equal class per time' else 'EqualClass'
# results_folder = f"/nethome/6281281/Thesis/Results/Exploration/Observations/{reg}/{sampl}/VariableHistograms/"
# os.makedirs(results_folder, exist_ok=True)

fn = f"summary_histograms_{reg}_{sampl}_alphabetically.png"

#----------------------------------------------------------------------------------

## Create histogram for ALL variables
fig, axs = plt.subplots(nrows=5, ncols=6, figsize=(30, 25))
axs = axs.flatten()
for i, var in enumerate(variables):
    hist_var(axs[i], df, var, nbins = 1000)
    axs[i].tick_params(axis='both', labelsize=12)
    axs[i].set_title(f"{vlf.get_desc(var, variable_settings)}", fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join("/nethome/6281281/Thesis/Exploration/VariableTrends", fn), dpi=300)
plt.show()