import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os

import sys
sys.path.insert(1, '/nethome/6281281/Thesis/')
from functions import VariableLabelFormatter

variable_settings = pd.read_csv("/nethome/6281281/Thesis/variables.csv", sep=";").fillna("")
variable_settings.set_index('variable_name', inplace=True)

def hist_var(ax, df, var, nbins: int=None):
    eddy_classes = {2:"Core", 1:"Periphery", 0:"Outside"}
    #colors = {2:"red", 1:"darkgreen", 0:"blue"}
    colors = {
        2: "#FD0000",       # orange
        1: "#00F300",  # green
        0: "#0044FF"     # blue
    }

    for eddy_class in eddy_classes.keys():
        data = df[df['inside_eddy']==eddy_class][var].dropna()

        if nbins is None:
            nbins = int(np.sqrt(len(data)))
        # Center bins 
        bin_width = (data.max() - data.min()) / nbins
        x_min = data.min() - bin_width
        x_max = data.max() + bin_width

        ax.hist(data, bins=nbins, range=(x_min, x_max), alpha=0.4, label=eddy_classes[eddy_class], color=colors[eddy_class], edgecolor="none", density=True)
    
    formatter = VariableLabelFormatter(variable_settings, var)
    ax.set_xlabel(formatter.get_label())
    
    ax.legend() 
    ax.set_title(f"Histogram of {formatter.Desc}")
    ax.legend()

# Real data
load_folder = '/nethome/6281281/Thesis/Data/'
variables = ['conservative_temperature', 'absolute_salinity', 'zoo_meso', 'zoo_micro', 'alka', 'dia_Fe', 'CaCO3', 'CHL', 'dia_chl', 'dia_Fe2','DIC', 'DOC', 'dia_Si', 'Fe', 'GOC', 'GSI', 'CHL_nano', 'nanophyto_Fe', 'NH4', 'NO3', 'PP', 'O2', 'PAR', 'PH', 'dia', 'phyto', 'nanophyto', 'PO4', 'POC', 'Fe_small']
df = pd.read_parquet(os.path.join(load_folder, 'obs_preprocessed_2020-01-01.parquet'))

results_folder = '/nethome/6281281/Thesis/Results/DataExploration/obs_preprocessed_2020-01-01/'

# Test
# load_folder = '/nethome/6281281/Thesis/Data/'
# variables = ['conservative_temperature', 'absolute_salinity']
# df = pd.read_parquet(os.path.join(load_folder, 'obs_test_2020-01-01.parquet'))

# results_folder = '/nethome/6281281/Thesis/Results/DataExploration/Test/'

#----------------------------------------------------------------------------------------------
#plt.style.use('ggplot')

var = 'PP'

fig, ax = plt.subplots()
hist_var(ax, df, var, nbins=10)

## Specific x-limits

# Phyto 
# ax.set_xlim(0.025, 0.16)

# Absolute Salinity
#ax.set_xlim(35, 35.11)

# Primary Production (ALSO SET BINS TO 10)
ax.set_xlim(0, 0.10)

fig.savefig(os.path.join(results_folder, f'hist_{var}.png'), dpi=300)


