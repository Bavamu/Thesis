import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os

import sys
sys.path.insert(1, '/nethome/6281281/Thesis/')
from functions import VariableLabelFormatter as vlf

variable_settings = pd.read_csv("/nethome/6281281/Thesis/variables.csv", sep=";").fillna("")
variable_settings.set_index('variable_name', inplace=True)

#colors = {2:"red", 1:"green", 0:"dodgerblue"}
colors = {
    2: "#FD0000",       # orange
    1: "#00F300",  # green
    0: "#0044FF"     # blue
}

def hist_var(ax, df, var, nbins: int=None):
    eddy_classes = {2:"Core", 1:"Periphery", 0:"Outside"}

    for eddy_class in eddy_classes.keys():
        data = df[df['inside_eddy']==eddy_class][var].dropna()

        if nbins is None:
            nbins = int(np.sqrt(len(data)))
        # Center bins 
        bin_width = (data.max() - data.min()) / nbins
        print(f"Data range: {data.min()} - {data.max()}")
        x_min = data.min() - bin_width
        x_max = data.max() + bin_width

        ax.hist(data, bins=nbins, range=(x_min, x_max), alpha=0.4, label=eddy_classes[eddy_class], color=colors[eddy_class], edgecolor="none", density=True)
    
    ax.set_xlabel(vlf.get_label(var, variable_settings))
    
    ax.legend() 
    ax.set_title(f"Histogram of {vlf.get_desc(var,variable_settings)}")
    ax.legend()

def hist_time(ax, df, nbins: int=30):
    eddy_classes = {2:"Core", 1:"Periphery", 0:"Outside"}
    time_min = df['time'].min()
    time_max = df['time'].max()
    ax.set_xlim(time_min, time_max) 


    for eddy_class in eddy_classes.keys():
        data = df[df['inside_eddy']==eddy_class]['time'].dropna()

        ax.hist(data, bins=nbins, alpha=0.4, label=eddy_classes[eddy_class], color=colors[eddy_class], edgecolor="none", density=True)
    
    ax.xaxis.set_major_locator(plt.MaxNLocator(nbins=10))
    ax.tick_params(axis='x', rotation=30)
    ax.tick_params(axis='both', labelsize=14)
    #ax.set_xlabel("Time", fontsize=16)
    #ax.set_title("Histogram of Time")
    ax.legend(fontsize=16)

def hist_coord(ax, df, coord, nbins: int=30):
    eddy_classes = {2:"Core", 1:"Periphery", 0:"Outside"}

    for eddy_class in eddy_classes.keys():
        data = df[df['inside_eddy']==eddy_class][coord].dropna()

        ax.hist(data, bins=nbins, alpha=0.4, label=eddy_classes[eddy_class], color=colors[eddy_class], edgecolor="none", density=True)
    
    ax.set_xlabel(coord.capitalize(), fontsize=14)
    ax.set_title(f"Histogram of {coord.capitalize()}")
    ax.legend(fontsize=16)

# Real data
load_folder = '/nethome/6281281/Thesis/Data/'
data_file = 'obs_preprocessed_noTime_2020-01-01' # Without extension! 
variables = ['conservative_temperature', 'absolute_salinity', 'zoo_meso', 'zoo_micro', 'alka', 'Fe_big', 'CaCO3', 'CHL', 'dia_chl', 'dia_Fe','DIC', 'DOC', 'dia_Si', 'Fe', 'GOC', 'GSI', 'CHL_nano', 'nanophyto_Fe', 'NH4', 'NO3', 'PP', 'O2', 'PAR', 'PH', 'dia', 'phyto', 'nanophyto', 'PO4', 'POC', 'Fe_small']
df = pd.read_parquet(os.path.join(load_folder, data_file + '.parquet'))

results_folder = '/nethome/6281281/Thesis/Results/DataExploration/' + data_file + '/' 

# Test
# load_folder = '/nethome/6281281/Thesis/Data/'
# variables = ['conservative_temperature', 'absolute_salinity']
# df = pd.read_parquet(os.path.join(load_folder, 'obs_test_2020-01-01.parquet'))

# results_folder = '/nethome/6281281/Thesis/Results/DataExploration/Test/'

#----------------------------------------------------------------------------------------------
# Histograms for specific variable
#----------------------------------------------------------------------------------------------
#plt.style.use('ggplot')

var = 'alka'

## Specific selection criteria
# Alkalinity
# df = df[(df['time'] >= '2020-01-01') & (df['time'] <= '2020-02-08')]

# fig, ax = plt.subplots()
# hist_var(ax, df, var)

## Specific x-limits

# Conservative Temperature
#ax.set_xlim(4.5, 6.25)

#Phyto 
#ax.set_xlim(0.025, 0.16)

#Absolute Salinity
#ax.set_xlim(35.02, 35.11)

#Primary Production (ALSO SET BINS TO 10)
#ax.set_xlim(0, 0.10)

# Alkalinity
# ax.set_xlim(2364, 2369.5)

# fig.savefig(os.path.join(results_folder, f'hist_{var}_2020-01-01_to_2020-02-08.png'), dpi=300)

#----------------------------------------------------------------------------------------------
# Histograms of time, lon, lat, z
#----------------------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 8))
hist_time(ax, df, nbins=30)
fig.tight_layout()
fig.savefig(os.path.join(results_folder, f'hist_time.png'), dpi=300)

# fig, ax = plt.subplots(figsize=(10, 8))
# hist_coord(ax, df, 'lon', nbins=30)
# fig.savefig(os.path.join(results_folder, f'hist_lon.png'), dpi=300)

# fig, ax = plt.subplots(figsize=(10, 8))
# hist_coord(ax, df, 'lat', nbins=30)
# fig.savefig(os.path.join(results_folder, f'hist_lat.png'), dpi=300)

# fig, ax = plt.subplots(figsize=(10, 8))
# hist_coord(ax, df, 'z', nbins=30)
# ax.set_xlim(0, 800)
# fig.savefig(os.path.join(results_folder, f'hist_z.png'), dpi=300)