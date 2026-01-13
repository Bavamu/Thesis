import xarray as xr
import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

import sys
sys.path.insert(1, '/nethome/6281281/Thesis/Classification')
from functions_ml import train_test_split, get_accuracy, saver
from statsmodels.tsa.stattools import acf

def calculate_velocities():
    ""


variables = ['zoo_meso', 'zoo_micro', 'alka', 'dia_Fe', 'CaCO3', 'CHL', 'dia_chl', 'dia_Fe2','DIC', 'DOC', 'dia_Si', 'Fe', 'GOC', 'GSI', 'CHL_nano', 'nanophyto_Fe', 'NH4', 'NO3', 'PP', 'O2', 'PAR', 'PH', 'dia', 'phyto', 'nanophyto', 'PO4', 'POC', 'Fe_small']

# # Real data
# load_folder = '/nethome/6281281/Thesis/Data/'
# df = pd.read_parquet(os.path.join(load_folder, 'preprocessed_2020-01-01.parquet'))

# Test data
load_folder = '/nethome/6281281/Thesis/Data/'
df = pd.read_parquet(os.path.join(load_folder, 'preprocessed_test_ML.parquet'))

df = df[variables]
autocorr_values = {}

for col in df.select_dtypes(include=[np.number]).columns:
    series = df[col].dropna()
    if len(series) > 1:
        #acf_vals = acf(series, nlags=min(100, len(series)//2), fft=True)
        # Integrated autocorrelation time: 1 + 2 * sum(acf[1:])
        #tau = 1 + 2 * np.sum(acf_vals[1:])

        autocorr_values[col] = acf(series)


# fig, ax = plt.subplots(figsize=(10, 6))
# for var, acf_vals in autocorr_values.items():
#     ax.plot(acf_vals, label=var)
# fig.savefig('/nethome/6281281/Thesis/autocorrelation_plot.png', dpi=300)

# print("Autocorrelation times:")    
# for var, tau in autocorr_values.items():
#     print(f"{var}: {tau:.2f}")