'''
The BGC variables include phytoplankton, but also two size classes of phytoplankton (nanophytplankton and diatoms). 
In this script, we check whether phyto = nanophyto + DIA in the source (field) data. 
'''

import numpy as np
import pandas as pd
import xarray as xr
import os

import sys
sys.path.insert(1, '/nethome/6281281/Thesis/')
from functions import load_field_data

variable_settings = pd.read_csv('/nethome/6281281/Thesis/variables.csv', sep=';').fillna('')
variable_settings.set_index('variable_name', inplace=True)

## Compare regridded and non-regridded datasets directly from simulations. 
data_folder = '/storage/shared/oceanparcels/input_data/MOi/biomer4v2r1/'
date = np.datetime64('2020-03-07T00:00:00.000000000')

phyto_var_name = variable_settings.loc['phyto', "file_name_source"]
nanophyto_var_name = variable_settings.loc['nanophyto', "file_name_source"]
dia_var_name = variable_settings.loc['dia', "file_name_source"]

ds_phyto = load_field_data(data_folder, date, phyto_var_name, "bgc")
ds_nanophyto = load_field_data(data_folder, date, nanophyto_var_name, "bgc")
ds_dia = load_field_data(data_folder, date, dia_var_name, "bgc")

val_phyto = ds_phyto[phyto_var_name].values
val_nanophyto = ds_nanophyto[nanophyto_var_name].values
val_dia = ds_dia[dia_var_name].values

print(np.all(val_phyto == val_nanophyto + val_dia))

# Pick a random trajectory and check whether phyto = nanophyto + DIA 
# traj_id = 9790
# val_phyto = ds_phyto['phyto'].isel(trajectory=traj_id).values
# val_nanophyto = ds_nanophyto['nanophyto'].isel(trajectory=traj_id).values
# val_dia = ds_dia['dia'].isel(trajectory=traj_id).values
# print(np.all(val_phyto == val_nanophyto + val_dia))