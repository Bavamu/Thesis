'''
Script that checks the name of each BGC variables in the source datasets and outputs the different names and corresponding periods. 
'''

import xarray as xr
import os
import numpy as np

import sys
sys.path.insert(1, '/nethome/6281281/Thesis/')
from functions import load_field_data

bgc_folder = '/storage/shared/oceanparcels/input_data/MOi/biomer4v2r1/'

bgc_on_lorenz = ['zoo2', 'zoo', 'alk', 'bfe', 'caco3', 'chl', 'dchl', 'dfe', 'dic', 'doc', 'dsi', 'fe', 'goc', 'gsi', 'nchl', 'nfe', 'nh4', 'no3', 'nppv', 'o2', 'par', 'ph', 'phy2', 'phyc', 'phy', 'po4', 'poc', 'sfe']
#bgc_on_lorenz = ['alk']

def get_var_name(folder, time, var_name):
    found_name = None 
    try:
        ds = load_field_data(folder, time, var_name, var_type='bgc')
        var_names = list(ds.variables)
        # Remove multiple items from var_names
        items_to_remove = ['deptht_bounds', 'time_centered_bounds', 'time_counter_bounds', 'deptht', 'nav_lat', 'nav_lon', 'time_centered', 'time_counter', 'time_instant_bounds', 'time_instant']
        var_names = [v for v in var_names if v not in items_to_remove]
        assert len(var_names) == 1, f"Expected one variable name for {var_name} at {time}, but found: {var_names}"
        found_name = var_names[0]
    except:
        print(f"File not found for variable {var_name} at time {time}")
    
    return found_name

# All BGC variables on Lorenz
time = np.datetime64('2020-01-04T00:00:00.000000000')

# BGC corresponding to Michael's Parcel simulations
# start = np.datetime64('2018-12-29T00:00:00.000000000')
# end = np.datetime64('2021-10-31T00:00:00.000000000')

output_file = 'bgc_variable_name_periods.txt'

get_var_name(bgc_folder, time, 'alk')