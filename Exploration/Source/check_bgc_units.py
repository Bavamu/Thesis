'''
Script that checks the units of each BGC variables in the source datasets and outputs the different units and corresponding periods.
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

    unit = ds[found_name].attrs.get('units', '')
    if unit == '':
        raise ValueError(f"Unit not found for variable {found_name} at time {time}")
    
    return unit

#def check_var_name_change(name_current, name_new):

def get_period_var_unit(var_name, start_date, stop_date, output_txt):
    start = start_date
    delta = np.timedelta64(7, 'D')  # Weekly data

    current = start

    var_unit_current = get_var_name(bgc_folder, current, var_name)

    while current < stop_date:
        current += delta
        try:
            var_unit_new = get_var_name(bgc_folder, current, var_name)
            if (var_unit_new != var_unit_current) & (var_unit_new is not None):
                period = (str(start), str(current - np.timedelta64(7, 'D')))
                output_txt.write(f"\t{var_unit_current}  : {period}\n")
                var_unit_current = var_unit_new
                start = current
        except FileNotFoundError as e:
            print(e)
            continue
    
    # Write the last period
    period = (str(start), str(stop_date))
    output_txt.write(f"\t{var_unit_current}  : {period}\n")

def get_periods_all_vars(var_list, start_date, stop_date, output_file):
    var_list = sorted(var_list)
    with open(output_file, 'w') as output_txt:
        for var in var_list:
            output_txt.write(f"{var}:\n")
            get_period_var_unit(var, start_date, stop_date, output_txt)
            output_txt.write("\n")

# All BGC variables on Lorenz
start = np.datetime64('2008-01-05T00:00:00.000000000')
end = np.datetime64('2024-04-06T00:00:00.000000000')

# BGC corresponding to Michael's Parcel simulations
# start = np.datetime64('2018-12-29T00:00:00.000000000')
# end = np.datetime64('2021-10-31T00:00:00.000000000')

# BGC of 2020-01-01 simulation
# start = np.datetime64('2019-12-28T00:00:00.000000000')
# end = np.datetime64('2020-04-04T00:00:00.000000000')

#-------------------------------------------------------------------------------------------------------
output_file = 'bgc_units_periods.txt'

#get_periods_all_vars(["alk", "dic"], start, end, output_file)
get_periods_all_vars(bgc_on_lorenz, start, end, output_file)