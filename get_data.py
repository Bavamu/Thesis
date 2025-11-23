import xarray as xr
import numpy as np
from datetime import datetime, timedelta
import os

def get_release_times(start, stop, period):
    time_strs = []
    current_time = start
    while current_time <= stop:
        time_strs.append(current_time.strftime('%Y-%m-%d'))
        current_time += timedelta(days=period)
    return time_strs

def get_list_of_zarr(folder, time_strs):
    files = os.listdir(folder)
    sel_files = []
    for file in files:
        for time_str in time_strs:
            if (file.endswith('.zarr') & (time_str in file)):
                sel_files.append(os.path.join(folder, file))
    if not sel_files:
        raise FileNotFoundError(f"No .zar files found in {folder} with '{time_str}' in the filename.")
    return sel_files

def combine_zarr_into_one(list_of_zarr, water_only=True):
    ds = xr.open_mfdataset(list_of_zarr, concat_dim="trajectory", combine="nested", engine='zarr')

    # Optionally select only water particles (particle_class == 0)
    if water_only:
    # To select only water particles we look at the particle_class variable, which only has the trajectory dimension. 
    # We convert to a numpy array, because xarray does not support boolean indexing of a DataArray with another DataArray.
        indices = ds.particle_class.values == 0 
        ds = ds.isel(trajectory=indices).drop_vars('particle_class')
    return ds

# Function that saves water particle data of each zarr file into a new zarr file
def save_zarr_to_zarr(list_of_zarr, save_path,water_only=True):
    
    for zarr_file in list_of_zarr:
        ds = xr.open_zarr(zarr_file)
        
        if water_only:
            indices = ds.particle_class.values == 0 
            ds = ds.isel(trajectory=indices).drop_vars('particle_class')
        
        ds.to_zarr(os.path.join(save_path, os.path.basename(zarr_file)), mode='w')

#=========================================================================================================================
def get_list_of_nc(folder, time_strs, variable):
    variable_substr = f"daily_{variable}"

    files = os.listdir(folder)
    sel_files = []

    for file in files:
        for time_str in time_strs:
            if (file.endswith('.nc') & (time_str in file) & (variable_substr in file)):
                sel_files.append(os.path.join(folder, file))
    if not sel_files:
        raise FileNotFoundError(f"No .nc files found in {folder} with '{time_str}' and '{variable_substr}' in the filename.")
    return sel_files

def select_LBE_area(ds_field:xr.Dataset, LBE_bounds:tuple):
    lon_min, lon_max, lat_min, lat_max, z_min, z_max = LBE_bounds

    # lon_vals = ds_field.isel(y = 0).nav_lon.values
    # mask_lon = (lon_vals >= lon_min) & (lon_vals <= lon_max)
    # lat_vals = ds_field.isel(x = 0).nav_lat.values
    # mask_lat = (lat_vals >= lat_min) & (lat_vals <= lat_max)
    # depth_vals = ds_field.deptht.values
    # mask_depth = (depth_vals >= z_min) & (depth_vals <= z_max)
    # return ds_field.isel(x=mask_lon, y=mask_lat, deptht=mask_depth)

    # lon_vals = ds_field.nav_lon.values
    # mask_lon = (lon_vals >= lon_min) & (lon_vals <= lon_max)
    # #ds = ds_field.isel(x=mask_lon)
    # lat_vals = ds_field.nav_lat.values
    # mask_lat = (lat_vals >= lat_min) & (lat_vals <= lat_max)

    # mask_2d = mask_lon & mask_lat
    # ds = ds_field[mask_2d]
    # #ds = ds.isel(y=mask_lat)
    # depth_vals = ds_field.deptht.values
    # mask_depth = (depth_vals >= z_min) & (depth_vals <= z_max)
    # ds = ds.isel(deptht=mask_depth)

    mask_lat = (ds_field.nav_lat >= lat_min) & (ds_field.nav_lat <= lat_max)
    mask_lon = (ds_field.nav_lon >= lon_min) & (ds_field.nav_lon <= lon_max)
    mask_depth = (ds_field.deptht >= z_min) & (ds_field.deptht <= z_max)
    
    mask = mask_lon & mask_lat & mask_depth
    ds = ds_field.where(mask, drop=True)
    return ds

def combine_field_nc(list_T_files, list_S_files, start, stop, LBE_bounds:tuple):

    timestamps = np.arange(start, stop + np.timedelta64(1, 'D'), dtype='datetime64[D]')
    ds_list = []

    # Combine temperature and salinity datasets based on matching timestamps
    for ts in timestamps:
        time_str = np.datetime_as_string(ts, unit='D')
        T_file = [t_file for t_file in list_T_files if time_str in t_file]
        S_file = [s_file for s_file in list_S_files if time_str in s_file]
        if not T_file:
            raise FileNotFoundError(f"Missing T file for date {time_str}")
        if not S_file:
            raise FileNotFoundError(f"Missing S file for date {time_str}")
        elif len(T_file) > 1 or len(S_file) > 1:
            raise ValueError(f"Multiple T or S files found for date {time_str}")
        
        ds_T = select_LBE_area(xr.open_dataset(T_file[0]), LBE_bounds)
        ds_S = select_LBE_area(xr.open_dataset(S_file[0]), LBE_bounds)
        #print(ds_T.nav_lon.values)
        #print(ds_S.nav_lon.values)
        #print(np.any(ds_T['votemper'].nav_lon.values == ds_S["vosaline"].nav_lon.values))
        #ds_combined = xr.Dataset({"T": ds_T['votemper'], "S": ds_S['vosaline']})
        #ds_combined = ds_combined.expand_dims({'time': [ds_T.time_counter.values[0]]})
        #ds_list.append(ds_combined)

        ds_T["S"] = ds_S['vosaline']
        ds_T = ds_T.rename({'votemper': 'temperature'})
        ds_T = ds_T.expand_dims({'time': [ds_T.time_counter.values]})
        
        ds_list.append(ds_T)
        print(ds_T.dims)
    ds_field = xr.concat(ds_list, dim="time")
        
    return ds_field


def add_T_S_to_particles(ds_particles, ds_field):
    # Interpolate temperature and salinity from field dataset to particle locations
    ds_particles = ds_particles.assign(
        temperature=xr.interp(ds_particles, ds_field, method='nearest')['temperature'],
        salinity=xr.interp(ds_particles, ds_field, method='nearest')['salinity']
    )
    return ds_particles

particle_folder = '//storage//shared//oceanparcels//output_data//data_Michael//EddyPlasticEntrainment//data//simulation//fibrel'
field_folder = '/storage/shared/oceanparcels/input_data/MOi/GLO12/'
save_folder = './Data'

start = datetime(2019, 1, 1)
stop = datetime(2019, 1, 5)

# time_strs = get_release_times(start, stop, period=7) 
# sel_files = get_list_of_zarr(particle_folder, time_strs)

# particle_ds = xr.open_mfdataset(sel_files, concat_dim="trajectory", combine="nested", engine='zarr')

# field_files = get_list_of_nc(field_folder, time_strs, 'T')
# field_ds = xr.open_mfdataset(field_files, concat_dim="time", combine="nested")

## Create a single zarr file with all water particles between start and stop dates
# xarr = combine_zar(load_folder, time_strs)
# xarr.to_zarr(fn)

## Extract and save water particles from each zarr file into a new zarr file
#convert_zar(load_folder, save_folder, time_strs)
#convert_zar(load_folder, save_folder, ["2019-01-08"])

## Study zarr files 
# xarr1 = open_zar('//storage//shared//oceanparcels//output_data//data_Michael//EddyPlasticEntrainment//data//simulation//fibrel', ['2019-01-01'])
# print(xarr1.time.isel(obs=0).values)

# xarr2 = open_zar('//storage//shared//oceanparcels//output_data//data_Michael//EddyPlasticEntrainment//data//simulation//fibrel', ['2020-07-14'])
# print(xarr2.time.isel(obs=0).values)

#print(get_release_times(start, stop, period=1))
nc_T_files = get_list_of_nc(field_folder, get_release_times(start, stop, period=1), 'T')
nc_S_files = get_list_of_nc(field_folder, get_release_times(start, stop, period=1), 'S')
LBE_bounds = (-3.0, 9.0, 67.5, 71.5, 0.0, 1000.0)  # (lon_min, lon_max, lat_min, lat_max, z_min, z_max)
field_ds = combine_field_nc(nc_T_files, nc_S_files, np.datetime64(start), np.datetime64(stop), LBE_bounds)
#print(field_ds)

## Look at field datasets
#xarr = xr.open_dataset(os.path.join(field_folder, "psy4v3r1-daily_T_2019-01-01.nc"))
#print(xarr.nav_lon.values)
#xarr_LBE = select_LBE_area(xarr, LBE_bounds)
#print(xarr_LBE.nav_lon.values)
# for ii in range(0, 1000):
#     print(np.max(xarr.isel(x=ii).nav_lat.values))
#print(xarr.isel(x=8).nav_lat.values)

#print(xarr.nav_lon)
#print(xarr_LBE.isel(x=0, y=0))

#%%
#print(np.min(xarr.nav_lon.values),np.max(xarr.nav_lon.values))
#print(np.min(xarr_LBE.nav_lon.values),np.max(xarr_LBE.nav_lon.values))
# %%
