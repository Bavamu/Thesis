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

        ds_T["S"] = ds_S['vosaline']
        ds_T = ds_T.rename({'votemper': 'temperature'})
        ds_T = ds_T.expand_dims({'time': [ds_T.time_counter.values]})
        
        ds_list.append(ds_T)
        #print(ds_T.dims)
    ds_field = xr.concat(ds_list, dim="time")
        
    return ds_field

def save_field_to_zarr(ds_field:xr.Dataset, save_path:str, start:np.datetime64, stop:np.datetime64):
    time_str = f"{np.datetime_as_string(start, unit='D')}_{np.datetime_as_string(stop, unit='D')}"
    filename = f"fields_T_S_{time_str}.zarr"
    ds_field.to_zarr(os.path.join(save_path, filename), mode='w')



def add_T_S_to_particles(ds_particles, ds_field):
    time_values = ds_particles.isel(trajectory=0).time.values
    Ntime = len(time_values)

    # Ntraj = ds_particles.dims['trajectory']
    # traj_indices = np.arange(0, Ntraj, 1, dtype=int)

    T_xarr = xr.full_like(ds_particles.z, fill_value=np.nan)
    S_xarr = xr.full_like(ds_particles.z, fill_value=np.nan)

    for obs in range(Ntime):
        time = time_values[obs]
        lon_part = ds_particles.isel(obs=obs).lon.values
        lat_part = ds_particles.isel(obs=obs).lat.values
        depth_part = ds_particles.isel(obs=obs).z.values
        ds_field_interp = ds_field.interp(time=time, nav_lon=lon_part, nav_lat=lat_part, deptht=depth_part, method='linear')
    
        print(ds_field_interp)
        T_xarr.loc[dict(obs=obs)] = ds_field_interp['T'].values
        S_xarr.loc[dict(obs=obs)] = ds_field_interp['S'].values

    # ds_particles = ds_particles.assign(temperature=("time", T_values), salinity=("time", S_values))

    return ds_particles

particle_folder = '//storage//shared//oceanparcels//output_data//data_Michael//EddyPlasticEntrainment//data//simulation//fibrel'
field_folder = '/storage/shared/oceanparcels/input_data/MOi/GLO12/'
save_folder = './Data'

start = datetime(2019, 1, 1)
stop = datetime(2019, 1, 7)

## Code to load particle data sets, extract water particles, and save them into new zarr files
# time_strs = get_release_times(start, stop, period=7) 
# sel_files = get_list_of_zarr(particle_folder, time_strs)

# particle_ds = xr.open_mfdataset(sel_files, concat_dim="trajectory", combine="nested", engine='zarr')

# # Extract and save water particles from each zarr file into a new zarr file
# save_zarr_to_zarr(sel_files, save_folder, water_only=True)

## Create a single zarr file with all water particles between start and stop dates
# xarr = combine_zar(load_folder, time_strs)
# xarr.to_zarr(fn)


## Code to get T and S fields in the LBE area
# nc_T_files = get_list_of_nc(field_folder, get_release_times(start, stop, period=1), 'T')
# nc_S_files = get_list_of_nc(field_folder, get_release_times(start, stop, period=1), 'S')
# LBE_bounds = (-3.0, 9.0, 67.5, 71.5, 0.0, 1000.0)  # (lon_min, lon_max, lat_min, lat_max, z_min, z_max)
# field_ds = combine_field_nc(nc_T_files, nc_S_files, np.datetime64(start), np.datetime64(stop), LBE_bounds)
# save_field_to_zarr(field_ds, save_folder, np.datetime64(start), np.datetime64(stop))

## Code to add T and S to particle dataset
field_ds = xr.open_zarr(os.path.join(save_folder, 'fields_T_S_2019-01-01_2019-01-07.zarr'))
#particle_ds = xr.open_mfdataset(os.path.join(save_folder, 'particles_2019-01-01.zarr'), engine='zarr')

#particle_ds = add_T_S_to_particles(particle_ds, field_ds)

# DELETE: plot to check field points
import matplotlib.pyplot as plt
fig, ax = plt.subplots()
ax.scatter(field_ds.isel(x=slice(0, 10),y=slice(0, 10),deptht=0).nav_lon, field_ds.isel(x=slice(0, 10),y=slice(0, 10),deptht=0).nav_lat, s=1)
fig.savefig('field_points.png')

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
