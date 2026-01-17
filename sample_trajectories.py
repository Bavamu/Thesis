import numpy as np
import pandas as pd
import xarray as xr

import matplotlib.pyplot as plt
import os

# Function to extract a subset of trajectories with at least one point inside eddy periphery or core
def get_subset_in_eddy(ds):
    """
    Extracts a subset of trajectories that have at least one point inside the eddy periphery or core.

    Parameters:
    ds (xarray.Dataset): The input dataset containing trajectory data.

    Returns:
    xarray.Dataset: A subset of the input dataset with trajectories inside eddy periphery or core.
    """
    # Identify trajectories with points inside eddy periphery or core
    in_eddy = ((ds['inside_eddy'] == 1) | (ds['inside_eddy'] == 2)).any(dim='obs')

    # Select only those trajectories
    subset_ds = ds.sel(trajectory=in_eddy)

    return subset_ds

# def get_ratios_inside_eddy_states(ds):
#     n_obs = ds.dims['obs']
#     r_core_array = (ds['inside_eddy'] == 2).sum(dim='obs').values/n_obs
#     r_peri_array = (ds['inside_eddy'] == 1).sum(dim='obs').values/n_obs
#     r_out_array = (ds['inside_eddy'] == 0).sum(dim='obs').values/n_obs

#     indices = ds['trajectory'].values.astype(int)

#     return indices, np.vstack((r_out_array, r_peri_array, r_core_array)).T

def get_counts_inside_eddy_states(ds):
    #n_obs = ds.dims['obs']
    c_core_array = (ds['inside_eddy'] == 2).sum(dim='obs').values
    c_peri_array = (ds['inside_eddy'] == 1).sum(dim='obs').values
    c_out_array = (ds['inside_eddy'] == 0).sum(dim='obs').values

    indices = ds['trajectory'].values.astype(int)

    return pd.DataFrame({
        'outside' : c_out_array,
        'periphery' : c_peri_array,
        'core' : c_core_array
    }, index=indices)

def equalize_class_representation(df_counts, classes:tuple, thresh=480):
    c_total = np.sum(df_counts.iloc[:, 1:], axis=0)
    c1, c2 = classes

    if c_total[c1] < c_total[c2]:
        class_minor = c1
        class_major = c2
    elif c_total[c2] < c_total[c1]:
        class_minor = c2
        class_major = c1
    else:
        return df_counts.index.values.astype(int)
    
    # To 
    df_counts.sort_values(by=[class_major, class_minor], ascending=[False, True], inplace=True)

    N_minor = c_total[class_minor]
    N_major = c_total[class_major]

    # print(f"minor class {class_minor}, major class {class_major}")
    # print("Class counts before equalization:\n class minor:", N_minor, 
    #       ", class major:", N_major)
    
    # Using count threshold
    # i = 0
    # while (N_major - N_minor > thresh):
    #     N_major -= df_counts.iloc[i][class_major]
    #     N_minor -= df_counts.iloc[i][class_minor]
    #     i += 1

    # Using ratio threshold
    # N_total = np.sum(c_total)
    # r_diff = (N_major - N_minor)/N_total
    # i = 0
    # while (r_diff > thresh):
    #     N_major -= df_counts.iloc[i][class_major]
    #     N_minor -= df_counts.iloc[i][class_minor]
    #     N_total -= 480 
    #     r_diff = (N_major - N_minor)/N_total
    #     i += 1

    # print("Class counts after equalization:\n class minor:", N_minor, 
    #       ", class major:", N_major)
    # print(f"Removed {i} trajectories to equalize class representation.")

    # ind_to_keep = df_counts.index.values.astype(int)[i:] 

    # Using cumulative sums
    df_cumsum = df_counts[[class_major, class_minor]].cumsum()
    df_cumsum[class_major] = N_major - df_cumsum[class_major]
    df_cumsum[class_minor] = N_minor - df_cumsum[class_minor]
    ind_to_keep = df_cumsum[df_cumsum[class_major] - df_cumsum[class_minor] <= thresh].index[1:]

    # Class counts after equalization
    counts_minor = df_cumsum[class_minor].loc[ind_to_keep[0]]
    counts_major = df_cumsum[class_major].loc[ind_to_keep[0]]

    # print("Class counts after equalization:\n class minor:", counts_minor, 
    #       ", class major:", counts_major)
    print(f"Removed {len(df_counts) - len(ind_to_keep)} trajectories to equalize class representation.")  

    return ind_to_keep.values, counts_minor, counts_major

# Function to select trajectories that stay in eddy core, periphery, or outside for the entire simulation time.
def get_mask_pure_traj(ds, eddy_class):
    #print(xarr['z'].shape)
    inside_eddy_mask = ds['inside_eddy'] == eddy_class
    traj_mask = inside_eddy_mask.all(dim='obs')
    return traj_mask

def get_ind_pure_out(ds, Ntraj):
    # Select trajectories that stay outside eddy for entire time
    outside_mask = get_mask_pure_traj(ds, eddy_class=0)
    ds_out = ds.isel(trajectory=outside_mask.values)

    # Select trajectories that stay inside eddy core for entire time
    core_mask = get_mask_pure_traj(ds, eddy_class=2)
    ds_core = ds.isel(trajectory=core_mask.values)
    # Calculate the average lon/lat of the core trajectories which should approximately correspond the eddy center
    # for each time (obs)
    lon_avg = ds_core['lon'].mean(dim='trajectory')
    lat_avg = ds_core['lat'].mean(dim='trajectory')

    # For each time, calculate the distance of the outside trajectories to the eddy center
    # Subsequently, average these distances over time
    avg_dist = ((ds_out['lon'] - lon_avg)**2 + (ds_out['lat'] - lat_avg)**2).mean(dim='obs')
    # Select the Ntraj outside trajectories with the smallest average distance to the eddy center
    lowest_indices = avg_dist.sortby(avg_dist)['trajectory'].values[:Ntraj]
    #print(lowest_indices)
    #lowest_indices = lowest_indices['trajectory'].values[:Ntraj]

    return lowest_indices
    


# def get(arr_in_eddy_counts, ): 706554

# data_folder = '/nethome/6281281/Thesis/Data'
# xarr = xr.open_mfdataset(os.path.join(data_folder, 'ds_test_ML_2020.zarr'))
# #print(xarr['trajectory'].values)

# subset_xarr = get_subset_in_eddy(xarr)
# # #ind, ratios = get_ratios_inside_eddy_states(subset_xarr)

# counts = get_counts_inside_eddy_states(subset_xarr)
# counts.iloc[0, -1] = 0 # test
# ind_to_keep, nminor, nmajor = equalize_class_representation(counts, ('periphery', 'core'))

# n_obs = min(nminor, nmajor)
# n_traj = n_obs // 480

# ind_out = get_ind_pure_out(xarr, Ntraj=1)
# combined_indices = np.concatenate([ind_to_keep, ind_out])

# xarr_sel = xarr.sel(trajectory=combined_indices)
# print(xarr_sel)

## Test get_ind_pure_out
Nobs = 480
Ntraj = 10
traj_arr = np.arange(Ntraj)
obs_arr = np.linspace(0, 2*np.pi, Nobs)
lon_arr = np.zeros((Ntraj, Nobs))
lat_arr = np.zeros((Ntraj, Nobs))

# Note traj 0 has radius 0 and is not visible
for traj in traj_arr:
    lon_arr[traj, :] = traj*np.cos(obs_arr)
    lat_arr[traj, :] = traj*np.sin(obs_arr)

inside_eddy_arr = np.ones((Ntraj, Nobs))
inside_eddy_arr[0:3, :] = 2
inside_eddy_arr[7:, :] = 0

ds_test = xr.Dataset(
    {
        'lon': (('trajectory', 'obs'), lon_arr),
        'lat': (('trajectory', 'obs'), lat_arr),
        'inside_eddy': (('trajectory', 'obs'), inside_eddy_arr)
    },
    coords={
        'trajectory': traj_arr,
        'obs': obs_arr
    }
)

## Print trajectories test dataset
colors = {0: 'blue', 1: 'green', 2: 'red'}
fig, ax = plt.subplots()
for traj in traj_arr:
    inside_eddy = np.unique(inside_eddy_arr[traj, :])[0]
    ax.scatter(ds_test['lon'].isel(trajectory=traj), ds_test['lat'].isel(trajectory=traj), color = colors[inside_eddy])

fig.savefig('test_sample_trajectories_original.png')

## Test functions
# Equalize core and periphery clas representation; code should delete two periphery trajectories
subset_xarr = get_subset_in_eddy(ds_test)
counts = get_counts_inside_eddy_states(subset_xarr)
ind_to_keep, nminor, nmajor = equalize_class_representation(counts, ('periphery', 'core'))

# Keep only outside trajectory closest to eddy center (trajectory = 7)
ind_out = get_ind_pure_out(ds_test, Ntraj=1)

combined_indices = np.concatenate([ind_to_keep, ind_out])

colors = {0: 'blue', 1: 'green', 2: 'red'}
fig, ax = plt.subplots()
for traj in combined_indices:
    inside_eddy = np.unique(inside_eddy_arr[traj, :])[0]
    ax.scatter(ds_test['lon'].isel(trajectory=traj), ds_test['lat'].isel(trajectory=traj), color = colors[inside_eddy])

fig.savefig('test_sample_trajectories_sampled.png')