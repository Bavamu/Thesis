import numpy as np
import pandas as pd
import xarray as xr

import matplotlib.pyplot as plt
import os



class trajectorySampler:
    def __init__(self, ds):
        self.ds = ds
        self.class_minor = "" 
        self.class_major = ""

    # Function to select trajectories that stay in eddy core, periphery, or outside for the entire simulation time.
    def get_inside_eddy_mask(self, ds, eddy_class, mode='all'):
        # select trajectories that stay in eddy core, periphery, or outside for the entire simulation time (all observations).
        if mode == 'all':
            inside_eddy_mask = ds['inside_eddy'] == eddy_class
            traj_mask = inside_eddy_mask.all(dim='obs')
        # select trajectories that have at least one point in eddy core, periphery, or outside (any observation).
        elif mode == 'any':
            inside_eddy_mask = ds['inside_eddy'] == eddy_class
            traj_mask = inside_eddy_mask.any(dim='obs')
        return traj_mask

    # Method which returns a Pandas DataFrame with counts of the observations of different inside eddy classes
    # for each trajectory in the input dataset. The index column corresponds to the trajectory indices, and the 
    # last three columns correspond to the counts of outside, periphery, and core observations, respectively.
    def get_counts_inside_eddy_states(self, ds):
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
    
    # Method to equalize class representation between two specified classes by removing trajectories
    # from the majority class until the difference in counts is below a given threshold. The input is
    # a Pandas DataFrame with counts of different classes for each trajectory, and a tuple classes 
    # containing strings corresponding to the column names of the classes to be equalized.
    # Returns the indices of the trajectories to keep, along with the counts of the minority and majority classes
    # after equalization.
    def equalize_class_representation(self, df_counts, classes:tuple, thresh=480):
        c_total = np.sum(df_counts, axis=0)
        c1, c2 = classes

        if c_total[c1] < c_total[c2]:
            self.class_minor = c1
            self.class_major = c2
        elif c_total[c2] < c_total[c1]:
            self.class_minor = c2
            self.class_major = c1
        else:
            return df_counts.index.values.astype(int)
        
        # We delete the trajectories with the highest counts in the majority class (and the lowest counts in the minority class)
        # This way we minimize the number of trajectories removed to reach equal class representation
        df_counts.sort_values(by=[self.class_major, self.class_minor], ascending=[False, True], inplace=True)
        N_minor = c_total[self.class_minor]
        N_major = c_total[self.class_major]
        N_out = c_total['outside']

        # Use cumulative sums to determine which trajectories to keep
        df_difference = df_counts[["outside", self.class_major, self.class_minor]].cumsum()
        df_difference[self.class_major] = N_major - df_difference[self.class_major]
        df_difference[self.class_minor] = N_minor - df_difference[self.class_minor]
        df_difference['outside'] = N_out - df_difference['outside']

        # In df_difference, the rows correspond to the counts that you get after removing the trajectory indicated by
        # the index of that row. Hence the trajectory indices to keep correspond to positions 1:end. 
        # Row 0 corresponds to the actual counts that we end up with. 
        indices = df_difference[df_difference[self.class_major] - df_difference[self.class_minor] <= thresh].index
        ind_to_keep = indices[1:]
        # Class counts after equalization
        counts_minor = df_difference[self.class_minor].loc[indices[0]]
        counts_major = df_difference[self.class_major].loc[indices[0]]
        counts_out = df_difference['outside'].loc[indices[0]]
        
        # print("Class counts after equalization:\n class minor:", counts_minor, 
        #       ", class major:", counts_major)
        print(f"Removed {len(df_counts) - len(ind_to_keep)} trajectories to equalize class representation.")  

        return ind_to_keep.values, counts_minor, counts_major, counts_out
    
    def get_ind_pure_out(self, ds, Ntraj):
        # Select trajectories that stay outside eddy for entire time
        outside_mask = self.get_inside_eddy_mask(ds, eddy_class=0, mode='all')
        ds_out = ds.isel(trajectory=outside_mask.values)

        ## Estimate eddy center location from core trajectories
        # Select trajectories that stay inside eddy core for entire time
        core_mask = self.get_inside_eddy_mask(ds, eddy_class=2, mode='all')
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
    
    def sample(self):
        # Get the subset of trajectories with at least one point inside eddy periphery or core
        core_mask = self.get_inside_eddy_mask(self.ds, eddy_class=2, mode='any')
        periphery_mask = self.get_inside_eddy_mask(self.ds, eddy_class=1, mode='any')
        subset_mask = core_mask | periphery_mask
        ds_core_peri = self.ds.isel(trajectory=subset_mask.values)

        # For these trajectories, get counts of observations outside, in periphery, and in core
        counts = self.get_counts_inside_eddy_states(ds_core_peri)
        # Get indices equalize the periphery and core class representation
        ind_to_keep, n_minor, n_major, n_out = self.equalize_class_representation(counts, ('periphery', 'core'))

        # Add trajectories which stay outside eddy for entire time to equalize outside class representation. 
        # This number is equal to the nr of minority class observations (core or periphery) after equalization
        # minus the number of outside observations already present in the selected trajectories.
        
        # Determine nr of observations in minority class (core or periphery)
        n_cp = min(n_minor, n_major) # Number of observations in minority class (core or periphery)
        # Nr of outside observations to add
        n_obs = n_cp - n_out
        # Number of outside trajectories to add (rounded down)
        n_traj = n_obs // 480

        # Get indices of outside trajectories to add. These indices correspond to the outside trajectories
        # which on average remain closest to the eddy center.
        ind_out = self.get_ind_pure_out(self.ds, Ntraj=n_traj)
        combined_indices = np.concatenate([ind_to_keep, ind_out])

        N_out = n_out + n_traj * 480
        N_obs = n_minor + n_major + N_out

        print("Class representation after sampling:")
        print(f"Outside: {N_out/N_obs}, {self.class_minor}: {n_minor/N_obs}, {self.class_major}: {n_major/N_obs}")

        return self.ds.sel(trajectory=combined_indices)
    

# Test dataset
# data_folder = '/nethome/6281281/Thesis/Data'
# xarr = xr.open_mfdataset(os.path.join(data_folder, 'ds_test_ML_2020.zarr'))
#print(xarr['trajectory'].values)

# Real data
# data_folder = '/storage/shared/oceanparcels/output_data/data_Arjen/'
# file_name = 'particles_2020-01-01.zarr'
# file_path = os.path.join(data_folder, file_name)
# xarr = xr.open_mfdataset(file_path)

# sampler = trajectorySampler(xarr)
# sampled_xarr = sampler.sample()

# save_folder = '/nethome/6281281/Thesis/Data'
# save_path = os.path.join(save_folder, 'ds_preprocessed_2020-01-01.zarr')
# sampled_xarr.to_zarr(save_path, mode='w')

#---------------------------------------------------------------------------------------
## Test whether the number of outside trajectories is correctly sampled
def print_in_eddy_ratios(ds):
    ## Get counts of inside eddy periphery and core   
    # Flatten the inside_eddy array to 1D
    inside_eddy_flat = ds['inside_eddy'].values.flatten()

    # Use np.unique to count occurrences of each value
    unique, counts = np.unique(inside_eddy_flat, return_counts=True)
 
    count_peri = 0
    count_core = 0

    if 1 in unique:
        count_peri = counts[1]
    if 2 in unique:
        count_core = counts[2]

    counts_total = np.sum(counts)

    print(f"Ratio of observations inside eddy periphery: {count_peri/counts_total}")
    print(f"Ratio of observations inside eddy core: {count_core/counts_total}")
    print("\n")
    print("Ratio of observations inside eddy: "
          f"{(count_peri + count_core)/counts_total}")
    print(f"Ratio of observations not inside eddy: {(counts_total - (count_peri + count_core))/counts_total}")


data_folder = '/storage/shared/oceanparcels/output_data/data_Arjen/'
file_name = 'particles_2020-01-01.zarr'
file_path = os.path.join(data_folder, file_name)
xarr = xr.open_mfdataset(file_path)

# Nsamples = 1000
# Ntraj = xarr.dims['trajectory']

# np.random.seed(42)
# indices = np.random.randint(0, Ntraj - 1, Nsamples, dtype=int)
# xarr = xarr.isel(trajectory=indices)

#print_in_eddy_ratios(xarr)

sampler = trajectorySampler(xarr)
sampled_xarr = sampler.sample()

#print("\n")
#print_in_eddy_ratios(sampled_xarr)


#---------------------------------------------------------------------------------------
## Test whether sampler correctly selects outside trajectories closest to eddy center
# Nobs = 480
# Ntraj = 10
# traj_arr = np.arange(Ntraj)
# obs_arr = np.linspace(0, 2*np.pi, Nobs)
# lon_arr = np.zeros((Ntraj, Nobs))
# lat_arr = np.zeros((Ntraj, Nobs))

# # Note traj 0 has radius 0 and is not visible
# for traj in traj_arr:
#     lon_arr[traj, :] = traj*np.cos(obs_arr)
#     lat_arr[traj, :] = traj*np.sin(obs_arr)

# inside_eddy_arr = np.ones((Ntraj, Nobs))
# inside_eddy_arr[0:3, :] = 2
# inside_eddy_arr[7:, :] = 0

# ds_test = xr.Dataset(
#     {
#         'lon': (('trajectory', 'obs'), lon_arr),
#         'lat': (('trajectory', 'obs'), lat_arr),
#         'inside_eddy': (('trajectory', 'obs'), inside_eddy_arr)
#     },
#     coords={
#         'trajectory': traj_arr,
#         'obs': obs_arr
#     }
# )

# ## Print trajectories test dataset
# colors = {0: 'blue', 1: 'green', 2: 'red'}
# fig, ax = plt.subplots()
# for traj in traj_arr:
#     inside_eddy = np.unique(inside_eddy_arr[traj, :])[0]
#     ax.scatter(ds_test['lon'].isel(trajectory=traj), ds_test['lat'].isel(trajectory=traj), color = colors[inside_eddy])

# fig.savefig('test_sample_trajectories_original.png')

# ## Test functions
# sampler = trajectorySampler(ds_test)
# ds_sel = sampler.sample()

# combined_indices = ds_sel['trajectory'].values

# colors = {0: 'blue', 1: 'green', 2: 'red'}
# fig, ax = plt.subplots()
# for traj in combined_indices:
#     inside_eddy = np.unique(inside_eddy_arr[traj, :])[0]
#     ax.scatter(ds_test['lon'].isel(trajectory=traj), ds_test['lat'].isel(trajectory=traj), color = colors[inside_eddy])

# fig.savefig('test_sample_trajectories_sampled.png')