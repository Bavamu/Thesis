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
    def get_class_counts(self, ds):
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
    
    def get_imbalance_vectors(self, df_counts):
        c0 = df_counts["outside"].to_numpy()
        c1 = df_counts["periphery"].to_numpy()
        c2 = df_counts["core"].to_numpy()
        return df_counts.index.values, np.column_stack([c0 - c1, c0 - c2])
    
    def get_total_imbalance_vector(self, delta):
        return np.sum(delta, axis=0)
    
    def get_imbalance(self):
        imb = max(self.N0, self.N1, self.N2) - min(self.N0, self.N1, self.N2)
        return imb
    
    def get_obs_thresh(self, thresh:float):
        return int((self.N0 + self.N1 + self.N2) * thresh)
      
    
    def equalization_pass(self, ind, delta, D, D_norm, max_remove, thresh):
        #D_norm = np.linalg.norm(D)
        D_norm_approx = D_norm
        
        u = D / D_norm
        p_t = delta @ u

        sort_indices = np.argsort(p_t)[::-1]
        u = u[sort_indices]
        p_t = p_t[sort_indices]
        ind = ind[sort_indices]

        ii = 0
        ind_remove = np.ones(max_remove, dtype=int) * -1
        while (ii < max_remove):
            if D_norm_approx <= thresh:
                return ind_remove[ind_remove != -1]

            D_norm_approx -= p_t[ii]
            ind_remove[ii] = ind[ii]
            ii += 1

        return ind_remove[ind_remove != -1]
    
    def equalization_pass(self, max_remove:int, thresh:float):
        
        self.imbalance = self.get_imbalance()
        #N_thresh = int((N0 + N1 + N2) * thresh)  

        ind, delta = self.get_imbalance_vectors(self.counts)
        D = self.get_total_imbalance_vector(delta)
        D_norm = np.linalg.norm(D)

        u = D / D_norm
        p_t = delta @ u

        sort_indices = np.argsort(p_t)[::-1]
        p_t = p_t[sort_indices]
        ind = ind[sort_indices]
        self.counts = self.counts.iloc[sort_indices]

        
        for ii in range(max_remove):
            if self.imbalance <= self.Nthresh:
                return#, N_thresh
            
            self.N0 -= self.counts.iloc[ii, 0]
            self.N1 -= self.counts.iloc[ii, 1]
            self.N2 -= self.counts.iloc[ii, 2]
            self.imbalance = self.get_imbalance()
            self.Nthresh = self.get_obs_thresh(thresh)
            self.f.write(f"{self.counts.iloc[ii, 0]} \t {self.counts.iloc[ii, 1]} \t {self.counts.iloc[ii, 2]}\n")

        self.counts = self.counts.iloc[max_remove:]

    
    def equalize_class_repr(self, df_counts, thresh:float, max_remove_frac_per_pass:float, max_iters:int=1000):
        
        totals = np.sum(df_counts, axis=0)
        self.N0 = totals["outside"]
        self.N1 = totals["periphery"]
        self.N2 = totals["core"]
        self.Nthresh = self.get_obs_thresh(thresh)

        self.imbalance = self.get_imbalance()

        # Note: alias
        self.counts = df_counts

        #max_remove_per_pass = int(len(df_counts) * max_remove_frac_per_pass)

        # if type(thresh) == float:
        #     N_total = np.sum(totals.values)
        #     N_thresh = int(N_total * thresh)
        # elif type(thresh) == int:
        #     N_thresh = thresh

        #N_total = np.sum(totals.values)
        #N_thresh = int(N_total * thresh)

        # REMOVE
        self.f = open("test.txt", 'w')

        ii = 0
        while (self.imbalance > self.Nthresh):
            #N_thresh = thresh
            max_remove_per_pass = int(len(self.counts) * max_remove_frac_per_pass)
            if max_remove_per_pass == 0:
                break

            self.f.write(f"Iteration {ii}: {self.N0} \t {self.N1} \t {self.N2}\n")
            self.equalization_pass(max_remove_per_pass, thresh)

            if ii > max_iters:
                print("Maximum number of iterations reached in equalize_class_repr.")
                break
            ii += 1
        self.f.close()
        Nobs = self.N0 + self.N1 + self.N2
        print(f"Removed {len(df_counts) - len(self.counts)} trajectories to equalize class representation.")
        print("Class ratios after equalization:\n outside:", self.N0/Nobs, 
              ", periphery:", self.N1/Nobs, ", core:", self.N2/Nobs)
        
        return self.counts.index.values.astype(int)
            
    # def equalize_class_repr(self, df_counts, thresh:float, max_remove_frac_per_pass:float):

    #     ind, delta = self.get_imbalance_vectors(df_counts)
    #     D = self.get_total_imbalance_vector(delta)
    #     D_norm = np.linalg.norm(D)

    #     imbalance = self.get_imbalance_measure(df_counts)

    #     N_total = np.sum(df_counts)
    #     N_thresh = N_total * thresh

    #     max_remove_per_pass = int(len(df_counts) * max_remove_frac_per_pass)

    #     ind_to_remove = []

    #     while np.linalg.norm(D) > thresh:
    #         ind_remove = self.equalization_pass(ind, delta, D, D_norm, max_remove_per_pass, thresh)
    #         ind_to_remove.append(ind_remove)

    #         # Update counts
    #         df_counts = df_counts.drop(index=ind_remove)
    #         ind, delta = self.get_imbalance_vectors(df_counts)
    #         D = self.get_total_imbalance_vector(delta)
    #         D_norm = np.linalg.norm(D)
    #     ind_to_keep = df_counts.index.values.astype(int)

    #     n_out = df_counts['outside'].sum()
    #     n_peri = df_counts['periphery'].sum()
    #     n_core = df_counts['core'].sum()

    #     print(f"Removed {len(ind_to_remove)} trajectories to equalize class representation.")
    #     print("Class counts after equalization:\n outside:", n_out, 
    #           ", periphery:", n_peri, ", core:", n_core)

    #     return ind_to_keep

    
    # Method to equalize class representation between two specified classes by removing trajectories
    # from the majority class until the difference in counts is below a given threshold. The input is
    # a Pandas DataFrame with counts of different classes for each trajectory, and a tuple classes 
    # containing strings corresponding to the column names of the classes to be equalized.
    # Returns the indices of the trajectories to keep, along with the counts of the minority and majority classes
    # after equalization.
    # def equalize_class_representation(self, df_counts, classes:tuple, thresh=480):
    #     c_total = np.sum(df_counts, axis=0)
    #     c1, c2 = classes

    #     if c_total[c1] < c_total[c2]:
    #         self.class_minor = c1
    #         self.class_major = c2
    #     elif c_total[c2] < c_total[c1]:
    #         self.class_minor = c2
    #         self.class_major = c1
    #     else:
    #         return df_counts.index.values.astype(int)
        
    #     # We delete the trajectories with the highest counts in the majority class (and the lowest counts in the minority class)
    #     # This way we minimize the number of trajectories removed to reach equal class representation
    #     df_counts.sort_values(by=[self.class_major, self.class_minor], ascending=[False, True], inplace=True)
    #     N_minor = c_total[self.class_minor]
    #     N_major = c_total[self.class_major]
    #     N_out = c_total['outside']

    #     # Use cumulative sums to determine which trajectories to keep
    #     df_difference = df_counts[["outside", self.class_major, self.class_minor]].cumsum()
    #     df_difference[self.class_major] = N_major - df_difference[self.class_major]
    #     df_difference[self.class_minor] = N_minor - df_difference[self.class_minor]
    #     df_difference['outside'] = N_out - df_difference['outside']

    #     # In df_difference, the rows correspond to the counts that you get after removing the trajectory indicated by
    #     # the index of that row. Hence the trajectory indices to keep correspond to positions 1:end. 
    #     # Row 0 corresponds to the actual counts that we end up with. 
    #     indices = df_difference[df_difference[self.class_major] - df_difference[self.class_minor] <= thresh].index
    #     ind_to_keep = indices[1:]
    #     # Class counts after equalization
    #     counts_minor = df_difference[self.class_minor].loc[indices[0]]
    #     counts_major = df_difference[self.class_major].loc[indices[0]]
    #     counts_out = df_difference['outside'].loc[indices[0]]
        
    #     # print("Class counts after equalization:\n class minor:", counts_minor, 
    #     #       ", class major:", counts_major)
    #     print(f"Removed {len(df_counts) - len(ind_to_keep)} trajectories to equalize class representation.")  

    #     return ind_to_keep.values, counts_minor, counts_major, counts_out
    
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
    
    def sample(self, thresh, max_remove_frac_per_pass):
        # Get the subset of trajectories with at least one point inside eddy periphery or core
        core_mask = self.get_inside_eddy_mask(self.ds, eddy_class=2, mode='any')
        periphery_mask = self.get_inside_eddy_mask(self.ds, eddy_class=1, mode='any')
        subset_mask = core_mask | periphery_mask
        ds_core_peri = self.ds.isel(trajectory=subset_mask.values)

        # Get counts of different inside eddy classes for each trajectory in the subset
        df_counts = self.get_class_counts(ds_core_peri)

        # Equalize class representation between outside, periphery, and core classes
        # Use an integer threshold for the maximum allowed difference in counts between classes
        #ind_to_keep = self.equalize_class_repr(df_counts, thresh=120, max_remove_frac_per_pass=0.2)
        # Use a fraction threshold for the maximum allowed difference in counts between classes
        ind_to_keep = self.equalize_class_repr(df_counts, thresh=thresh, max_remove_frac_per_pass=max_remove_frac_per_pass)

        return self.ds.sel(trajectory=ind_to_keep)
    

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
# Test whether the number of outside trajectories is correctly sampled
def print_in_eddy_ratios(ds):
    ## Get counts of inside eddy periphery and core   
    # Flatten the inside_eddy array to 1D
    inside_eddy_flat = ds['inside_eddy'].values.flatten()

    # Use np.unique to count occurrences of each value
    unique, counts = np.unique(inside_eddy_flat, return_counts=True)
 
    count_peri = 0
    count_core = 0

    if 0 in unique:
        count_out = counts[0]
    if 1 in unique:
        count_peri = counts[1]
    if 2 in unique:
        count_core = counts[2]

    counts_total = np.sum(counts)
    print(f"outside: counts:{count_out} \t ratio: {count_out/counts_total}\n")
    print(f"Periphery: counts:{count_peri} \t ratio: {count_peri/counts_total}\n")
    print(f"Core: counts:{count_core} \t ratio: {count_core/counts_total}\n")
    print(f"Total counts: {counts_total}\n")
    #print(f"Ratio of observations not inside eddy: {(counts_total - (count_peri + count_core))/counts_total}")


data_folder = '/storage/shared/oceanparcels/output_data/data_Arjen/'
file_name = 'particles_2020-01-01.zarr'
file_path = os.path.join(data_folder, file_name)
xarr = xr.open_mfdataset(file_path)

Nsamples = 1000
Ntraj = xarr.dims['trajectory']

np.random.seed(42)
indices = np.random.randint(0, Ntraj - 1, Nsamples, dtype=int)
xarr = xarr.isel(trajectory=indices)

print_in_eddy_ratios(xarr)

sampler = trajectorySampler(xarr)
sampled_xarr = sampler.sample(thresh=0.1, max_remove_frac_per_pass=0.1)

print("\n")
print_in_eddy_ratios(sampled_xarr)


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
# df_counts = sampler.get_class_counts(ds_test)
# ind_to_keep = sampler.equalize_class_repr(df_counts, thresh=0.05, max_remove_frac_per_pass=0.2)


# colors = {0: 'blue', 1: 'green', 2: 'red'}
# fig, ax = plt.subplots()
# for traj in ind_to_keep:
#     inside_eddy = np.unique(inside_eddy_arr[traj, :])[0]
#     ax.scatter(ds_test['lon'].isel(trajectory=traj), ds_test['lat'].isel(trajectory=traj), color = colors[inside_eddy])

# fig.savefig('test_sample_trajectories_sampled.png')