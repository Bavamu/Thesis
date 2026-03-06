
import numpy as np
import xarray as xr
import os

# Note: preprocess only necessary when dataset still contains particle_class variable (i.e. both water 
# and plastic particles)
def load_data(file_name:str):
    def preprocess(ds):
        indices = ds.particle_class.values == 0 
        return ds.isel(trajectory=indices).drop_vars('particle_class')

    return xr.open_mfdataset(file_name, preprocess=preprocess)

def get_in_eddy_counts(ds):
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

    return count_peri, count_core, counts_total

def get_inside_eddy_percentages_file(ds):

    ## Get percentage of inside eddy periphery and core   
    # Flatten the inside_eddy array to 1D
    inside_eddy_flat = ds['inside_eddy'].values.flatten()
    Nobs = len(inside_eddy_flat)

    # Use np.unique to count occurrences of each value
    unique, counts = np.unique(inside_eddy_flat, return_counts=True)
 
    perc_peri = 0
    perc_core = 0

    if 1 in unique:
        perc_peri = counts[1]/ Nobs
    if 2 in unique:
        perc_core = counts[2]/ Nobs

    return perc_peri, perc_core, Nobs

def get_inside_eddy_percentages_folder(traj_files):
    D = len(traj_files)  # Number of datasets (= 118 for all datasets)

    inside_peri_avgs = np.zeros(D)
    inside_core_avgs = np.zeros(D)
    nr_of_obs = np.zeros(D)

    for ii, file in enumerate(traj_files):
        #ds = load_data(file)
        ds = xr.open_mfdataset(file)
        perc_peri, perc_core, Nobs = get_inside_eddy_percentages_file(ds)
        inside_peri_avgs[ii] = perc_peri
        inside_core_avgs[ii] = perc_core
        nr_of_obs[ii] = Nobs

    # Calculate overall averages
    ratio_in_peri = np.mean(inside_peri_avgs)
    ratio_in_core = np.mean(inside_core_avgs)

    return ratio_in_peri, ratio_in_core, nr_of_obs

#-------------------------------------------------------------------------------------------------------
# # Get counts for single file
#ds = xr.open_mfdataset('/nethome/6281281/Thesis/Data/ds_test_ML.zarr')
#ds = xr.open_mfdataset('/storage/shared/oceanparcels/output_data/data_Arjen/particles_2020-01-01.zarr')
ds = xr.open_mfdataset('/nethome/6281281/Thesis/Data/ds_preprocessed_2020-01-01.zarr')
count_peri, count_core, Nobs = get_in_eddy_counts(ds)
count_out = Nobs - (count_peri + count_core)    
print(f"Number of observations inside eddy periphery: {count_peri}")
print(f"Number of observations inside eddy core: {count_core}")
print("\n")
print("Total number of observations inside eddy: "
      f"{(count_peri + count_core)}")
print(f"Number of observations not inside eddy: {count_out}")
print(f"Total number of observations: {Nobs}")

print(f"Ratio of observations inside eddy periphery: {count_peri/Nobs}")
print(f"Ratio of observations inside eddy core: {count_core/Nobs}")
print("\n")
print("Ratio of observations inside eddy: "
      f"{(count_peri + count_core)/Nobs}")
print(f"Ratio of observations not inside eddy: {count_out/Nobs}")


#-------------------------------------------------------------------------------------------------------
# Get percentages for single file
#ds = xr.open_mfdataset('/nethome/6281281/Thesis/Data/particles_2019-01-01.zarr')
# prc_peri, prc_core, Nobs = get_inside_eddy_percentages_file(ds)
# prc_out = 1.0 - (prc_peri + prc_core)

# print(f"Percentage of particles inside eddy periphery: {prc_peri*100:.5f}%")
# print(f"Percentage of particles inside eddy core: {prc_core*100:.5f}%")

# print("\n")
# print("Total percentage of particles inside eddy: "
#       f"{(prc_peri + prc_core)*100:.5f}%")
# print(f"Percentage of particles not inside eddy: {prc_out*100:.5f}%")

# -------------------------------------------------------------------------------------------------------
# Calculate how much storage is needed 
# OLD CODE: needs to be fixed!

# Mvars = 28 # without bgc2D
# r = max(ratio_in_core, ratio_in_peri)*3

# storage_needed_GB = N * Mvars * r * 8 / (1024**3)
# print(f"\nEstimated storage needed (one dataset): {storage_needed_GB:.2f} GB")
# print(f"\nEstimated storage needed (entire dataset): {storage_needed_GB*D:.2f} GB")