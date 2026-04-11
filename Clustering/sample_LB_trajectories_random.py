import numpy as np
import xarray as xr
import os

## Use original dataset and randomly sample 12,000 trajectories. 
data_folder = '/storage/shared/oceanparcels/output_data/data_Arjen/'
file_name = 'particles_regridded_S_and_T_2020-01-01.zarr'
file_path = os.path.join(data_folder, file_name)
ds = xr.open_mfdataset(file_path)

# Randomly sample 12,000 trajectories
n_trajectories = min(12000, ds.sizes['trajectory'])
sampled_indices = np.random.choice(ds.sizes['trajectory'], size=n_trajectories, replace=False)
ds = ds.isel(trajectory=sampled_indices)

# Save the dataset to file for later use
ds.to_netcdf('/nethome/6281281/Thesis/Clustering/LB_random.nc')
