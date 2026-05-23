import numpy as np
import pandas as pd
import xarray as xr
from pathlib import Path

import sys
project_root = Path(__file__).absolute()

from functions import load_prep_traj_dataset

## Compare regridded and non-regridded datasets directly from simulations. 
# data_folder = '/storage/shared/oceanparcels/output_data/data_Arjen/'
# fn1 = 'particles_2020-01-01.zarr'
# fn2 = 'particles_regridded_S_and_T_2020-01-01.zarr'
# ds_nreg = xr.open_zarr(os.path.join(data_folder, fn1), consolidated=True)
# ds_reg = xr.open_zarr(os.path.join(data_folder, fn2), consolidated=True)

## Compare sampled trajectory regridded and non-regridded datasets 
ds_nreg = load_prep_traj_dataset(root_folder=project_root, regrid="False", date='2020-01-01')
ds_reg = load_prep_traj_dataset(root_folder=project_root, regrid="True", date='2020-01-01')

# Pick a random trajectory and check whether values of BGC variable (in this case zoo meso) the same. 
traj_id = 9790
val_nreg = ds_nreg['zoo_meso'].isel(trajectory=traj_id).values
val_reg = ds_reg['zoo_meso'].isel(trajectory=traj_id).values
print(np.all(val_nreg == val_reg))