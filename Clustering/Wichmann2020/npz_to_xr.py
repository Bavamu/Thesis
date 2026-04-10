import numpy as np
from particle_and_network_classes import trajectory_data
import xarray as xr

# Load the high-resolution NPZ file
path = '/nethome/6281281/Thesis/Clustering/bickley_jet_trajectories.npz'

particle_data_npz = np.load(path, allow_pickle=True)

# Note: lon, lat have dimension (trajectories, time), where time includes ALL time steps (dt = 1/10 days). Length of this dimension is 401.
lon = particle_data_npz['drifter_longitudes']
lat = particle_data_npz['drifter_latitudes']

# t_select is used to select DAILY values, so you get 41 time steps. 
particle_data = trajectory_data.from_npz(path,
                                         domain_name = "bickley_jet_domain",
                                         t_select = range(0, 41, 1), 
                                         n_select = None)

# Direct data embedding (does convert coordinates)
X_embedding = particle_data.compute_data_embedding()

X_xr = xr.Dataset(
    data_vars = dict(
        x = (["trajectory", "obs"], X_embedding[:, 0:41]),
        y = (["trajectory", "obs"], X_embedding[:, 41:82]),
        z = (["trajectory", "obs"], X_embedding[:, 82:124]),
        lon = (["trajectory", "obs"], particle_data.drifter_longitudes),
        lat = (["trajectory", "obs"], particle_data.drifter_latitudes)
    ),
)

print(X_xr)

X_xr.to_netcdf('/nethome/6281281/Thesis/Clustering/bickley_jet_trajectories_lowres.nc')