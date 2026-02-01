import matplotlib.pyplot as plt
from matplotlib.pyplot import cm
import numpy as np
import xarray as xr
import pandas as pd
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmocean.cm as ocm
import os

from scipy.spatial import ConvexHull

from functions import get_lon_lat_inside_eddy, select_traj_time, select_traj_time_depth_range, sample_traj, get_traj_min_max_lon_lat, setup_map, plot_traj_colored_by_inside_eddy, plot_traj_colored_by_variable

proj = ccrs.PlateCarree()
variable_settings = pd.read_csv("variables.csv", sep=";").fillna("")
variable_settings.set_index('variable_name', inplace=True)

# ds should only contain one obs (time)
def plot_contour(ax, ds, variable_name, contour_value, mode:str, color):
    if mode == "increasing":
        mask = ds[variable_name] <= contour_value
    elif mode == "decreasing":
        mask = ds[variable_name] >= contour_value

    lon = ds['lon'].isel(trajectory=mask).values 
    lat = ds['lat'].isel(trajectory=mask).values

    points = np.column_stack((lon, lat))
    hull = ConvexHull(points)

    # Extract hull vertices in CCW order
    hull_points = points[hull.vertices]
    # CLOSE the contour manually
    hull_points_closed = np.vstack([hull_points, hull_points[0]])

    ax.plot(hull_points_closed[:, 0], hull_points_closed[:, 1], color=color, lw=2, transform=ccrs.PlateCarree())
                                
def plot_variable_contours(ax, ds, variable_name, levels:int, mode):

    colors = iter(cm.hot(np.linspace(0, 1, levels-1)))

    if mode == "increasing":
        countour_values = np.linspace(ds[variable_name].min().values, ds[variable_name].max().values, levels)[1:-1]  # exclude min and max
        for c in countour_values:
            plot_contour(ax, ds, variable_name, c, mode, next(colors))
    elif mode == "decreasing":
        countour_values = np.linspace(ds[variable_name].max().values, ds[variable_name].min().values, levels)[1:-1]  # exclude max and min
        for c in countour_values:
            plot_contour(ax, ds, variable_name, c, mode, next(colors))


#---------------------------------------------------------------------------------
# DATA IMPORT
#---------------------------------------------------------------------------------
## Data from Michael's EddyPlasticEntrainment simulation
# load_folder = '//storage//shared//oceanparcels//output_data//data_Michael//EddyPlasticEntrainment//data//simulation//fibrel//'
# xarr = xr.open_mfdataset(os.path.join(load_folder, 'particles_2020-03-03.zarr'))
# indices = xarr.particle_class.values == 0 
# xarr = xarr.isel(trajectory=indices).drop_vars('particle_class')
# xarr

## Data from 2020-01-01 simulation with BGC
# load_folder = '/storage/shared/oceanparcels/output_data/data_Arjen/'
# xarr = xr.open_mfdataset(os.path.join(load_folder, 'particles_2020-01-01.zarr'))
# xarr

## Data from preprocessed 2020-01-01 simulation
load_folder = '/nethome/6281281/Thesis/Data/'
xarr = xr.open_mfdataset(os.path.join(load_folder, 'traj_preprocessed_2020-01-01.nc'))
# xarr

#---------------------------------------------------------------------------------
# Plotting
#---------------------------------------------------------------------------------

## Code to plot particle eddy classes at a specific time and depth range. 
time = np.datetime64('2020-01-06T00:00:00.000000000')
zmin, zmax = 200, 210 # depth range in meters

ds = select_traj_time_depth_range(xarr, zrange=(zmin, zmax), time=time)

# extent = get_traj_min_max_lon_lat(ds)

# fig, ax = plt.subplots(subplot_kw={'projection': proj}, figsize=(10, 8))
# setup_map(ax, extent=extent)

# plot_traj_colored_by_inside_eddy(ax, ds)

# ax.legend(loc='upper right', fontsize=12)

# ax.set_title(f'Particles between {zmin} and {zmax} m at {str(time)[:10]} that are in eddy', fontsize=16)

# fig.savefig('particles_eddy_classes_2020-01-06_200-300m.png', dpi=300)

## Test contours of variable
# Create a grid of x and y values between -2 and 2
x = np.arange(-2, 2, .2)
y = np.arange(-2, 2, .2)
X, Y = np.meshgrid(x, y)

Z = 8 - X**2 - Y**2

# Create a mock xarray.Dataset similar to ds, but with Z as a variable
n_traj = X.size
ds_test = xr.Dataset(
    {
        "Z": (["trajectory"], Z.flatten()),
        "lon": (["trajectory"], X.flatten()),
        "lat": (["trajectory"], Y.flatten()),
        "z": (["trajectory"], np.full(n_traj, (zmin + zmax) / 2)),
        "obs": (["trajectory"], np.zeros(n_traj, dtype=int)),
    },
    coords={
        "trajectory": np.arange(n_traj),
    }
)

fig, ax = plt.subplots(subplot_kw={'projection': proj}, figsize=(10, 8))
setup_map(ax, extent=[-2.5, 2.5, -2.5, 2.5])
plot_traj_colored_by_variable(ax, ds_test, var_name='Z', cmap=cm.autumn_r, norm=None)
plot_variable_contours(ax, ds_test, variable_name='Z', levels=5, mode='decreasing')
fig.savefig('test_variable_contour_points.png', dpi=300)