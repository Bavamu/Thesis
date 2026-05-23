import matplotlib.pyplot as plt
from matplotlib.pyplot import cm
import matplotlib.tri as tri
import numpy as np
import xarray as xr
import pandas as pd
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmocean.cm as ocm
import os
from pathlib import Path

from scipy.spatial import ConvexHull

import sys
project_root = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(project_root))
from functions import get_traj_min_max_lon_lat, plot_eddy_convex_hull, plot_traj_colored_by_inside_eddy, select_traj_time_depth_range, setup_map, plot_traj_colored_by_variable
from functions import VariableLabelFormatter as vlf

proj = ccrs.PlateCarree()
variable_settings = pd.read_csv(project_root / "variables.csv", sep=",").fillna("")
variable_settings.set_index('variable_name', inplace=True)

# ds should only contain one obs (time)
def plot_contour(ax, ds, variable_name, contour_value, mode:str, color, **kwargs):
    if mode == "increasing":
        mask = ds[variable_name] <= contour_value
    elif mode == "decreasing":
        mask = ds[variable_name] >= contour_value
    elif mode == "equal":
        mask = ds[variable_name] == contour_value
    else:
        raise ValueError("Mode must be 'increasing', 'decreasing', or 'equal'")
    
    if mask.ndim == 2:
        mask = mask[:, 0] # Reduce to (Ntraj,

    lon = ds['lon'].isel(trajectory=mask).values 
    lat = ds['lat'].isel(trajectory=mask).values

    points = np.column_stack((lon, lat))
    hull = ConvexHull(points)

    # Extract hull vertices in CCW order
    hull_points = points[hull.vertices]
    # CLOSE the contour manually
    hull_points_closed = np.vstack([hull_points, hull_points[0]])

    label = kwargs.get('label', None)

    if label:
        ax.plot(hull_points_closed[:, 0], hull_points_closed[:, 1], color=color, lw=2, transform=ccrs.PlateCarree(), label = label)
    else:
        ax.plot(hull_points_closed[:, 0], hull_points_closed[:, 1], color=color, lw=2, transform=ccrs.PlateCarree())
    
    #ax.text(hull_points_closed[0, 0], hull_points_closed[0, 1], f'{contour_value:.2f}', color=color, fontsize=10, transform=ccrs.PlateCarree())
                                
# def plot_variable_contours(ax, ds, variable_name, levels:int, mode):

#     colors = iter(cm.hot(np.linspace(0, 1, levels-1)))

#     if mode == "increasing":
#         countour_values = np.linspace(ds[variable_name].min().values, ds[variable_name].max().values, levels)[1:-1]  # exclude min and max
#         for c in countour_values:
#             plot_contour(ax, ds, variable_name, c, mode, next(colors))
#     elif mode == "decreasing":
#         countour_values = np.linspace(ds[variable_name].max().values, ds[variable_name].min().values, levels)[1:-1]  # exclude max and min
#         for c in countour_values:
#             plot_contour(ax, ds, variable_name, c, mode, next(colors))

def interp_triangular(ds, variable, ngrid):
    # Extract lon, lat, variable values from the dataset
    lon = ds['lon'].values.flatten()
    lat = ds['lat'].values.flatten()
    values = ds[variable].values.flatten()
    
    # Create grid values first.
    lon_grid = np.linspace(ds['lon'].min().values, ds['lon'].max().values, ngrid)
    lat_grid = np.linspace(ds['lat'].min().values, ds['lat'].max().values, ngrid)

    # Linearly interpolate the data (x, y) on a grid defined by (xi, yi).
    triang = tri.Triangulation(lon, lat)
    interpolator = tri.LinearTriInterpolator(triang, values)
    lon_g, lat_g = np.meshgrid(lon_grid, lat_grid)
    var_g = interpolator(lon_g, lat_g)

    lon_g, lat_g = np.meshgrid(lon_grid, lat_grid)

    return lon_g, lat_g, var_g

def plot_variable_contours_grid(ax, ds, variable_name, variable_settings, levels:int, ngrid=100, filled = False):
    lon_g, lat_g, var_g = interp_triangular(ds, variable_name, ngrid=ngrid)


    cmap=vlf.get_cmap(variable_name, variable_settings)

    if filled:
        cntr = ax.contour(lon_g, lat_g, var_g, levels=levels, linewidths=0.5, colors="k",transform=ccrs.PlateCarree())
        cntrf = ax.contourf(lon_g, lat_g, var_g, levels=levels, cmap=cmap, transform=ccrs.PlateCarree())
    else: 
        cntr = ax.contour(lon_g, lat_g, var_g, levels=levels, cmap=cmap, transform=ccrs.PlateCarree())
        ax.clabel(cntr, inline=True, fontsize=8, fmt="%.2f")
    return cntr

def plot_variable_contours(ax, ds, variable_name, variable_settings, levels:int, filled = False):

    lon, lat, values = ds['lon'].values.flatten(), ds['lat'].values.flatten(), ds[variable_name].values.flatten()
    cmap=vlf.get_cmap(variable_name, variable_settings)

    if filled:
        ax.tricontour(lon, lat, values, levels=levels, linewidths=0.5, colors="k",transform=ccrs.PlateCarree())
        cntr = ax.tricontourf(lon, lat, values, levels=levels, cmap=cmap, transform=ccrs.PlateCarree())
    else: 
        cntr = ax.tricontour(lon, lat, values, levels=levels, cmap=cmap, transform=ccrs.PlateCarree())
        ax.clabel(cntr, inline=True, fontsize=8, fmt="%.2f")
    return cntr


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
load_folder = Path('/storage/shared/oceanparcels/output_data/data_Arjen/')
xarr = xr.open_mfdataset(load_folder / 'particles_2020-01-01.zarr')
# xarr

## Data from preprocessed 2020-01-01 simulation
# load_folder = Path('/nethome/6281281/Thesis/Data/')
# xarr = xr.open_mfdataset(os.path.join(load_folder, 'traj_preprocessed_2020-01-01.nc'))
# xarr

#---------------------------------------------------------------------------------
# Plotting
#---------------------------------------------------------------------------------

## Code to how the eddy classes of particles compare to contours of a variable at a specific time and depth range.
## Left plot shows the particles with inside eddy classes and the variable contours. The right plot shows the  
## reconstructed variable fields. 
time = np.datetime64('2020-02-28T00:00:00.000000000')
#zmin, zmax = 0, 10 # depth range in meters
zmin, zmax = 400, 410 # depth range in meters
var = 'DIC' # variable name (abbreviation)

ds = select_traj_time_depth_range(xarr, zrange=(zmin, zmax), time=time)
print("Number of particles selected:", ds.dims['trajectory'])

#extent = [1.5, 4.5, 69, 70.5]
extent = [1.5, 5.0, 68.5, 70.3]
#extent = [-5, 10.5, 67, 72.5]

levels = 15
mask = (ds['lon'] >= extent[0]) & (ds['lon'] <= extent[1]) & (ds['lat'] >= extent[2]) & (ds['lat'] <= extent[3])
ds = ds.isel(trajectory=mask.values[:, 0])


fig, axs = plt.subplots(1, 2, subplot_kw={'projection': proj}, figsize=(12, 4))
# Plot on the left: particles  coloured by variable
setup_map(axs[0], extent=extent)
plot_traj_colored_by_inside_eddy(axs[0], ds, alpha=0.2)
#cntr = plot_variable_contours(ax, ds, variable_name=var, formatter=formatter, levels=5)
cntr = plot_variable_contours_grid(axs[0], ds, variable_name=var, variable_settings=variable_settings, levels=levels)
#axs[0].set_title(f'{formatter.Desc} of particles between {zmin} and {zmax} m at {str(time)[:10]}', fontsize=16)

# Plot on the right: contours of variable
setup_map(axs[1], extent=extent, hide_gl=['right', 'top', 'left'])
#cntr = plot_variable_contours_grid(axs[1], ds, variable_name=var, variable_settings=variable_settings, levels=5, filled=True)
cntr = plot_variable_contours(axs[1], ds, variable_name=var, variable_settings=variable_settings, levels=levels, filled=True)
#axs[1].set_title(f'Contours of {formatter.Desc} between {zmin} and {zmax} m at {str(time)[:10]}', fontsize=16)

#fig.suptitle(f'{formatter.Desc} of particles and contours between {zmin} and {zmax} m at {str(time)[:10]}', fontsize=18)
fig.suptitle(f'${zmin} \\leq z < {zmax}$ m at {str(time)[:19]}, {vlf.get_desc(var, variable_settings)}', fontsize=16)

fig.tight_layout()

fig.savefig(f'particles_eddy_classes_{str(time)[:10]}_{zmin}-{zmax}m_contours_{var}.png', dpi=300)

#---------------------------------------------------------------------------------
## Code to plot particle eddy classes at a specific time and depth range, together with the contours of a variable.
# time = np.datetime64('2020-01-06T00:00:00.000000000')
# zmin, zmax = 200, 210 # depth range in meters
# var = 'conservative_temperature' # variable name (abbreviation)

# extent = [1.5, 4.5, 69, 70.5]
# ds = select_traj_time_depth_range(xarr, zrange=(zmin, zmax), time=time)
# mask = (ds['lon'] >= extent[0]) & (ds['lon'] <= extent[1]) & (ds['lat'] >= extent[2]) & (ds['lat'] <= extent[3])
# ds = ds.isel(trajectory=mask.values[:, 0])

# #extent = get_traj_min_max_lon_lat(ds)

# fig, ax = plt.subplots(subplot_kw={'projection': proj}, figsize=(10, 8))
# setup_map(ax, extent=extent)

# plot_traj_colored_by_inside_eddy(ax, ds)
# #cntr = plot_variable_contours(ax, ds, variable_name=var, formatter=formatter, levels=5)
# cntr = plot_variable_contours_grid(ax, ds, variable_name=var, variable_settings=variable_settings, levels=5)

# ax.legend(loc='upper right', fontsize=12)

# ax.set_title(f'Particles ${zmin} \\leq z < {zmax}$ m at {str(time)[:19]} with {formatter.desc} contours', fontsize=16)

# fig.savefig(f'particles_eddy_classes_{str(time)[:10]}_{zmin}-{zmax}m_contours_{var}.png', dpi=300)

#---------------------------------------------------------------------------------
## Test contours of variable
# Create a grid of x and y values between -2 and 2
# x = np.arange(-2, 2, .2)
# y = np.arange(-2, 2, .2)
# X, Y = np.meshgrid(x, y)

# Z = 8 - X**2 - Y**2

# # Create a mock xarray.Dataset similar to ds, but with Z as a variable
# n_traj = X.size
# ds_test = xr.Dataset(
#     {
#         "Z": (["trajectory"], Z.flatten()),
#         "lon": (["trajectory"], X.flatten()),
#         "lat": (["trajectory"], Y.flatten()),
#         "z": (["trajectory"], np.full(n_traj, (np.min(Z) + np.max(Z)) / 2)),
#         "obs": (["trajectory"], np.zeros(n_traj, dtype=int)),
#     },
#     coords={
#         "trajectory": np.arange(n_traj),
#     }
# )

# fig, ax = plt.subplots(subplot_kw={'projection': proj}, figsize=(10, 8))
# setup_map(ax, extent=[-2.5, 2.5, -2.5, 2.5])
# plot_traj_colored_by_variable(ax, ds_test, var_name='Z', cmap=cm.autumn_r, norm=None)
# plot_variable_contours(ax, ds_test, variable_name='Z', variable_settings=variable_settings, levels=5)
# fig.savefig('test_variable_contour_points.png', dpi=300)