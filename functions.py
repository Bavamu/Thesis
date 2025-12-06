import numpy as np
import xarray as xr
import cartopy.crs as ccrs

#---------------------------------------------------------------------------
## Functions to select data based on time and depth criteria

# Function to select data at a specific time or within a time range
def select_time(ds, time):
    time_values = ds.isel(trajectory=0).time.values
    if isinstance(time, np.datetime64):
        time_mask = (time_values == time)
    elif isinstance(time, tuple):
        start, stop = time
        time_mask = (time_values >= start) & (time_values <= stop)
    ds_sel = ds.isel(obs=time_mask)
    return ds_sel

# Function to select trajectories that stay within a given depth range for the entire simulation time. 
def select_trajectories_in_depth_range(xarr, zrange):
    #print(xarr['z'].shape)
    min_depth, max_depth = zrange
    z_mask = (xarr['z'] >= min_depth) & (xarr['z'] < max_depth)
    traj_mask = z_mask.all(dim='obs')
    xarr_sel = xarr.isel(trajectory=traj_mask.values)
    return xarr_sel

# Function that combines time selection and depth range selection
def select_particles_time_depth_range(xarr, zrange, time):
    xarr_time_sel = select_time(xarr, time)
    xarr_sel = select_trajectories_in_depth_range(xarr_time_sel, zrange)
    return xarr_sel

def sample_trajectories(xarr, Nsamples):
    # Random sampling of trajectories
    Ntraj = xarr.dims['trajectory']
    indices = np.random.randint(0, Ntraj - 1, Nsamples, dtype=int)
    return xarr.isel(trajectory=indices)

#---------------------------------------------------------------------------
## Functions for setting up maps with cartopy

# Function to find min and max lon/lat 
def get_min_max_lon_lat(ds):
    lon_min = ds['lon'].min().values
    lon_max = ds['lon'].max().values
    lat_min = ds['lat'].min().values
    lat_max = ds['lat'].max().values
    #return [0.95*lon_min, 1.05*lon_max, 0.95*lat_min, 1.05*lat_max]
    return [lon_min, lon_max, lat_min, lat_max]

def setup_map(ax, extent=None, xlocs=None, ylocs=None):
    if not extent:
        extent = [-5, 10.5, 67, 72.5]
    # If extent is provided, expand it by 5% on each side
    else:
        extent[0] -= 0.1
        extent[1] += 0.1
        extent[2] -= 0.1
        extent[3] += 0.1
    ax.set_extent(extent, crs=ccrs.PlateCarree())

    # If xlocs, ylocs are not provided, let cartopy choose the locations 
    # of the gridlines automatically. Ohterwise, use the provided locations.
    if (xlocs is None) and (ylocs is None):
        gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.7)
    else:
        gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.7,
                          xlocs=xlocs, ylocs=ylocs)
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {'size': 14, 'color': 'black'} 
    gl.ylabel_style = {'size': 14, 'color': 'black'}

