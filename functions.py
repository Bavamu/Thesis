import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnchoredText
from matplotlib.colors import BoundaryNorm
import pandas as pd
from pathlib import Path
import cartopy.crs as ccrs
import re

from scipy.spatial import ConvexHull

import cmocean.cm as ocm
np.random.seed(42)  # For reproducibility

#%% Functions for observations data
#---------------------------------------------------------------------------
# Function to load one of the (Parquet) data sets obtained during preprocessing
def load_obs_dataset(root_folder: Path, regrid: bool, sampling_strategy: str, date: str, pca: bool = False):
    data_folder = root_folder / "Data" / "Observations"

    regrid_folder = "Regridded" if regrid else "NotRegridded"
    if pca:
        regrid_folder += "_PCA/"
    else:
        regrid_folder += "/"

    match sampling_strategy:
        case 'equal class': sampling_folder = "EqualClass/"
        case 'equal class per time': sampling_folder = "EqualClassPerTime/"

    file_name = f"{date}_principal_components.parquet" if pca else f"{date}.parquet"

    file_path = data_folder / regrid_folder / sampling_folder / file_name
    if not file_path.exists():
        raise FileNotFoundError(f"No file found at {file_path}. Please check the path and filename.")
    
    df = pd.read_parquet(file_path)
    return df
    


#%% Functions for trajectories
#---------------------------------------------------------------------------

## Functions to select trajectory data based on time and depth criteria

# Function to load preprocessed trajectory dataset for a given date
def load_prep_traj_dataset(root_folder: Path, regrid: bool, date: str):
    data_folder = root_folder / "Data" / "Trajectories"

    regrid_folder = "Regridded/" if regrid else "NotRegridded/"

    file_name = f"{date}.nc"

    file_path = data_folder / regrid_folder / file_name
    if not file_path.exists():
        raise FileNotFoundError(f"No file found at {file_path}. Please check the path and filename.")
    
    ds = xr.open_mfdataset(file_path)
    return ds

# Function to select data at a specific time or within a time range
def select_traj_time(ds, time):
    time_values = ds.isel(trajectory=5).time.values
    
    if isinstance(time, np.datetime64):
        time_mask = (time_values == time)
    elif isinstance(time, tuple):
        start, stop = time
        time_mask = (time_values >= start) & (time_values <= stop)
    ds_sel = ds.isel(obs=time_mask)
    return ds_sel

# Function to select trajectories that stay within a given depth range for the entire simulation time. 
def select_traj_in_depth_range(xarr, zrange):
    #print(xarr['z'].shape)
    min_depth, max_depth = zrange
    z_mask = (xarr['z'] >= min_depth) & (xarr['z'] < max_depth)
    traj_mask = z_mask.all(dim='obs')
    xarr_sel = xarr.isel(trajectory=traj_mask.values)
    return xarr_sel

# Function that combines time selection and depth range selection
def select_traj_time_depth_range(xarr, zrange, time):
    xarr_time_sel = select_traj_time(xarr, time)
    xarr_sel = select_traj_in_depth_range(xarr_time_sel, zrange)
    return xarr_sel

# Function to randomly sample Nsamples trajectories from data set. 
def sample_traj(xarr, Nsamples):
    # Random sampling of trajectories
    Ntraj = xarr.dims['trajectory']
    indices = np.random.randint(0, Ntraj - 1, Nsamples, dtype=int)
    return xarr.isel(trajectory=indices)

# Function to find min and max lon/lat from trajectory dataset
def get_traj_min_max_lon_lat(ds):
    lon_min = ds['lon'].min().values
    lon_max = ds['lon'].max().values
    lat_min = ds['lat'].min().values
    lat_max = ds['lat'].max().values
    #return [0.95*lon_min, 1.05*lon_max, 0.95*lat_min, 1.05*lat_max]
    return [lon_min, lon_max, lat_min, lat_max]

# Get lon, lat (np arrays) of particles inside eddy periphery (inside_eddy == 1) or eddy core (inside_eddy == 2)
# Input dataset should only contain one time (obs).  
def get_lon_lat_inside_eddy(ds_traj, inside_eddy: int):
    mask = ds_traj['inside_eddy'].values == inside_eddy  # Note: sometimes shape = (Ntraj, 1)
    if mask.ndim == 2:
        mask = mask[:, 0] # Reduce to (Ntraj,)
    lon = ds_traj['lon'].isel(trajectory=mask).values
    lat = ds_traj['lat'].isel(trajectory=mask).values
    return lon, lat

# Get min and max lon and lat of particles inside eddy for one time (observation) in dataset. 
def get_min_max_lon_lat_in_eddy_traj(ds_traj):
    mask = ds_traj.inside_eddy.values > 0
    if mask.ndim == 2:
        mask = mask[:, 0]  # Reduce to (Ntraj,)
    lon = ds_traj['lon'].isel(trajectory=mask).values
    lat = ds_traj['lat'].isel(trajectory=mask).values

    return np.min(lon), np.max(lon), np.min(lat), np.max(lat)

# Get eddy center (mean lon and lat of particles inside eddy core) for one time (observation) in dataset.
def get_eddy_center(ds_traj):
    lon, lat = get_lon_lat_inside_eddy(ds_traj, inside_eddy=2)
    return np.nanmean(lon), np.nanmean(lat)


#---------------------------------------------------------------------------

## Functions for plotting trajectory data 
def plot_eddy_convex_hull(ax, ds_traj):
    def get_convex_hull(ds, inside_eddy):
        lon_inside, lat_inside = get_lon_lat_inside_eddy(ds, inside_eddy)
        points = np.column_stack((lon_inside, lat_inside))
        hull = ConvexHull(points)

        # Extract hull vertices in CCW order
        hull_points = points[hull.vertices]
        # CLOSE the contour manually
        hull_points_closed = np.vstack([hull_points, hull_points[0]])

        return hull_points_closed
    
    hull_peri = get_convex_hull(ds_traj, inside_eddy=1)
    hull_core = get_convex_hull(ds_traj, inside_eddy=2)

    ax.plot(hull_peri[:, 0], hull_peri[:, 1], 'k--', lw=2, transform=ccrs.PlateCarree(), label='Eddy Periphery')
    ax.plot(hull_core[:, 0], hull_core[:, 1], 'r--', lw=2, transform=ccrs.PlateCarree(), label='Eddy Core')


def plot_traj_colored_by_inside_eddy(ax, ds, **kwargs):
    labels = {0: "Outside", 1: "Periphery", 2: "Core"}
    colors = {
            0: "#0066FF",
            1: '#00F300',
            2: '#FD0000'
            }
    alpha = kwargs.get('alpha', 0.5)

    for ii in [0, 1, 2]:
        lon, lat = get_lon_lat_inside_eddy(ds, ii)
        ax.scatter(lon, lat, s=5, alpha=alpha, label=labels[ii], color=colors[ii], transform=ccrs.PlateCarree())

def plot_traj_colored_by_variable(ax, ds, var_name, cmap, norm):
    sc = ax.scatter(ds['lon'].values, ds['lat'].values, c=ds[var_name].values, s=5, cmap=cmap, norm=norm, alpha=0.7, transform=ccrs.PlateCarree())
    return sc



#%% Functions for fields
#---------------------------------------------------------------------------

## Functions to load field data

# Function to load physical or BGC fields for a given date
def load_field_data(folder:str, time:np.datetime64, var_name:str, var_type:str):
    time_str = np.datetime_as_string(time, unit='D')
    folder_path = Path(folder)

    # match var_type:
    #     case "physical": variable_substr = f"psy4v3r1-daily_{var_name}"
    #     case "bgc": variable_substr = f"biomer4v2r1-weekly_{var_name}"
    if var_type == "physical":
        variable_substr = f"psy4v3r1-daily_{var_name}"
    elif var_type == "bgc":
        variable_substr = f"biomer4v2r1-weekly_{var_name}"
    
    try:
        ds = xr.open_mfdataset(folder_path / f"{variable_substr}_{time_str}.nc")
    except FileNotFoundError:
        raise FileNotFoundError(f"No .nc files found in {folder} with '{time_str}' and '{variable_substr}' in the filename.")
    
    # Select LBE area
    #ds = select_LBE_area(ds)
    return ds

#---------------------------------------------------------------------------

## Functions to select field data 

def select_area_fields(ds:xr.Dataset, bounds):
    lon_min, lon_max, lat_min, lat_max = bounds
    mask_lat = (ds.nav_lat >= lat_min) & (ds.nav_lat <= lat_max)
    mask_lon = (ds.nav_lon >= lon_min) & (ds.nav_lon <= lon_max)
    
    mask = mask_lon & mask_lat
    return ds.where(mask.compute(), drop=True)
    
def select_volume_fields(ds:xr.Dataset, bounds):
    lon_min, lon_max, lat_min, lat_max, z_min, z_max = bounds
    mask_lat = (ds.nav_lat >= lat_min) & (ds.nav_lat <= lat_max)
    mask_lon = (ds.nav_lon >= lon_min) & (ds.nav_lon <= lon_max)
    mask_depth = (ds.deptht >= z_min) & (ds.deptht <= z_max)
    
    mask = mask_lon & mask_lat & mask_depth
    return ds.where(mask.compute(), drop=True)

def select_area_fields(ds:xr.Dataset, bounds):
    lon_min, lon_max, lat_min, lat_max = bounds
    mask_lat = (ds.nav_lat >= lat_min) & (ds.nav_lat <= lat_max)
    mask_lon = (ds.nav_lon >= lon_min) & (ds.nav_lon <= lon_max)
    
    mask = mask_lon & mask_lat
    return ds.where(mask.compute(), drop=True)
    
def select_volume_fields(ds:xr.Dataset, bounds):
    lon_min, lon_max, lat_min, lat_max, z_min, z_max = bounds
    mask_lat = (ds.nav_lat >= lat_min) & (ds.nav_lat <= lat_max)
    mask_lon = (ds.nav_lon >= lon_min) & (ds.nav_lon <= lon_max)
    mask_depth = (ds.deptht >= z_min) & (ds.deptht <= z_max)
    
    mask = mask_lon & mask_lat & mask_depth
    return ds.where(mask.compute(), drop=True)

#%% Functions for plotting

#---------------------------------------------------------------------------
class VariableLabelFormatter:
    @classmethod
    def get_desc(cls, var, var_table):
        return var_table.loc[var, 'description']
    
    @classmethod
    def get_Desc(cls, var, var_table):
        desc = cls.get_desc(var, var_table)
        if not desc:
            return desc
        return desc[0].upper() + desc[1:]
    
    @classmethod
    def get_symbol(cls, var, var_table):
        return f"${var_table.loc[var, 'symbol']}$"
    
    @classmethod
    def get_unit(cls, var, var_table, order_of_mag=0):
        unit_ = var_table.loc[var, 'unit']
        substrings = unit_.split()
        unit_formatted =  '\\,'.join([f"{s}" for s in substrings])
        
        if order_of_mag != 0:
            unit_formatted = f"10^{{{order_of_mag}}}\\," + unit_formatted

        return f"\\mathrm{{[{unit_formatted}]}}"

    # Method to get full label; description symbol [unit]
    @classmethod
    def get_label(cls, var, var_table, order_of_mag=0):
        Desc = cls.get_Desc(var, var_table)
        symbol = var_table.loc[var, 'symbol']
        unit = cls.get_unit(var, var_table, order_of_mag=order_of_mag)

        if symbol == '':
            label = f"{Desc} ${unit}$"
        else:
            label = f"{Desc} ${symbol}\\,{unit}$"
        return label
    
    @classmethod
    def get_short_label(cls, var, var_table, order_of_mag=0):
        symbol = var_table.loc[var, 'symbol']
        unit = cls.get_unit(var, var_table, order_of_mag=order_of_mag)
        if unit == '':
            return f"${symbol}$"
        else:
            return f"${symbol}\\,{unit}$"
    
    @classmethod 
    def get_cmap(cls, var, var_table):
        cmap_name = var_table.loc[var, 'colormap']
        if hasattr(ocm, cmap_name):
            cmap = getattr(ocm, cmap_name)
        else:
            cmap = plt.cm.get_cmap(cmap_name)
        return cmap

def add_panel_label(ax, panel_label, **kwargs):
    loc = kwargs.get('loc', 'upper left')
    fontsize = kwargs.get('fontsize', 12)
    alpha = kwargs.get('alpha', 0.8)

    at = AnchoredText(
        panel_label,
        loc=loc,
        prop=dict(size=fontsize, family='DejaVu Sans', style="italic"),
        frameon=True,
    )
    at.patch.set_boxstyle("round,pad=0.,rounding_size=0.2")
    at.patch.set_facecolor("#f0f0f0d3")
    at.patch.set_alpha(alpha)
    ax.add_artist(at)

## Functions for setting up maps with cartopy
# def setup_map(ax, extent=None, xlocs=None, ylocs=None, **kwargs):
#     if not extent:
#         extent = [-5, 10.5, 67, 72.5]
    
#     fontsize = kwargs.get('fontsize', 14)
    
#     projection = kwargs.get('projection', ccrs.PlateCarree())

#     ax.set_extent(extent, crs=projection)

#     # If xlocs, ylocs are not provided, let cartopy choose the locations 
#     # of the gridlines automatically. Ohterwise, use the provided locations.
#     if (xlocs is None) and (ylocs is None):
#         gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.7)
#     else:
#         gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.7,
#                           xlocs=xlocs, ylocs=ylocs)
#     hide_gl = kwargs.get('hide_gl', ['right', 'top'])
#     if 'bottom' in hide_gl:
#         gl.bottom_labels = False
#     if 'top' in hide_gl:
#         gl.top_labels = False
#     if 'right' in hide_gl:
#         gl.right_labels = False
#     if 'left' in hide_gl:
#         gl.left_labels = False
#     gl.xlabel_style = {'size': fontsize, 'color': 'black'} 
#     gl.ylabel_style = {'size': fontsize, 'color': 'black'}

def map_format(ax, **kwargs):
    gridline_fontsize = kwargs.get('gridline_fontsize', 12)
    extent = kwargs.get('extent', [-4, 10.5, 67, 72])
    xlocs = kwargs.get('xlocs', None)
    ylocs = kwargs.get('ylocs', None)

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

    gl.x_inline = False
    gl.y_inline = False

    # move labels outside the map frame
    gl.xpadding = 8
    gl.ypadding = 8

    gl.xlabel_style = {'size': gridline_fontsize}
    gl.ylabel_style = {'size': gridline_fontsize}

    gl.rotate_labels = False

    return ax, gl

#---------------------------------------------------------------------------
## General plot functions
def get_discrete_cmap(cmap, minvar, maxvar, num_colors):
    # 1. Pick a cmocean colormap and discretize it
    cmap_discrete = cmap.resampled(num_colors)

    # 2. Define the boundaries
    bounds = np.linspace(minvar, maxvar, num_colors+1)
    norm = BoundaryNorm(bounds, num_colors)

    return cmap_discrete, norm

