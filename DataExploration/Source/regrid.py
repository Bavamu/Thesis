import xarray as xr
import xesmf as xe
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from glob import glob

# Imports necessary for select_files function. 
from datetime import datetime, date, timedelta
import os

import sys
sys.path.insert(1, '/nethome/6281281/Thesis/')

#from functions import load_field_data

class Regridder:
    def __init__(self, mesh_in, mesh_out, **kwargs):
        self.area = kwargs.get("area", None)
        self.ind_in = kwargs.get("indices_in", None)
        self.ind_out = kwargs.get("indices_out", None)

        # User should provide either area or indices, but not both.
        if self.area is None: 
            if (self.ind_in is None) or (self.ind_out is None):
                raise ValueError("Either 'area' or both 'indices_in' and 'indices_out' must be provided.")

            self.ind_in = {"y_min": self.ind_in["lat"][0], "y_max": self.ind_in["lat"][-1], "x_min": self.ind_in["lon"][0], "x_max": self.ind_in["lon"][-1]}
            self.ind_out = {"y_min": self.ind_out["lat"][0], "y_max": self.ind_out["lat"][-1], "x_min": self.ind_out["lon"][0], "x_max": self.ind_out["lon"][-1]}
            
        else:
            if (self.ind_in is not None) or (self.ind_out is not None):
                raise ValueError("If 'area' is provided, 'indices_in' and 'indices_out' should not be provided.")
            
            # Get start and end indices of the center points (t-points) for the input and output meshes
            self.ind_in = Regridder.get_area_indices(mesh_in, "glamt", "gphit", self.area)
            self.ind_out = Regridder.get_area_indices(mesh_out, "glamt", "gphit", self.area)

        # Optionally remove dimensions (e.g. time, depth) )
        remove_dims = kwargs.get("remove_dims", [])
        mesh_in = Regridder.remove_dims(mesh_in, remove_dims)
        mesh_out = Regridder.remove_dims(mesh_out, remove_dims)

        # Optionally set depth levels based on wfiles. 
        self.depth_grid = kwargs.get("depth_grid", None)

        self.mesh_in = Regridder.prepare_grid(mesh_in, self.ind_in, depth_grid=self.depth_grid)
        self.mesh_out = Regridder.prepare_grid(mesh_out, self.ind_out, depth_grid=self.depth_grid)

        # self.mesh_in = Regridder.prepare_grid(mesh_in, self.ind_in)
        # self.mesh_out = Regridder.prepare_grid(mesh_out, self.ind_out)

        check_boundaries = kwargs.get("check", False)
        if check_boundaries:
            self.check_boundaries(self.mesh_in)
            self.check_boundaries(self.mesh_out)

        if ("nx" in kwargs) and ("ny" in kwargs):
            self.check_aggregate(self.mesh_in, self.mesh_out, kwargs["nx"], kwargs["ny"])
        elif ("nx" in kwargs) ^ ("ny" in kwargs):
            raise ValueError("Both 'nx' and 'ny' must be specified together.")

        self.regridder = xe.Regridder(self.mesh_in, self.mesh_out, "conservative", ignore_degenerate=True)
        
    @classmethod
    def remove_dims(cls, ds:xr.Dataset, remove_dims:list):
        for dim in remove_dims:
            if dim in ds.dims:
                ds = ds.isel(**{dim: 0})
        return ds

    @classmethod
    def get_area_indices(cls, data:xr.Dataset, x_coord:str, y_coord:str, bounds:list | tuple):
        if bounds is None:
            return 0, data.sizes[y_coord]-1, 0, data.sizes[x_coord]-1
        else:     
            lon_min, lon_max, lat_min, lat_max = bounds
            mask_lat = (data[y_coord] >= lat_min) & (data[y_coord] <= lat_max)
            mask_lon = (data[x_coord] >= lon_min) & (data[x_coord] <= lon_max)
            mask = mask_lat & mask_lon


            # Only select indices where mask is True
            y_idx, x_idx = np.where(mask)
            if len(y_idx) == 0 or len(x_idx) == 0:
                raise ValueError("No grid points found within the specified bounds.")

            y_min, y_max = y_idx.min(), y_idx.max()
            x_min, x_max = x_idx.min(), x_idx.max()

            return {"y_min": y_min, "y_max": y_max, "x_min": x_min, "x_max": x_max}
        
    @classmethod
    def select_area(cls, data:xr.Dataset, indices:dict):
        y_min, y_max, x_min, x_max = indices["y_min"], indices["y_max"], indices["x_min"], indices["x_max"]
        return data.isel(y=slice(y_min, y_max+1), x=slice(x_min, x_max+1))

    # Method to check whether the t-points (grid centers) are contained within the area defined by the
    # f-points (grid corners).    
    @classmethod
    def check_boundaries(cls, mesh:xr.Dataset):
        # Note: lengths lon_b, lat_b are 1 larger than lon, lat. 
        # Select lon_b[:-1], such that the indices of the f-points correspond to the indices of the t-points. 
        if np.any(mesh.lon[:, 0].values < mesh.lon_b[:-1, 0].values):
            raise ValueError("Some t-points on the West side of the domain have a lower longitude than the corresponding f-points.")
        if np.any(mesh.lon[:, -1].values > mesh.lon_b[:-1, -1].values):
            raise ValueError("Some t-points on the East side of the domain have a higher longitude than the corresponding f-points.")
        # Select lat_b[.., :1], such that the indices of the f-points correspond to the indices of the t-points.
        if np.any(mesh.lat[0, :].values < mesh.lat_b[0, 1:].values):
            raise ValueError("Some t-points on the South side of the domain have a lower latitude than the corresponding f-points.")
        if np.any(mesh.lat[-1, :].values > mesh.lat_b[-1, 1:].values):
            raise ValueError("Some t-points on the North side of the domain have a higher latitude than the corresponding f-points.")
    
    @classmethod
    def prepare_grid(cls, ds, indices, depth_grid=None):
        coords = dict(
                    lon_b=(["y_b", "x_b"], ds.glamf.values[indices["y_min"]-1:indices["y_max"]+1, indices["x_min"]-1:indices["x_max"]+1]),
                    lat_b=(["y_b", "x_b"], ds.gphif.values[indices["y_min"]-1:indices["y_max"]+1, indices["x_min"]-1:indices["x_max"]+1]),
                    lon=(["y", "x"], ds.glamt.values[indices["y_min"]:indices["y_max"]+1, indices["x_min"]:indices["x_max"]+1]),
                    lat=(["y", "x"], ds.gphit.values[indices["y_min"]:indices["y_max"]+1, indices["x_min"]:indices["x_max"]+1]),
                )
        
        if depth_grid is not None:
            coords["deptht"] = (["deptht"], depth_grid.deptht.values)

        return xr.Dataset(coords=coords)
    
    @classmethod
    def prepare_data(cls, ds, indices, variable_name, depth_grid=None):
        coords = dict(
                      lon=(["y", "x"], ds.nav_lon.values[indices["y_min"]:indices["y_max"]+1, indices["x_min"]:indices["x_max"]+1]),
                      lat=(["y", "x"], ds.nav_lat.values[indices["y_min"]:indices["y_max"]+1, indices["x_min"]:indices["x_max"]+1]),
                    )
        
        if depth_grid is not None:
            coords["deptht"] = (["deptht"], depth_grid.deptht.values)
            # In 3D case, data has shape (depth, y, x) 
            data_vars = dict(data=(['deptht', 'y', 'x'], ds[variable_name].values[:, indices["y_min"]:indices["y_max"]+1, indices["x_min"]:indices["x_max"]+1]))
        else:
            data_vars = dict(data=(['y', 'x'], ds[variable_name].values[indices["y_min"]:indices["y_max"]+1, indices["x_min"]:indices["x_max"]+1]))
        return xr.Dataset(coords=coords, data_vars=data_vars)

    @classmethod
    def check_aggregate(cls, mesh_in, mesh_out, nx, ny):
        lon_out = mesh_out.lon.values
        lat_out = mesh_out.lat.values
        lon_in = mesh_in.lon.values
        lat_in = mesh_in.lat.values

        if lon_out != lon_in[1::ny, 1::nx]:
            raise ValueError("The longitudes of the output mesh do not match the aggregated longitudes of the input mesh.")

        if lat_out != lat_in[1::ny, 1::nx]:
            raise ValueError("The latitudes of the output mesh do not match the aggregated latitudes of the input mesh.")
        
    def regrid(self, data, variable_name, **kwargs):
        data_ = Regridder.prepare_data(data, self.ind_in, variable_name, depth_grid=self.depth_grid)

        check_lon_lat = kwargs.get("check_lon_lat", False)
        if check_lon_lat:
            if not np.array_equal(self.mesh_in.lon.values, data_.lon.values):
                raise ValueError("The longitude coordinates of the input mesh and data do not match.")
            if not np.array_equal(self.mesh_in.lat.values, data_.lat.values):
                raise ValueError("The latitude coordinates of the input mesh and data do not match.")

        data_regridded = self.regridder(data_)
        data_regridded = data_regridded.rename({"lon": "nav_lon", "lat": "nav_lat", "data": variable_name})
        return data_regridded
    
    @classmethod
    def index_to_tpoint(cls, mesh, x, y):
        return mesh.glamt.values[y, x], mesh.gphit.values[y, x]
    
    @classmethod
    def tpoint_to_index(cls, mesh, lon, lat):
        #print(np.any((mesh.glamt.values == lon) & (mesh.gphit.values == lat)))
         
        mask = (mesh.glamt.values == lon) & (mesh.gphit.values == lat)
        ind = np.argwhere(mask)
        if ind.size != 0:
            y = ind[0, 0]
            x = ind[0, 1]

        else:
            x, y = None, None

        return x, y

class TemporalAggregator:
    def __init__(self, dir_phys, dir_bgc, date_start, dt_sim):
        self.dir_phys = dir_phys
        self.dir_bgc = dir_bgc
        self.date_start = date_start
        self.date_stop = date_start + dt_sim

        self.day = np.timedelta64(1, 'D')

        self.bgc_dates, _ = self.select_dates_and_files(self.dir_bgc, "chl_%4i*.nc", self.date_start, self.date_stop)
        start_phys = self.bgc_dates[0] - np.timedelta64(3, 'D')
        stop_phys = self.bgc_dates[-1] + np.timedelta64(3, 'D')
        self.phys_dates, self.T_files = self.select_dates_and_files(self.dir_phys, "psy4v3r1-daily_T_%4i-*.nc", start_phys, stop_phys)
        _, self.S_files = self.select_dates_and_files(self.dir_phys, "psy4v3r1-daily_S_%4i-*.nc", start_phys, stop_phys)

    # Fieldset creation helper functions
    def select_dates_and_files(self, dirread, string_, date_start, date_stop, i_date_s=-13, i_date_e=-3, dt_margin=8):
        # set dt_margin to e.g. 32 when dealing with monthly data, or 8 when dealing with weekly data
        yr0 = date_start.year

        time_start = date_start - timedelta(days=dt_margin)
        time_end = date_stop + timedelta(days=dt_margin)
        yrEnd = time_end.year

        ragged_files = [glob(dirread + string_ % (yr0+i)) for i in range(-1, yrEnd-yr0+1)]
        possible_files = []

        for i in range(len(ragged_files)):
            for file_ in ragged_files[i]:
                possible_files.append(file_)

        possible_files = sorted(possible_files)

        indices_use = []
        dates = []
        for i1, file_ in enumerate(possible_files):
            str_date = os.path.basename(file_)[i_date_s:i_date_e]
            date = np.datetime64(str_date)

            if date.astype('datetime64[D]') > time_start and date.astype('datetime64[D]') < time_end:
                indices_use.append(i1)
                dates.append(date)

        files_use = list(possible_files[i] for i in indices_use)
        return np.array(dates), files_use
    
    def load_data(self):
        ds_list = []
        for ii, date in enumerate(self.phys_dates):
            ds_T = xr.open_dataset(self.T_files[ii])
            ds_S = xr.open_dataset(self.S_files[ii])
            
            ds_T["S"] = ds_S['vosaline']
            ds_T = ds_T.expand_dims({'time': [ds_T.time_counter.values]})
            ds_list.append(ds_T)    

        return xr.concat(ds_list, dim='time')

    def aggregate(self, data, time_window=7):
        return data.rolling(time={"time": time_window}, center=True).mean().dropna(dim="time", how="all")

# def plot_field(ax, ds, var_name):
#     lon = ds['nav_lon'].values
#     lat = ds['nav_lat'].values

#     var_name_in_dataset = variable_settings.loc[var_name, "ds_name_source"]
#     if var_name_in_dataset == "talk":
#         variables = list(ds.data_vars)
#         if "talk" not in variables: var_name_in_dataset = "alk"
#     if var_name_in_dataset == "dissic":
#         variables = list(ds.data_vars)
#         if "dissic" not in variables: var_name_in_dataset = "dic"

#     var_values = ds[var_name_in_dataset].values
#     mesh = ax.pcolormesh(lon, lat, var_values)

#     return mesh


# def plot_field(ax, ds, var_name):
#     lon = ds['nav_lon'].values
#     lat = ds['nav_lat'].values

#     var_values = ds[var_name].values
#     mesh = ax.pcolormesh(lon, lat, var_values)

#     return mesh


ocean_mesh = xr.open_dataset("/storage/shared/oceanparcels/input_data/MOi/domain_ORCA0083-N006/PSY4V3R1_mesh_hgr.nc")
bgc_mesh = xr.open_dataset("/storage/shared/oceanparcels/input_data/MOi/domain_ORCA025-N006/mesh_hgr_PSY4V3_deg.nc")
phys_data = xr.open_dataset("/storage/shared/oceanparcels/input_data/MOi/GLO12/psy4v3r1-daily_T_2020-07-04.nc")

# # Testing: make input grids and data smaller
# bounds = [-3, 9, 67.5, 71.5]

# rgdr = Regridder(ocean_mesh, bgc_mesh, depth_grid = phys_data.deptht, bounds=bounds, check_boundaries=True, remove_dims=["t", "z"])
# data_regridded = rgdr.regrid(phys_data, "votemper", check_lon_lat=True)

#----------------------------------------------------------------------------------------------------------------------
# Plot data before regridding 
# fig, axes = plt.subplots(1, 1, figsize=(12, 6))
# plot_field(axes, phys_data.isel(deptht=0), "votemper")
# axes.set_title('Original Data (Ocean Mesh)')
# fig.tight_layout()
# fig.savefig("/nethome/6281281/Thesis/DataExploration/Source/regrid_input.png")

# # Plot grid points
# fig, axes = plt.subplots(1, 2, figsize=(12, 6))
# axes[0].scatter(ocean_mesh.glamf.values.flatten(), ocean_mesh.gphif.values.flatten(), s=1, color='blue', label='Ocean Mesh')
# axes[1].scatter(bgc_mesh.glamf.values.flatten(), bgc_mesh.gphif.values.flatten(), s=1, color='blue', label='BGC Mesh')
# fig.savefig("/nethome/6281281/Thesis/DataExploration/Source/regrid_grids.png")

#print(phys_data["votemper"].values)

# print(ocean_mesh["nav_lon"].min().values)
# print(ocean_mesh["nav_lon"].max().values)
# print(ocean_mesh["nav_lon"].values)
#print(select_area_grids(ocean_mesh.isel(t=0), bounds)["glamf"].values)

#phys_data_regrid = regrid(ocean_mesh, bgc_mesh, phys_data.isel(deptht=0), "votemper")

#print(phys_data_regrid["data"].values)

## Plot to check if regridding worked
# fig, axes = plt.subplots(1, 2, figsize=(12, 6))
# plot_field(axes[0], phys_data.isel(deptht=0), "votemper")
# axes[0].set_title('Original Data (Ocean Mesh)')
# plot_field(axes[1], phys_data_regrid, "data")
# axes[1].set_title('Regridded Data (BGC Mesh)')
# fig.tight_layout()
# fig.savefig("/nethome/6281281/Thesis/DataExploration/Source/regrid_test.png")


