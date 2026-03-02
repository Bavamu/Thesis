import re

import xarray as xr
import xesmf as xe
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
from glob import glob

# Imports necessary for select_files function. 
from datetime import datetime, date, timedelta
import os



# DELETE: only used for testing purposes
# import sys
# sys.path.insert(1, '/nethome/6281281/Thesis/')
#from functions import select_area_fields

class Regridder:
    """
    Class for spatial regridding (coarsening) from a fine input mesh to a coarse output mesh. The user can specify the area to be regridded by providing the indices of the t-points of the input and output meshes. 
    """
    def __init__(self, mesh_in, mesh_out, **kwargs):
        self.ind_in = kwargs.get("indices_in", None)
        self.ind_out = kwargs.get("indices_out", None)

        # Optionally remove dimensions (e.g. time, depth) )
        remove_dims = kwargs.get("remove_dims", [])
        mesh_in = Regridder.remove_dims(mesh_in, remove_dims)
        mesh_out = Regridder.remove_dims(mesh_out, remove_dims)

        # User should provide indices for the input and output mesh.
        if (self.ind_in is None) or (self.ind_out is None):
            raise ValueError("Either 'area' or both 'indices_in' and 'indices_out' must be provided.")

        # By using [-1] we get the last INCLUDED lon/lat
        self.ind_in = {"y_min": self.ind_in["lat"][0], "y_max": self.ind_in["lat"][-1], "x_min": self.ind_in["lon"][0], "x_max": self.ind_in["lon"][-1]}
        self.ind_out = {"y_min": self.ind_out["lat"][0], "y_max": self.ind_out["lat"][-1], "x_min": self.ind_out["lon"][0], "x_max": self.ind_out["lon"][-1]}
            

        # Optionally set depth levels based on wfiles. 
        self.depth_grid = kwargs.get("depth_grid", None)

        self.mesh_in = Regridder.prepare_grid(mesh_in, self.ind_in, depth_grid=self.depth_grid)
        self.mesh_out = Regridder.prepare_grid(mesh_out, self.ind_out, depth_grid=self.depth_grid)       

        check_boundaries = kwargs.get("check", False)
        if check_boundaries:
            self.check_boundaries(self.mesh_in)
            self.check_boundaries(self.mesh_out)

        if self.check_aggregate: 
            self.check_aggregate()

        # Optionally run regridding in parallel. 
        self.parallel = kwargs.get("parallel", False)

        self.regridder = xe.Regridder(self.mesh_in, self.mesh_out, "conservative", 
                                      ignore_degenerate=True,
                                      parallel=self.parallel)
        
    @classmethod
    def remove_dims(cls, ds:xr.Dataset, remove_dims:list):
        for dim in remove_dims:
            if dim in ds.dims:
                ds = ds.isel(**{dim: 0})
        return ds

    # Not used in regridding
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

    # Not used in regridding   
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
        # Note that the indices "start" at the t-points. Hence we need f-points starting at x_min-1 and y_min-1 to ensure that the 
        # t-points are contained within the f-points. Moreover, we want x_max and y_max to be included, because x_max, y_max
        # correspond to the last INCLUDED element (see constructor) and array slicing is EXLCUSIVE, so we need to select until 
        # x_max+1 and y_max+1.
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

    # @classmethod
    # def check_aggregate(cls, mesh_in, mesh_out, nx, ny):
    #     lon_out = mesh_out.lon.values
    #     lat_out = mesh_out.lat.values
    #     lon_in = mesh_in.lon.values
    #     lat_in = mesh_in.lat.values

    #     if lon_out != lon_in[1::ny, 1::nx]:
    #         raise ValueError("The longitudes of the output mesh do not match the aggregated longitudes of the input mesh.")

    #     if lat_out != lat_in[1::ny, 1::nx]:
    #         raise ValueError("The latitudes of the output mesh do not match the aggregated latitudes of the input mesh.")
        
    def check_aggregate(self):
        check = np.all(self.mesh_in.lon.values[1::3, 1::3] == self.mesh_out.lon.values)
        if not check:
            raise ValueError("The longitudes of the output mesh do not match the aggregated longitudes of the input mesh.")
        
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
    

    def plot_tpoints_grids(self, fig, axs):
        fig, axs = plt.subplots(1, 2, figsize=(15, 12), subplot_kw={'projection': ccrs.LambertConformal(central_longitude=6, central_latitude=69.5)})
        
        area = [-3, 9, 67.5, 71.5] 
        proj = ccrs.PlateCarree() 

        for ax in axs:
            gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.7)
            gl.right_labels = False
            gl.top_labels = False

            ax.plot([area[0], area[1], area[1], area[0], area[0]], [area[2], area[2], area[3], area[3], area[2]], 'r-', transform=proj)

        axs[0].set_title("Fine Mesh")
        axs[0].plot(self.mesh_in['lon'], self.mesh_in['lat'], 'k.', markersize=0.5, transform=proj)
        axs[1].set_title("Coarse Mesh")
        axs[1].plot(self.mesh_out['lon'], self.mesh_out['lat'], 'k.', markersize=0.5, transform=proj)

        fig.tight_layout()

        return fig, axs

    def plot_corner(self, ax, mesh, x_start, x_stop, y_start, y_stop, label, color, proj=ccrs.PlateCarree()):
        ## Get coordinates t-points
        if x_stop == x_start: 
            if y_stop == y_start:
                lon, lat = mesh.isel(x=x_start, y=y_start).lon.values, mesh.isel(x=x_start, y=y_start).lat.values
            else:
                lon, lat = mesh.isel(x=x_start, y=slice(y_start, y_stop)).lon.values, mesh.isel(x=x_start, y=slice(y_start, y_stop)).lat.values
        else:
            if y_stop == y_start:
                lon, lat = mesh.isel(x=slice(x_start, x_stop), y=y_start).lon.values, mesh.isel(x=slice(x_start, x_stop), y=y_start).lat.values
            else:
                lon, lat = mesh.isel(x=slice(x_start, x_stop), y=slice(y_start, y_stop)).lon.values, mesh.isel(x=slice(x_start, x_stop), y=slice(y_start, y_stop)).lat.values
        
        ## Get coordinates f-points
        # Note that in the construction of the grids, the indices of the f-points are shifted such that -1 now corresponds to 0.  
        lon_b, lat_b = mesh.isel(x_b=slice(x_start, x_stop+1), y_b=slice(y_start, y_stop+1)).lon_b.values, mesh.isel(x_b=slice(x_start, x_stop+1), y_b=slice(y_start, y_stop+1)).lat_b.values

        ## Plot cell centers (t-points)
        ax.scatter(lon, lat, color=color, marker="x", transform=proj, label=label)
        Ny, Nx = lon.shape
        
        for i in range(Nx):
            for j in range(Ny):
                ax.text(lon[j,i], lat[j, i], f"({j+y_start},{i+x_start})", fontsize=8, color =color, transform=proj)

        ## Plot cell boundaries
        Ny, Nx = lon_b.shape
        print(Nx, Ny)
        for i in range(Nx):
            for j in range(Ny):
                if i < Nx-1:
                    ax.plot([lon_b[j, i], lon_b[j, i+1]], [lat_b[j, i], lat_b[j, i+1]], color=color, linestyle="--", linewidth=0.7, transform=proj)
                if j < Ny-1:
                    ax.plot([lon_b[j, i], lon_b[j+1, i]], [lat_b[j, i], lat_b[j+1, i]], color=color, linestyle="--", linewidth=0.7, transform=proj)

        return ax
    
    def plot_lower_left_and_upper_right_corners(self):
        proj = ccrs.PlateCarree() 
        fig, axs = plt.subplots(1, 2, figsize=(15, 12), subplot_kw={'projection':proj})

        for ax in axs:
            gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.7)
            gl.right_labels = False
            gl.top_labels = False

        # Plot lower left corner
        self.plot_corner(axs[0], self.mesh_in, x_start=0, x_stop=3, y_start=0, y_stop=3, label='Fine Mesh', color='b')
        self.plot_corner(axs[0], self.mesh_out, x_start=0, x_stop=3,y_start=0, y_stop=3, label='Coarse Mesh', color='r') # First 4 cells coarse grid

        # Upper right corner
        Nx = self.mesh_in.sizes["x"]
        Ny = self.mesh_in.sizes["y"]
        self.plot_corner(axs[1], self.mesh_in, x_start=Nx-3, x_stop=Nx, y_start=Ny-3, y_stop=Ny, label='Fine Mesh', color='b')
        Nx = self.mesh_out.sizes["x"]
        Ny = self.mesh_out.sizes["y"]
        self.plot_corner(axs[1], self.mesh_out, x_start=Nx-3, x_stop=Nx, y_start=Ny-3, y_stop=Ny, label='Coarse Mesh', color='r')

        axs[1].legend(loc='upper right')
        plt.tight_layout()

        return fig, axs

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
    def __init__(self, dir_phys, dir_bgc, date_start, dt_sim, parallel=True):
        self.dir_phys = dir_phys
        self.dir_bgc = dir_bgc
        self.date_start = date_start
        self.date_stop = date_start + dt_sim

        self.parallel = parallel # Whether to use parallel processing when opening multiple files with xarray.

        self.day = pd.Timedelta(days=1)

        self.bgc_files = self.select_files(self.dir_bgc, "biomer4v2r1-weekly_chl", self.date_start, self.date_stop)
        start_phys = self.bgc_files.index[0] - 3*self.day
        stop_phys = self.bgc_files.index[-1] + 3*self.day
        self.T_files = self.select_files(self.dir_phys, "psy4v3r1-daily_T", start_phys, stop_phys, dt_margin=0)
        self.S_files = self.select_files(self.dir_phys, "psy4v3r1-daily_S", start_phys, stop_phys, dt_margin=0)

    # Fieldset creation helper functions
    def select_files(self, dirread:str, string_:str, date_start:date, date_stop:date, dt_margin=8):

        time_start = pd.Timestamp(date_start - timedelta(days=dt_margin))
        time_end = pd.Timestamp(date_stop + timedelta(days=dt_margin))

        files = os.listdir(dirread)
        selected_files = []
        dates = []
        for file in files:
            match_ = re.search(rf'{string_}_(\d{{4}}-\d{{2}}-\d{{2}})\.nc', file)
            if match_:
                str_date = match_.group(1)
                date = pd.Timestamp(str_date)
                if (date >= time_start) and (date <= time_end):
                    selected_files.append(file)
                    dates.append(date)

        files_and_dates = pd.Series(data=np.array(selected_files, dtype=str), index=pd.to_datetime(dates))
        files_and_dates = files_and_dates.sort_index()
                    
        return files_and_dates
    
    def get_bgc_files(self):
        return self.bgc_files
    
    def get_bgc_dates(self):
        return self.bgc_files.index.values # this is a numpy array of type datetime64[ns]
    
    def get_phys_files(self):
        return self.T_files, self.S_files
    
    def get_phys_dates(self):
        return self.T_files.index.values # this is a numpy array of type datetime64[ns]

    # Method to load the physical data files corresponding to a particular BGC date.
    def load_files(self, bgc_date:pd.Timestamp):
        def preprocess(ds):
            # DELETE: For testing purposes, we select only a small area
            #------------------------
            # ds = select_area_fields(ds, [0, 3, 69, 70])
            #------------------------
            return ds.expand_dims({'time': [ds.time_counter.values]})

        start = bgc_date - 3*self.day
        stop = bgc_date + 3*self.day
        date_range = pd.date_range(start=start, end=stop, freq=self.day)

        T_files = self.T_files.loc[date_range].to_list()
        S_files = self.S_files.loc[date_range].to_list()

        ds = xr.open_mfdataset([f"{self.dir_phys}{file}" for file in T_files], preprocess=preprocess, parallel=self.parallel)
        ds_S = xr.open_mfdataset([f"{self.dir_phys}{file}" for file in S_files], preprocess=preprocess, parallel=self.parallel)

        ds["vosaline"] = ds_S['vosaline']
        return ds
    
    def aggregate(self, ds, bgc_date:pd.Timestamp):
        ds = ds.mean(dim='time')
        return ds.assign_coords(time_counter=bgc_date)
    
    def load_and_aggregate(self, bgc_date:pd.Timestamp):
        ds = self.load_files(bgc_date)
        ds = self.aggregate(ds, bgc_date)
        return ds
    
    def test_time_aggregate(self, var_name:str, ind_x:int, ind_y:int, ind_depth:int, output_folder:str):
        values_agg = np.zeros(len(self.bgc_files))
        values_original = np.zeros(len(self.T_files))

        for i, date in enumerate(self.get_bgc_dates()):
            ds = self.load_files(date)
            ds_agg = self.aggregate(ds, date)
            # Store aggregated values
            values_agg[i] = ds_agg[var_name].isel(x=ind_x, y=ind_y, deptht=ind_depth).values
            values_original[i] = ds[var_name].isel(x=ind_x, y=ind_y, deptht=ind_depth).values

        df_agg = pd.DataFrame({"time": self.get_bgc_dates(), "value": values_agg})
        df_original = pd.DataFrame({"time": self.get_phys_dates(), "value": values_original})

        df_agg.to_csv(f"{output_folder}test_time_aggregated_values.csv", index=False)
        df_original.to_csv(f"{output_folder}test_original_values.csv", index=False)
    
    # def plot_time_aggregate(self, ax, var_name, ind_x, ind_y, ind_depth):
    #     values_agg = []
    #     values_phys = []

    #     for i, date in enumerate(self.bgc_dates):
    #         ds = self.load_files(date)
    #         ds_agg = ds.mean(dim='time')

    #         values_agg.append(ds_agg[var_name].isel(x=ind_x, y=ind_y, deptht=ind_depth).values)
    #         values_phys.append(ds[var_name].isel(x=ind_x, y=ind_y, deptht=ind_depth).values)

    #     values_agg = np.concatenate(values_agg) if type(values_agg[0]) == np.ndarray else np.array(values_agg)
    #     values_phys = np.concatenate(values_phys) 

    #     ax.scatter(self.bgc_dates, values_agg, label="Time-aggregated")
    #     ax.scatter(self.phys_dates, values_phys, label="Original")

    #     ax.set_xlabel("Time")
    #     ax.set_ylabel(var_name)
    #     ax.tick_params(axis='x', rotation=45)
    #     ax.legend()

    # # Method to give time aggregated physical data sets the same dimensions, coordinates and variables as the BGC data sets. 
    # def post_process(self, ds, date_start, date_end):
    #     ds = ds.expand_dims({'time': [date_start]})

    def check_aggregate(self, data):
        check = data.time == self.bgc_dates
        if check.all():
            print("Dates in aggregated data set match BGC dates.")
        else:
            raise ValueError("Dates in aggregated data set do not match BGC dates.")


#----------------------------------------------------------------------------------------------------------------------
## Test spatial regridding 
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

# ocean_mesh = xr.open_dataset("/storage/shared/oceanparcels/input_data/MOi/domain_ORCA0083-N006/PSY4V3R1_mesh_hgr.nc")
# bgc_mesh = xr.open_dataset("/storage/shared/oceanparcels/input_data/MOi/domain_ORCA025-N006/mesh_hgr_PSY4V3_deg.nc")
# phys_data = xr.open_dataset("/storage/shared/oceanparcels/input_data/MOi/GLO12/psy4v3r1-daily_T_2020-07-04.nc")


## Test based on index selection
## Original indices used by Michael
# bgc_indices = {'lat': range(800,1022),
#                 'lon': range(1000,1350)}

# phys_indices = {'lat': range(2400, 3059),
#                 'lon': range(3000, 4000)}

## Adjusted indices to get more overlap between grids
# bgc_indices = {'lat': range(800,1021),
#                 'lon': range(1000,1334)}

# phys_indices = {'lat': range(2396, 3059),
#                 'lon': range(2997, 3999)}

# rgdr = Regridder(ocean_mesh, bgc_mesh, depth_grid = phys_data.deptht, indices_in=phys_indices, indices_out=bgc_indices,  remove_dims=["t", "z"], check_boundaries=True, check_aggregate=True)
# fig, axs = rgdr.plot_lower_left_and_upper_right_corners() 
# fig.savefig("/nethome/6281281/Thesis/DataExploration/Source/regrid_corners.png")
# data_regridded = rgdr.regrid(phys_data, "votemper", check_lon_lat=True)


#----------------------------------------------------------------------------------------------------------------------
## Test temporal aggregation
# phys_folder = '/storage/shared/oceanparcels/input_data/MOi/GLO12/'
# bgc_folder = '/storage/shared/oceanparcels/input_data/MOi/biomer4v2r1/'
# output_folder = "/nethome/6281281/Thesis/Data/"

# date_start = date(2020, 1, 1)
# sim_time = timedelta(days=1)

## Test for one date
#ta = TemporalAggregator(phys_folder, bgc_folder, date_start, sim_time, parallel=False)

# dates_bgc = ta.get_bgc_dates()
# date_ = dates_bgc[0]
# ds = ta.aggregate(date_)
# print(ds)
#ds["votemper"].to_netcdf(f"{output_folder}test_time_agg.nc")

## Test for full range of dates
# ta = TemporalAggregator(phys_folder, bgc_folder, date_start, sim_time, parallel=True)

# dates_bgc = ta.get_bgc_dates()
# for date_ in dates_bgc:
#     ds = ta.aggregate(date_)
#     #print(ds)
#     ds["votemper"].to_netcdf(f"{output_folder}test_T_{pd.to_datetime(date_).strftime('%Y-%m-%d')}.nc")

# ta.test_time_aggregate("votemper", 10, 10, 10, output_folder)