import xarray as xr
import xesmf as xe
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import sys
sys.path.insert(1, '/nethome/6281281/Thesis/')

#from functions import load_field_data

class Regridder:
    def __init__(self, mesh_in, mesh_out, **kwargs):
        self.bounds = kwargs.get("bounds", None)

        # Get start and end indices of the center points (t-points) for the input and output meshes
        self.ind_in = Regridder.get_area_indices(mesh_in, "glamt", "gphit", self.bounds)
        self.ind_out = Regridder.get_area_indices(mesh_out, "glamt", "gphit", self.bounds)

        self.mesh_in = Regridder.prepare(mesh_in, self.ind_in)
        self.mesh_out = Regridder.prepare(mesh_out, self.ind_out)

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
        
    # @classmethod
    # def select_area(cls, data:xr.Dataset, indices:dict):
    #     y_min, y_max, x_min, x_max = indices["y_min"], indices["y_max"], indices["x_min"], indices["x_max"]
    #     return data.isel(y=slice(y_min, y_max+1), x=slice(x_min, x_max+1))

    # Method to check whether the t-points (grid centers) are contained within the area defined by the
    # f-points (grid corners).    
    @classmethod
    def check_boundaries(cls, mesh:xr.Dataset):
        if np.any(mesh.lon[:, 0].values < mesh.lon_b[:, 0].values):
            raise ValueError("Some t-points on the West side of the domain have a lower longitude than the corresponding f-points.")
        if np.any(mesh.lon[:, -1].values > mesh.lon_b[:, -1].values):
            raise ValueError("Some t-points on the East side of the domain have a higher longitude than the corresponding f-points.")
        if np.any(mesh.lat[0, :].values < mesh.lat_b[0, :].values):
            raise ValueError("Some t-points on the South side of the domain have a lower latitude than the corresponding f-points.")
        if np.any(mesh.lat[-1, :].values > mesh.lat_b[-1, :].values):
            raise ValueError("Some t-points on the North side of the domain have a higher latitude than the corresponding f-points.")
    
    @classmethod
    def prepare(cls, ds, indices, variable_name=None):
        coords = dict(
                        lon_b=(["y_b", "x_b"], ds.glamf.values[indices["y_min"]-1:indices["y_max"]+1, indices["x_min"]-1:indices["x_max"]+1]),
                        lat_b=(["y_b", "x_b"], ds.gphif.values[indices["y_min"]-1:indices["y_max"]+1, indices["x_min"]-1:indices["x_max"]+1]),
                        lon=(["y", "x"], ds.glamt.values[indices["y_min"]:indices["y_max"]+1, indices["x_min"]:indices["x_max"]+1]),
                        lat=(["y", "x"], ds.gphit.values[indices["y_min"]:indices["y_max"]+1, indices["x_min"]:indices["x_max"]+1]),
                    )
        
        if variable_name is None:
            data_vars = None
        else:
            data_vars = dict(data=(['y', 'x'], ds[variable_name].values[indices["y_min"]:indices["y_max"]+1, indices["x_min"]:indices["x_max"]+1]))

        return xr.Dataset(coords=coords, data_vars=data_vars)

    @classmethod
    def check_aggregate(cls, mesh_in, mesh_out, nx, ny):
        lon_out = mesh_out.lon.values
        lat_out = mesh_out.lat.values
        lon_in = mesh_in.lon.values
        lat_in = mesh_in.lat.values

        if lon_out != lon_in[1::ny, 1::nx].values:
            raise ValueError("The longitudes of the output mesh do not match the aggregated longitudes of the input mesh.")

        if lat_out != lat_in[1::ny, 1::nx].values:
            raise ValueError("The latitudes of the output mesh do not match the aggregated latitudes of the input mesh.")
        
    def regrid(self, data, variable_name, **kwargs):
        data_ = Regridder.prepare(data, self.ind_in, variable_name)

        check_lon_lat = kwargs.get("check_lon_lat", False)
        if check_lon_lat:
            if not np.array_equal(self.mesh_in.lon.values, data.nav_lon.values):
                raise ValueError("The longitude coordinates of the input and output meshes do not match.")
            if not np.array_equal(self.mesh_in.lat.values, data.nav_lat.values):
                raise ValueError("The latitude coordinates of the input and output meshes do not match.")

        data_regridded = self.regridder(data_)
        data_regridded = data_regridded.rename({"lon": "nav_lon", "lat": "nav_lat"})


    # @classmethod
    # def select_area(cls, data:xr.Dataset, x_coord:str, y_coord:str, bounds:list | tuple):
    #     lon_min, lon_max, lat_min, lat_max = bounds
    #     mask_lat = (data[y_coord] >= lat_min) & (data[y_coord] <= lat_max)
    #     mask_lon = (data[x_coord] >= lon_min) & (data[x_coord] <= lon_max)
    #     mask = mask_lat & mask_lon

    #     # Only select indices where mask is True
    #     y_idx, x_idx = np.where(mask)
    #     if len(y_idx) == 0 or len(x_idx) == 0:
    #         raise ValueError("No grid points found within the specified bounds.")

    #     y_min, y_max = y_idx.min(), y_idx.max()
    #     x_min, x_max = x_idx.min(), x_idx.max()

    #     # Select the rectangular region covering all True mask points
    #     return data.isel(y=slice(y_min, y_max+1), x=slice(x_min, x_max+1))
    


ocean_mesh = xr.open_dataset("/storage/shared/oceanparcels/input_data/MOi/domain_ORCA0083-N006/PSY4V3R1_mesh_hgr.nc")
bgc_mesh = xr.open_dataset("/storage/shared/oceanparcels/input_data/MOi/domain_ORCA025-N006/mesh_hgr_PSY4V3_deg.nc")
phys_data = xr.open_dataset("/storage/shared/oceanparcels/input_data/MOi/GLO12/psy4v3r1-daily_T_2020-07-04.nc")

def regrid(mesh_in, mesh_out, data, var):
    def get_mesh_coords(mesh):
        coords = dict(
                lon=(["y", "x"], mesh.glamf.values[:-1, :-1]),
                lat=(["y", "x"], mesh.gphif.values[:-1, :-1]),
                lon_b=(["y_b", "x_b"], mesh.glamt.values),
                lat_b=(["y_b", "x_b"], mesh.gphit.values),
                )
        return coords
    
    print(mesh_in["glamf"])

    coords_in = get_mesh_coords(mesh_in)
    coords_out = get_mesh_coords(mesh_out)

    print(coords_in["lon"])


    mesh_in_ = xr.Dataset(coords = coords_in)
    mesh_out_ = xr.Dataset(coords = coords_out)
    data_in = xr.Dataset(data_vars = dict(data=(['y', 'x'], data[var].values[:-1, :-1])), coords=coords_in)
    #print(data[var].values[:-1, :-1])

    print(mesh_in_["lon"])
    print(mesh_out_["lon"])
    print(data_in["lon"])

    regridder = xe.Regridder(mesh_in_, mesh_out_, "conservative", ignore_degenerate=True)
        
    data_regridded = regridder(data_in)

    data_regridded = data_regridded.rename({"lon": "nav_lon", "lat": "nav_lat"})

    print(data_regridded["nav_lon"])

    #data_regridded = data_regridded.assign_coords

    return data_regridded

def plot_field(ax, ds, var_name):
    lon = ds['nav_lon'].values
    lat = ds['nav_lat'].values

    var_values = ds[var_name].values
    mesh = ax.pcolormesh(lon, lat, var_values)

    return mesh

def select_area_grids(mesh, bounds):
    lon_min, lon_max, lat_min, lat_max = bounds
    mask_lat = (mesh.gphit >= lat_min) & (mesh.gphit <= lat_max)
    mask_lon = (mesh.glamt >= lon_min) & (mesh.glamt <= lon_max)
    mask = mask_lat & mask_lon

    # Only select indices where mask is True
    y_idx, x_idx = np.where(mask)
    if len(y_idx) == 0 or len(x_idx) == 0:
        raise ValueError("No grid points found within the specified bounds.")

    y_min, y_max = y_idx.min(), y_idx.max()
    x_min, x_max = x_idx.min(), x_idx.max()

    # Select the rectangular region covering all True mask points
    return mesh.isel(y=slice(y_min, y_max+1), x=slice(x_min, x_max+1))

def select_area_fields(mesh, bounds):
    lon_min, lon_max, lat_min, lat_max = bounds
    mask_lat = (mesh.nav_lat >= lat_min) & (mesh.nav_lat <= lat_max)
    mask_lon = (mesh.nav_lon >= lon_min) & (mesh.nav_lon <= lon_max)
    mask = mask_lat & mask_lon

    # Only select indices where mask is True
    y_idx, x_idx = np.where(mask)
    if len(y_idx) == 0 or len(x_idx) == 0:
        raise ValueError("No grid points found within the specified bounds.")

    y_min, y_max = y_idx.min(), y_idx.max()
    x_min, x_max = x_idx.min(), x_idx.max()

    # Select the rectangular region covering all True mask points
    return mesh.isel(y=slice(y_min, y_max+1), x=slice(x_min, x_max+1))

# Testing: make input grids and data smaller
bounds = [-3, 9, 67.5, 71.5]
ocean_mesh = select_area_grids(ocean_mesh.isel(z=0, t=0), bounds)
bgc_mesh = select_area_grids(bgc_mesh, bounds)
phys_data = select_area_fields(phys_data, bounds)

# print(ocean_mesh.glamf.values)
# print(ocean_mesh.gphif.values)

# Plot data before regridding 
fig, axes = plt.subplots(1, 1, figsize=(12, 6))
plot_field(axes, phys_data.isel(deptht=0), "votemper")
axes.set_title('Original Data (Ocean Mesh)')
fig.tight_layout()
fig.savefig("/nethome/6281281/Thesis/DataExploration/Source/regrid_input.png")

# Plot grid points
fig, axes = plt.subplots(1, 2, figsize=(12, 6))
axes[0].scatter(ocean_mesh.glamf.values.flatten(), ocean_mesh.gphif.values.flatten(), s=1, color='blue', label='Ocean Mesh')
axes[1].scatter(bgc_mesh.glamf.values.flatten(), bgc_mesh.gphif.values.flatten(), s=1, color='blue', label='BGC Mesh')
fig.savefig("/nethome/6281281/Thesis/DataExploration/Source/regrid_grids.png")

#print(phys_data["votemper"].values)

# print(ocean_mesh["nav_lon"].min().values)
# print(ocean_mesh["nav_lon"].max().values)
# print(ocean_mesh["nav_lon"].values)
#print(select_area_grids(ocean_mesh.isel(t=0), bounds)["glamf"].values)

phys_data_regrid = regrid(ocean_mesh, bgc_mesh, phys_data.isel(deptht=0), "votemper")

#print(phys_data_regrid["data"].values)

## Plot to check if regridding worked


fig, axes = plt.subplots(1, 2, figsize=(12, 6))
plot_field(axes[0], phys_data.isel(deptht=0), "votemper")
axes[0].set_title('Original Data (Ocean Mesh)')
plot_field(axes[1], phys_data_regrid, "data")
axes[1].set_title('Regridded Data (BGC Mesh)')
fig.tight_layout()
fig.savefig("/nethome/6281281/Thesis/DataExploration/Source/regrid_test.png")