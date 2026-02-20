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

        mesh_in = Regridder.remove_time_dim(mesh_in)
        mesh_out = Regridder.remove_time_dim(mesh_out)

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
    def remove_time_dim(cls, ds:xr.Dataset):
        if "t" in ds.dims:
            return ds.isel(t=0)
        else:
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
        
    # @classmethod
    # def select_area(cls, data:xr.Dataset, indices:dict):
    #     y_min, y_max, x_min, x_max = indices["y_min"], indices["y_max"], indices["x_min"], indices["x_max"]
    #     return data.isel(y=slice(y_min, y_max+1), x=slice(x_min, x_max+1))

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

        #ds_ = xr.Dataset(coords=coords, data_vars=data_vars)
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
        data_ = Regridder.prepare(data, self.ind_in, variable_name)

        check_lon_lat = kwargs.get("check_lon_lat", False)
        if check_lon_lat:
            if not np.array_equal(self.mesh_in.lon.values, data.nav_lon.values):
                raise ValueError("The longitude coordinates of the input and output meshes do not match.")
            if not np.array_equal(self.mesh_in.lat.values, data.nav_lat.values):
                raise ValueError("The latitude coordinates of the input and output meshes do not match.")

        data_regridded = self.regridder(data_)
        data_regridded = data_regridded.rename({"lon": "nav_lon", "lat": "nav_lat"})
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

        # if ind.shape[0] > 1:
        #     y = ind[0, 0]
        #     x = ind[0, 1]
        # elif ind.shape[0] == 1:
        #     y = ind[0, 0]
        #     x = ind[0, 1]
        # else:
        #     x, y = None, None

        # return x, y

def plot_field(ax, ds, var_name):
    lon = ds['nav_lon'].values
    lat = ds['nav_lat'].values

    var_values = ds[var_name].values
    mesh = ax.pcolormesh(lon, lat, var_values)

    return mesh

ocean_mesh = xr.open_dataset("/storage/shared/oceanparcels/input_data/MOi/domain_ORCA0083-N006/PSY4V3R1_mesh_hgr.nc")
bgc_mesh = xr.open_dataset("/storage/shared/oceanparcels/input_data/MOi/domain_ORCA025-N006/mesh_hgr_PSY4V3_deg.nc")
phys_data = xr.open_dataset("/storage/shared/oceanparcels/input_data/MOi/GLO12/psy4v3r1-daily_T_2020-07-04.nc")

# Testing: make input grids and data smaller
bounds = [-3, 9, 67.5, 71.5]




#rgdr = Regridder(ocean_mesh.isel(z=0), bgc_mesh, bounds=bounds, check=True, nx=3, ny=3)

#----------------------------------------------------------------------------------------------------------------------
## Find out relation between indices ocean and bgc meshes

mesh_in = ocean_mesh.isel(z= 0, t=0)
mesh_out = bgc_mesh

y_out = np.arange(848, 884, 1, dtype=int)
x_out = np.arange(1105, 1145, 10, dtype=int)

fig, ax = plt.subplots(figsize=(12, 6))

glamt_out = mesh_out.glamt.values
gphit_out = mesh_out.gphit.values

glamt_in = mesh_in.glamt.values
gphit_in = mesh_in.gphit.values

## Relation x_in(x_out)
# for y in y_out:
#     x_in_val = []
#     x_out_val = []
#     for x in x_out:
#         lon, lat = glamt_out[y, x], gphit_out[y, x]

#         mask = (glamt_in == lon) & (gphit_in == lat)
#         ind = np.argwhere(mask)
        
#         if (ind.size != 0):
#             y_in = ind[0, 0]
#             x_in = ind[0, 1]
#         else:
#             y_in = None
#             x_in = None

#         if (x_in is not None) and (y_in is not None):
#             x_in_val.append(x_in)
#             x_out_val.append(x)

#     x_in_val = np.array(x_in_val)
#     x_out_val = np.array(x_out_val)

#     if x_in_val.size > 0:
#         ax.scatter(x_out_val, x_in_val, label="$j_{out} =$" + f"{y}")

# ax.plot(x_out_val, 2*x_out_val + (x_out_val-2), label="$j_{in} = 2*j_{out} + (j_{out}-2)$", linestyle='--', color='red')
# ax.set_xlabel("$i_{out}$")
# ax.set_ylabel("$i_{in}$")        

# ax.legend()

# fig.savefig("/nethome/6281281/Thesis/DataExploration/Source/regrid_relation_x_in_vs_x_out.png")

## Relation y_in(y_out)
for x in x_out:
    y_in_val = []
    y_out_val = []
    for y in y_out:
        lon, lat = glamt_out[y, x], gphit_out[y, x]

        mask = (glamt_in == lon) & (gphit_in == lat)
        ind = np.argwhere(mask)
        
        if (ind.size != 0):
            y_in = ind[0, 0]
            x_in = ind[0, 1]
        else:
            y_in = None
            x_in = None

        if (x_in is not None) and (y_in is not None):
            y_in_val.append(y_in)
            y_out_val.append(y)

    y_in_val = np.array(y_in_val)
    y_out_val = np.array(y_out_val)

    if y_in_val.size > 0:
        ax.scatter(y_out_val, y_in_val, label="$i_{out} =$" + f"{x}")

ax.plot(y_out_val, 3*y_out_val - 3, label="$j_{in} = 3*j_{out} - 3$", linestyle='--', color='red')
ax.set_xlabel("$y_{out}$")
ax.set_ylabel("$y_{in}$")        

ax.legend()

fig.savefig("/nethome/6281281/Thesis/DataExploration/Source/regrid_relation_y_in_vs_y_out.png")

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


