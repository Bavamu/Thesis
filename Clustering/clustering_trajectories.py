import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import matplotlib.colors
import xarray as xr
import sys
import os

from sklearn.cluster import KMeans, OPTICS, cluster_optics_xi, cluster_optics_dbscan

from scipy.spatial.distance import pdist, squareform

sys.path.insert(1, '/nethome/6281281/Thesis/')
from functions import load_prep_traj_dataset
from math import radians

np.random.seed(42)

#%%
# Function to z-scale all variables in an xarray dataset.
def z_scale_xarr(xarr):
    xarr_scaled = (xarr - xarr.mean()) / xarr.std()
    return xarr_scaled

class embedder: 
    # Method to directly embed trajectories in terms of coordinates.
    # Gives numpy array X of shape (N, 3*T)
    @classmethod
    def direct_spatial(cls, ds:xr.Dataset):
        r0 = 6371.
        a = np.pi/180.
        x = r0 * xr.ufuncs.cos(a * ds.lat) * xr.ufuncs.cos(a * ds.lon)
        y = r0 * xr.ufuncs.cos(a * ds.lat) * xr.ufuncs.sin(a * ds.lon)
        z = ds.z
        return np.hstack([x.values,y.values,z.values])
    
    # Method to directly embed trajectories in terms of variables. 
    # Gives numpy array X of shape (N, D*T)
    @classmethod
    def direct(cls, ds:xr.Dataset, variables:list):
        return np.hstack([ds[v].values for v in variables])

    # Method to compute classical MDS embedding. Returns eigenvalues and embedding coordinates.
    # M specifies the embedding dimension. If M=-1, all positive eigenvalues are kept.
    @classmethod
    def MDS(cls, ds:xr.Dataset, variables:list, M:int=-1):
        if ("lon" in variables) and ("lat" in variables) and ("z" in variables):
            print("Using MDS with spatial coordinates.")
            X = cls.direct_spatial(ds)
        else:
            print("Using MDS with variables: ", variables)
            X = cls.direct(ds, variables)

        print("Computing classical MDS embedding (takes a while!)")
        D = pdist(X, metric='euclidean')
        n = X.shape[0]
        del X
        D2 = squareform(D**2)
        del D
        print("D**2 computed")
        
        H = np.eye(n) - np.ones((n, n))/n
        K = -H.dot(D2).dot(H)/2
        print("K computed")
        del D2
        vals, vecs = np.linalg.eigh(K)
        del K
        print("Done!")
        indices   = np.argsort(vals)[::-1]
        vals = vals[indices]
        vecs = vecs[:,indices]
        indices_relevant, = np.where(vals > 0)
        Xbar  = vecs[:,indices_relevant].dot(np.diag(np.sqrt(vals[indices_relevant])))
        return vals[:M], Xbar[:, :M]

def KMeans_cluster(X, n_clusters):
    kmeans = KMeans(n_clusters=n_clusters, random_state=42).fit(X)
    return kmeans.labels_

def Optics_cluster(X_embedding, MinPts, params):
    optics_clustering = OPTICS(min_samples=MinPts, metric="euclidean").fit(X_embedding)
    reachability = optics_clustering.reachability_
    core_distances = optics_clustering.core_distances_
    ordering = optics_clustering.ordering_
    predecessor = optics_clustering.predecessor_

    if params["mode"]  == "xi":
        # Returns array (n_samples,) with cluster labels. Noise points are labeled -1.
        l, _ = cluster_optics_xi(reachability, predecessor, ordering, MinPts, xi=params["xi"])
    elif params["mode"] == "dbscan":
        # Returns array (n_samples,) with cluster labels. Noise points are labeled -1.
        l = cluster_optics_dbscan(reachability=reachability,
                                    core_distances=core_distances,
                                    ordering=ordering, 
                                    eps=params["eps"])

    l = np.array([li % 20 if li>=0 else li for li in l])
    return optics_clustering, l    
    
def plot_reachability(ax, labels, optics_clustering, params):
    Labels_clusters = np.ma.masked_where(labels <0, labels, copy=True)
    Labels_noise = ["lightgray"] * len(labels)
    Labels_noise =  np.ma.masked_where(labels >= 0, Labels_noise, copy=True)

    reachability = optics_clustering.reachability_
    ordering = optics_clustering.ordering_

    bounds = np.arange(-.5,np.max(labels)+1.5,1)
    norm = matplotlib.colors.BoundaryNorm(bounds, len(bounds))

    ax.scatter(range(len(reachability)), reachability[ordering], c=Labels_clusters[ordering], 
                        cmap = 'tab20', marker="o", s=.1, norm=norm)
    ax.scatter(range(len(reachability)), reachability[ordering], c=Labels_noise[ordering], 
                    cmap = 'tab20', marker="o", s=.1, norm=norm, alpha=0.5)
    
    if params["mode"]  == "xi":
        par_label, par_value = r"$\xi$", params["xi"]
    elif params["mode"] == "dbscan":
        par_label, par_value = r"$\epsilon$", params["eps"]
        ax.axhline(par_value, color="k")
    
    if par_value % 1000 == 0:
        print_b = str(int(par_value/1000))
        if print_b == "1":
            print_b = ""
        else:
            print_b = print_b + r"$\cdot$"
    else:
        print_b = str(par_value)

    #ax.set_title(params["mode"] + "-clustering, " +  par_label + ' = ' + print_b + r"$10^6$ km", size=10)
    #ax.set_ylabel(r"$r(p_i)\; (10^3$ km)")
    ax.set_title(params["mode"] + "-clustering, " +  par_label + ' = ' + print_b, size=10)
    ax.set_ylabel(r"$r(p_i)$")
    
    ax.set_xlabel(r"$i$")
    ax.tick_params(labelsize=8)


# Method to plot clusters 
# lon, lat should be 1D arrays (N,)
def plot_clusters(ax, lon, lat, labels, size = 4, cmap=None,
                                         cbar=False, cbartitle="", random_shuffle=True, alpha=0.6, vmax=None, **kwargs):
    bounds = np.arange(-.5,np.max(labels)+1.5,1)
    norm = matplotlib.colors.BoundaryNorm(bounds, len(bounds))

    Labels_clusters = np.ma.masked_where(labels <0, labels, copy=True)
    Labels_noise = ["lightgray"] * len(labels)
    Labels_noise =  np.ma.masked_where(labels >= 0, Labels_noise, copy=True)

    np.random.seed(42)
    if random_shuffle:
            indices = np.array(range(len(lon)))
            np.random.shuffle(indices)
            lon = lon[indices]
            lat = lat[indices]
            #labels = labels[indices]
            Labels_clusters = Labels_clusters[indices]
            Labels_noise = Labels_noise[indices]

    ax.scatter(lon, lat, s=size, c=Labels_clusters, cmap="tab20", norm=norm, alpha=alpha) 
    ax.scatter(lon, lat, s=size, c=Labels_noise, alpha=alpha) 
    ax.set_xlabel(r"Longitude [°]")
    ax.set_ylabel(r"Latitude [°]")

    # Bickley jet specific settings
    # r0 = 6371.
    # (minlon_plot, maxlon_plot, minlat_plot, maxlat_plot) = (0., np.pi * r0, -3000, 3000)
    # ax.set_xlim([minlon_plot, maxlon_plot])
    # ax.set_ylim([minlat_plot, maxlat_plot])
    # if cmap == None: p = ax.scatter(lon, lat, s=size, c=labels, alpha=alpha)   
    # else:  p = ax.scatter(lon, lat, s=size, c=labels, cmap = cmap, norm=norm, 
    #                         alpha=alpha, vmax=vmax)   

    # if cbar: 
    #     cbar = plt.colorbar(p, shrink=.8, aspect=10, orientation='horizontal', extend='max')
    #     cbar.set_label(cbartitle)

def plot_MDS_embedding(ax, X_embedding, labels=None, size=0.008):
    if labels is None:
        ax.scatter(X_embedding[:,0]/1E3, X_embedding[:,1]/1E3, c = "lightgrey", 
                    marker="o", s=size)
    else:
        bounds = np.arange(-.5,np.max(labels)+1.5,1)
        norm = matplotlib.colors.BoundaryNorm(bounds, len(bounds))
        Labels_clusters = np.ma.masked_where(labels <0, labels, copy=True)
        Labels_noise = ["lightgray"] * len(labels)
        Labels_noise =  np.ma.masked_where(labels >= 0, Labels_noise, copy=True)
        ax.scatter(X_embedding[:,0]/1E3, X_embedding[:,1]/1E3, 
                   c = Labels_clusters, 
                   marker="o", s=size, cmap = 'tab20', norm=norm)
        
    ax.set_xlabel(r"Dimension 1")
    ax.set_ylabel(r"Dimension 2")
#%%

## Test: 
### Settings
test = False

## Dataset 
regridded = True
date = "2020-01-01"

variables = ['conservative_temperature', 'absolute_salinity', 'zoo_meso', 'zoo_micro', 'alka', 'Fe_big', 'CaCO3', 'CHL', 'dia_chl', 'dia_Fe','DIC', 'DOC', 'dia_Si', 'Fe', 'GOC', 'GSI', 'CHL_nano', 'nanophyto_Fe', 'NH4', 'NO3', 'PP', 'O2', 'PAR', 'PH', 'dia', 'phyto', 'nanophyto', 'PO4', 'POC', 'Fe_small']

#variables = ['conservative_temperature', 'absolute_salinity', 'zoo_meso']

#--------------------------------------------------------------------------------------
## Use data set preprocessed trajectories
# ds = load_prep_traj_dataset(regrid=regridded, date=date) 

## Use data set with randomly sampled trajectories from entire LB
ds = xr.open_dataset('/nethome/6281281/Thesis/Clustering/LB_random.nc')

#--------------------------------------------------------------------------------------
# TEST LB BASED ON VARIABLES

# Z-scale all variables before embedding
ds[variables] = z_scale_xarr(ds[variables])

### Embedding
## Direct embedding
#X = embedder.direct(ds, variables)
## MDS embedding
eig, X = embedder.MDS(ds, variables, M=2)

#%%
## Plot trajectories in embedding space
fig, ax = plt.subplots(figsize=(8, 6))
plot_MDS_embedding(ax, X, size=0.08)
ax.set_xlim(-0.2, 0.2)
ax.set_ylim(-0.15, 0.1)
fig.tight_layout()
fig.savefig('/nethome/6281281/Thesis/Clustering/test_LB_MDS_space_variables.png', dpi=300)

## Clustering
# Kmeans clustering
# labels = KMeans_cluster(X, n_clusters=2)

# fig, ax = plt.subplots(figsize=(8, 6))
# t_index = 15 # index of time step to plot
# plot_clusters(ax, ds.lon.values[:, t_index], ds.lat.values[:, t_index], labels, cmap = "tab20", random_shuffle=False)
# plt.tight_layout()
# ax.set_ylim(-2.3E3, 2.3E3)
# fig.savefig('/nethome/6281281/Thesis/Clustering/Test_myCode_Bickley_MDS_Kmeans.png', dpi=300)

#%%
# OPTICS
optics_par = {"mode": "dbscan", "eps": 6.5} 

optics_clustering, labels = Optics_cluster(X, MinPts=80, params=optics_par)
reachability = optics_clustering.reachability_
ordering = optics_clustering.ordering_

# Simple reachability plot to estimate right value for eps
fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(range(len(reachability)), reachability[ordering], s=0.1)
ax.set_ylim(-0.1, 15)

#%%
fig, axs = plt.subplots(1,2, figsize=(12, 5))
t_index = 15 # index of time step to plot
plot_reachability(axs[0], labels, optics_clustering, optics_par)
plot_clusters(axs[1], ds.lon.values[:, t_index], ds.lat.values[:, t_index], labels, cmap = "tab20", random_shuffle=False)
plt.tight_layout()
axs[0].set_ylim(-0.1, 15)
fig.savefig('/nethome/6281281/Thesis/Clustering/test_LB_OPTICS_DBSCAN_reachability_variables.png', dpi=300)

#--------------------------------------------------------------------------------------
# TEST LB BASED ON COORDINATES

# ## Convert lon, lat to distances to reference point (middle LB)
# lon_ref = 3.0  # Set your reference longitude
# lat_ref = 69.5  # Set your reference latitude

# lon1, lat1 = radians(lon_ref), radians(lat_ref)

# # Distance in x-direction (longitudinal)
# dx = 6371.0E3 * np.cos(lat1) * (np.radians(ds.lon.values) - lon1)

# # Distance in y-direction (latitudinal)
# dy = 6371.0E3 * (np.radians(ds.lat.values) - lat1)

# ds['x'] = xr.DataArray(dx, dims=ds.lon.dims, coords=ds.lon.coords)
# ds['y'] = xr.DataArray(dy, dims=ds.lat.dims, coords=ds.lat.coords)

# ### Embedding
# ## Direct embedding
# #X = embedder.direct(ds, ["x", "y", "z"])
# ## MDS embedding
# eig, X = embedder.MDS(ds, ["x", "y", "z"], M=2)

# ## Plot trajectories in embedding space
# fig, ax = plt.subplots(figsize=(8, 6))
# plot_MDS_embedding(ax, X, size=0.08)
# ax.set_xlim(-6000, 7500)
# ax.set_ylim(-6000, 7000)
# plt.tight_layout()

# ## Clustering
# # Kmeans clustering
# labels = KMeans_cluster(X, n_clusters=2)

# fig, ax = plt.subplots(figsize=(8, 6))
# t_index = 15 # index of time step to plot
# plot_clusters(ax, ds.lon.values[:, t_index], ds.lat.values[:, t_index], labels, cmap = "tab20", random_shuffle=False)
# plt.tight_layout()
# ax.set_ylim(-2.3E3, 2.3E3)
# fig.savefig('/nethome/6281281/Thesis/Clustering/Test_myCode_Bickley_MDS_Kmeans.png', dpi=300)

# # #%%
# # # Test OPTICS
# optics_par = {"mode": "dbscan", "eps": 0.35E6} 

# optics_clustering, labels = Optics_cluster(X, MinPts=80, params=optics_par)
# reachability = optics_clustering.reachability_
# ordering = optics_clustering.ordering_


# fig, axs = plt.subplots(1,2, figsize=(12, 5))
# t_index = 15 # index of time step to plot
# plot_reachability(axs[0], labels, optics_clustering, optics_par)
# plot_clusters(axs[1], ds.lon.values[:, t_index], ds.lat.values[:, t_index], labels, cmap = "tab20", random_shuffle=False)
# plt.tight_layout()
# axs[0].set_ylim(-0.1, 1E6)
# fig.savefig('/nethome/6281281/Thesis/Clustering/test_LB_OPTICS_DBSCAN_reachability_coordinates.png', dpi=300)

#--------------------------------------------------------------------------------------
# ## BICKLEY JET TRAJECTORY TESTS
# ds = xr.open_dataset("/nethome/6281281/Thesis/Clustering/bickley_jet_trajectories_lowres.nc")#.isel(trajectory=slice(0, 10)) # Use only first 10 trajectories for testing

# ### Embedding
# ## Direct embedding
# #X = embedder.direct(ds, ["x", "y", "z"])
# ## MDS embedding
# eig, X = embedder.MDS(ds, ["x", "y", "z"], M=2)

# #%%
# ## Clustering
# # Kmeans clustering
# labels = KMeans_cluster(X, n_clusters=8)

# fig, ax = plt.subplots(figsize=(8, 6))
# t_index = 15 # index of time step to plot
# plot_clusters(ax, ds.lon.values[:, t_index], ds.lat.values[:, t_index], labels, cmap = "tab20", random_shuffle=False)
# plt.tight_layout()
# #ax.set_ylim(-2.3E3, 2.3E3)
# fig.savefig('/nethome/6281281/Thesis/Clustering/Test_myCode_Bickley_MDS_Kmeans.png', dpi=300)



# #%%
# # Test OPTICS
# optics_par = {"mode": "dbscan", "eps": 7000} # Direct embedding

# optics_clustering, labels = Optics_cluster(X, MinPts=80, params=optics_par)

# fig, axs = plt.subplots(1,2, figsize=(12, 5))
# t_index = 15 # index of time step to plot
# plot_reachability(axs[0], labels, optics_clustering, optics_par)
# plot_clusters(axs[1], ds.lon.values[:, t_index], ds.lat.values[:, t_index], labels, cmap = "tab20", random_shuffle=False)
# plt.tight_layout()
# #axs[1].set_ylim(-2.3E3, 2.3E3)
# fig.savefig('/nethome/6281281/Thesis/Clustering/Test_myCode_Bickley_MDS_DBSCAN.png', dpi=300)


# %%
