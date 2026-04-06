import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import matplotlib.colors
import xarray as xr
import sys

from sklearn.cluster import KMeans

from scipy.spatial.distance import pdist, squareform

sys.path.insert(1, '/nethome/6281281/Thesis/')
from functions import load_prep_traj_dataset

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



# Method to plot clusters 
# lon, lat should be 1D arrays (N,)
def plot_clusters(ax, lon, lat, labels, size = 4, cmap=None,
                                         cbar=False, cbartitle="", alpha=0.6, vmax=None):
    bounds = np.arange(-.5,np.max(labels)+1.5,1)
    norm = matplotlib.colors.BoundaryNorm(bounds, len(bounds))

    if cmap == None: p = ax.scatter(lon, lat, s=size, c=labels, alpha=alpha)   
    else:  p = ax.scatter(lon, lat, s=size, c=labels, cmap = cmap, norm=norm, 
                            alpha=alpha, vmax=vmax)   

    if cbar: 
        cbar = plt.colorbar(p, shrink=.8, aspect=10, orientation='horizontal', extend='max')
        cbar.set_label(cbartitle)



## Test: 
### Settings
test = True

## Dataset 
regridded = True
date = "2020-01-01"

#variables = ['conservative_temperature', 'absolute_salinity', 'zoo_meso', 'zoo_micro', 'alka', 'Fe_big', 'CaCO3', 'CHL', 'dia_chl', 'dia_Fe','DIC', 'DOC', 'dia_Si', 'Fe', 'GOC', 'GSI', 'CHL_nano', 'nanophyto_Fe', 'NH4', 'NO3', 'PP', 'O2', 'PAR', 'PH', 'dia', 'phyto', 'nanophyto', 'PO4', 'POC', 'Fe_small']

variables = ['conservative_temperature', 'absolute_salinity', 'zoo_meso']

#--------------------------------------------------------------------------------------
## Get autocorrelation times
# Open dataset 
ds = load_prep_traj_dataset(regrid=regridded, date=date) 

if test:
    ds = ds.isel(trajectory=slice(0, 10000)) # Use only first 10 trajectories for testing

eig, X = embedder.MDS(ds, ["lon", "lat", "z"], M=2)
labels = KMeans_cluster(X, n_clusters=3)

obs = 0 # index of time step to plot
fig, ax = plt.subplots(figsize=(10, 6))
plot_clusters(ax, ds.lon.values[:, obs], ds.lat.values[:, obs], labels=labels, cmap = "tab20")
fig.savefig('/nethome/6281281/Thesis/clusters_test.png', dpi=300)