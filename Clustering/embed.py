'''
In this script we apply a chosen embedding method to the input data set and save the embeddded data to a file. This is done because embedding, especially MDS, takes a lot of time. 
'''

import numpy as np
import xarray as xr
import sys
import os
from math import radians

import torch  # type: ignore[import-not-found]
from torch import nn  # type: ignore[import-not-found]
from torch.utils.data import DataLoader, TensorDataset  # type: ignore[import-not-found]

from scipy.spatial.distance import pdist, squareform

sys.path.insert(1, '/nethome/6281281/Thesis/')
from functions import load_prep_traj_dataset

np.random.seed(42)

# Function to z-scale all variables in an xarray dataset.
def z_scale_xarr(xarr):
    xarr_scaled = (xarr - xarr.mean()) / xarr.std()
    return xarr_scaled

# Function to convert lon, lat to distances to reference point (default is middle LB)
def add_x_y_to_ds(ds, lon_ref=3.0, lat_ref=69.5):
    lon1, lat1 = radians(lon_ref), radians(lat_ref)

    R0 = 6371.E3 # Earth radius in km
    # Distance in x-direction (longitudinal)
    dx = R0 * np.cos(lat1) * (np.radians(ds.lon.values) - lon1)

    # Distance in y-direction (latitudinal)
    dy = R0 * (np.radians(ds.lat.values) - lat1)

    ds['x'] = xr.DataArray(dx, dims=ds.lon.dims, coords=ds.lon.coords)
    ds['y'] = xr.DataArray(dy, dims=ds.lat.dims, coords=ds.lat.coords)
    return ds


class Encoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.hidden_to_latent = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        h_last = h_n[-1]
        z = self.hidden_to_latent(h_last)
        return z
    
    def save(self, path):
        torch.save(self.state_dict(), path)

class Decoder(nn.Module):
    def __init__(self, seq_length, latent_dim, hidden_dim, output_dim):
        super().__init__()
        self.seq_len = seq_length
        self.latent_to_hidden = nn.Linear(latent_dim, hidden_dim)
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        self.hidden_to_output = nn.Linear(hidden_dim, output_dim)


    def forward(self, z):
        decoder_input = self.latent_to_hidden(z).unsqueeze(1).repeat(1, self.seq_len, 1)
        decoded, _ = self.lstm(decoder_input)
        x_hat = self.hidden_to_output(decoded)
        return x_hat

    def save(self, path):
        torch.save(self.state_dict(), path)

class EncoderDecoder(nn.Module):
    def __init__(self, seq_length, input_dim, hidden_dim, latent_dim, num_layers=1):
        super().__init__()
        self.encoder = Encoder(input_dim, hidden_dim, latent_dim)
        self.decoder = Decoder(seq_length, latent_dim, hidden_dim, input_dim)

    def forward(self, x):
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat, z
    
    def save(self, path_encoder, path_decoder):
        self.encoder.save(path_encoder)
        self.decoder.save(path_decoder)

# Class that contains embedding method described in Wichmann (direct, MDS)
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

    # LSTM encoder-decoder sequence autoencoder embedding.
    # Returns latent representation X of shape (N, latent_dim).
    @classmethod
    def lstm_encoder_decoder(
        cls,
        ds: xr.Dataset,
        variables: list,
        latent_dim: int = 2,
        hidden_dim: int = 64,
        num_layers: int = 1,
        epochs: int = 25,
        batch_size: int = 256,
        learning_rate: float = 1e-3,
        device: str = None,
        verbose: bool = True,
        return_model: bool = False,
    ):
        seq = np.stack([ds[v].values for v in variables], axis=-1).astype(np.float32)
        seq = np.nan_to_num(seq, nan=0.0, posinf=0.0, neginf=0.0)

        # NOT NECESSARY, BECAUSE WE ALREADY DO Z-SCALING BEFOREHAND
        # feat_mean = seq.mean(axis=(0, 1), keepdims=True)
        # feat_std = seq.std(axis=(0, 1), keepdims=True)
        # feat_std = np.where(feat_std == 0.0, 1.0, feat_std)
        # seq_norm = (seq - feat_mean) / feat_std

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        n_samples, sequence_length, n_features = seq.shape
        #n_samples, _, n_features = seq_norm.shape

        model = EncoderDecoder(seq_length=sequence_length, input_dim=n_features, hidden_dim=hidden_dim, latent_dim=latent_dim, num_layers=num_layers).to(device)

        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        criterion = nn.MSELoss()

        dataset = TensorDataset(torch.from_numpy(seq))
        # dataset = TensorDataset(torch.from_numpy(seq_norm))
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        model.train()
        for epoch in range(epochs):
            epoch_loss = 0.0
            for (xb,) in loader:
                xb = xb.to(device)
                optimizer.zero_grad()
                x_hat, _ = model(xb)
                loss = criterion(x_hat, xb)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * xb.size(0)

            if verbose and ((epoch + 1) % 5 == 0 or epoch == 0 or epoch + 1 == epochs):
                print(f"Epoch {epoch + 1:03d}/{epochs:03d} | recon loss: {epoch_loss / n_samples:.6f}")

        model.eval()
        with torch.no_grad():
            x_tensor = torch.from_numpy(seq).to(device)
            #x_tensor = torch.from_numpy(seq_norm).to(device)
            _, z = model(x_tensor)
            X = z.cpu().numpy()


        if return_model:
            return X, model
        return X
    
## Settings
dataset = "LB" # "LB" (random trajectories LB), "LB_prep" (Preprocessed trajectory data set) or "Bickley"
# Note: LB_prep will load the trajectory dataset with regridded T and S! 

feature_type = "coordinates" # "variables" or "coordinates"

## Embedding
embedding_method = "mds"  # "direct", "mds" or "lstm"

variables = ['conservative_temperature', 'absolute_salinity', 'zoo_meso', 'zoo_micro', 'alka', 'Fe_big', 'CaCO3', 'CHL', 'dia_chl', 'dia_Fe','DIC', 'DOC', 'dia_Si', 'Fe', 'GOC', 'GSI', 'CHL_nano', 'nanophyto_Fe', 'NH4', 'NO3', 'PP', 'O2', 'PAR', 'PH', 'dia', 'phyto', 'nanophyto', 'PO4', 'POC', 'Fe_small']

#variables = ['conservative_temperature', 'absolute_salinity', 'zoo_meso']

#--------------------------------------------------------------------------------------
## Load dataset.
match dataset:
    case "LB": ds = xr.open_dataset('/nethome/6281281/Thesis/Clustering/LB_random.nc')
    case "LB_prep": ds = load_prep_traj_dataset(regrid=True, date="2020-01-01")
    case "Bickley": ds = xr.open_dataset('/nethome/6281281/Thesis/Clustering/Bickley.nc')
    case _: raise ValueError("dataset must be 'LB', 'LB_prep' or 'Bickley'.")

#ds = ds.isel(trajectory=slice(0, 100)) # Only use first 1000 trajectories for testing (embedding takes a long time!)

#--------------------------------------------------------------------------------------
## Preprocess data before embedding. 
if feature_type == "coordinates": # When using coordinates, convert lon, lat to distances x, y (w.r.t. reference point, which is middle LB) before embedding.
    ds = add_x_y_to_ds(ds)
    input_var = ["x", "y", "z"]
elif feature_type == "variables": # When using BGC, T and S, z-scale variables before embedding. 
    input_var = variables

## Embed trajectories using chosen method.
if embedding_method == "direct":
    X = embedder.direct(ds, input_var) # numpy array X of shape (N, D*T)
elif embedding_method == "mds":
    # Direct embedding
    # X = embedder.direct(ds, input_var)
    # MDS embedding
    eig, X = embedder.MDS(ds, input_var, M=2) # numpy array X of shape (N, M)
elif embedding_method == "lstm":
    X, lstm_model, lstm_info = embedder.lstm_encoder_decoder(
        ds,
        input_var,
        latent_dim=2,
        hidden_dim=64,
        num_layers=1,
        epochs=25,
        batch_size=256,
        learning_rate=1e-3,
        verbose=True,
        return_model=True,
    )
    #print(f"Trained latent_dim: {lstm_info['latent_dim']}")
else:
    raise ValueError("embedding_method must be 'direct', 'mds' or 'lstm'.")

## Save embedded data to file.
#fn = f'/nethome/6281281/Thesis/Clustering/embedded_data/X_test.npy'
fn = f'/nethome/6281281/Thesis/Clustering/embedded_data/X_{dataset}_{feature_type}_{embedding_method}.npy'
np.save(fn, X)