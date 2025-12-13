import numpy as np
import xarray as xr
import os
import dask.dataframe as da
#from dask_ml.preprocessing import StandardScaler


# ratios refers to train/test/validation ratios
def train_test_split(df, var_list, ratios:list):
    # indices_in_peri = df.index[df['inside_eddy'] == 1].compute()
    # indices_in_core = df.index[df['inside_eddy'] == 2].compute()

    #mask_in_peri = df['inside_eddy'] == 1
    #mask_in_core = df['inside_eddy'] == 2

    # indices_peri = df.where(df['inside_eddy'] == 1)#.random.permutation()
    # indices_core = df.where(df['inside_eddy'] == 2)#.random.permutation()
    # indices_outside = df.where(df['inside_eddy'] == 0)#.random.permutation()

    # n_peri = len(indices_peri)
    # n_core = len(indices_core)

    # n_min = min(n_peri, n_core)

    # if equal_class:
    #     n_peri = n_core = n_min
    #     indices_peri = indices_peri[:n_min]
    #     indices_core = indices_core[:n_min]
    
    # indices_outside = indices_outside[:n_min]

    # r_train, r_test = ratios
    # n_train = int(n_min * r_train)

    # mask_train = da.concatenate([indices_peri[:n_train], indices_core[:n_train], indices_outside[:n_train]])
    # mask_test = da.concatenate([indices_peri[n_train:], indices_core[n_train:], indices_outside[n_train:]])

    # RETURNS DF OF SAME SHAPE AS ORIGINAL
    df_peri = df.where(df['inside_eddy'] == 1)
    df_core = df.where(df['inside_eddy'] == 2)
    
    n_peri = df_peri.shape[0].compute()
    n_core = df_core.shape[0].compute()
    n_min = min(n_peri, n_core)

    if n_peri == n_min:
        df_core = df_core.sample(n_min)
    elif n_core == n_min:
        df_peri = df_peri.sample(n_min)

    df_out = df.where(df['inside_eddy'] == 0).sample(n_min)

    df_peri_train, df_peri_test = df_peri.random_split(ratios)
    df_core_train, df_core_test = df_core.random_split(ratios)
    df_out_train, df_out_test = df_out.random_split(ratios)
    
    df_train = da.concat([df_peri_train, df_core_train, df_out_train])
    df_test = da.concat([df_peri_test, df_core_test, df_out_test])

    other_var = ['lon', 'lat', 'depth', 'time', 'inside_eddy'] 
    X_train = df_train[var_list + other_var]
    X_test = df_test[var_list + other_var]
    Y_train = df_train['inside_eddy']
    Y_test = df_test['inside_eddy']

    return X_train, X_test, Y_train, Y_test

load_folder = './Data'
xarr = xr.open_mfdataset(os.path.join(load_folder, 'particles_2019-01-01.zarr'))

#variables = ['dudx_linear', 'dvdx_linear', 'dudy_linear','dvdy_linear', 'T', 'S', 'zoo2', 'zoo', 'alk', 'bfe', 'caco3', 'chl', 'dchl', 'dfe', 'dic', 'doc', 'dsi', 'fe', 'goc', 'gsi', 'nchl', 'nfe', 'nh4', 'no3', 'nppv', 'o2', 'par', 'ph', 'phy2', 'phyc', 'phy', 'po4', 'poc', 'sfe']
variables = ['dudx_linear', 'dvdx_linear', 'dudy_linear','dvdy_linear', 'T', 'S']

df = xarr.to_dask_dataframe()

df = df.dropna()

X_train, X_test, Y_train, Y_test = train_test_split(df, variables, (0.75, 0.25))

# scaler = StandardScaler()
# scaler.fit(X_train[variables])
# X_train[variables] = scaler.transform(X_train[variables])
# X_test[variables] = scaler.transform(X_test[variables])

