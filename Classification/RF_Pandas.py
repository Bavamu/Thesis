import numpy as np
import xarray as xr
import pandas as pd
import os
#import dask.dataframe as da
#from dask_ml.preprocessing import StandardScaler

from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix

#from functions import sample_traj

def train_test_split_in_memory(df, var_list, ratios:list):
    def random_split(df, ratios:list):
        shuffled_df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        n = len(shuffled_df)
        train_end = int(ratios[0] * n)
        test_end = train_end + int(ratios[1] * n)

        df_train = shuffled_df.iloc[:train_end]
        df_test = shuffled_df.iloc[train_end:test_end]
        #df_val = shuffled_df.iloc[test_end:]

        return df_train, df_test
    df_peri = df[df['inside_eddy'] == 1]
    df_core = df[df['inside_eddy'] == 2]
    
    n_peri = df_peri.shape[0]
    n_core = df_core.shape[0]
    n_min = min(n_peri, n_core)

    df_out = df[df['inside_eddy'] == 0].sample(n_min)

    if n_peri == n_min:
        df_core = df_core.sample(n = n_min)
    elif n_core == n_min:
        df_peri = df_peri.sample(n = n_min)
    del df 

    df_peri_train, df_peri_test = random_split(df_peri, ratios)
    df_core_train, df_core_test = random_split(df_core, ratios)
    df_out_train, df_out_test = random_split(df_out, ratios)
    del df_peri, df_core, df_out
    
    df_train = pd.concat([df_peri_train, df_core_train, df_out_train])
    df_test = pd.concat([df_peri_test, df_core_test, df_out_test])
    del df_peri_train, df_core_train, df_out_train, df_peri_test, df_core_test, df_out_test

    other_var = ['lon', 'lat', 'z', 'time', 'inside_eddy'] 
    X_train = df_train[var_list + other_var]
    X_test = df_test[var_list + other_var]
    Y_train = df_train['inside_eddy']
    Y_test = df_test['inside_eddy']

    return X_train, X_test, Y_train, Y_test

# # ratios refers to train/test/validation ratios
# def train_test_split(df, var_list, ratios:list):
#     # indices_in_peri = df.index[df['inside_eddy'] == 1].compute()
#     # indices_in_core = df.index[df['inside_eddy'] == 2].compute()

#     #mask_in_peri = df['inside_eddy'] == 1
#     #mask_in_core = df['inside_eddy'] == 2

#     # indices_peri = df.where(df['inside_eddy'] == 1)#.random.permutation()
#     # indices_core = df.where(df['inside_eddy'] == 2)#.random.permutation()
#     # indices_outside = df.where(df['inside_eddy'] == 0)#.random.permutation()

#     # n_peri = len(indices_peri)
#     # n_core = len(indices_core)

#     # n_min = min(n_peri, n_core)

#     # if equal_class:
#     #     n_peri = n_core = n_min
#     #     indices_peri = indices_peri[:n_min]
#     #     indices_core = indices_core[:n_min]
    
#     # indices_outside = indices_outside[:n_min]

#     # r_train, r_test = ratios
#     # n_train = int(n_min * r_train)

#     # mask_train = da.concatenate([indices_peri[:n_train], indices_core[:n_train], indices_outside[:n_train]])
#     # mask_test = da.concatenate([indices_peri[n_train:], indices_core[n_train:], indices_outside[n_train:]])

#     # RETURNS DF OF SAME SHAPE AS ORIGINAL
#     # df_peri = df.where(df['inside_eddy'] == 1)
#     # df_core = df.where(df['inside_eddy'] == 2)

#     df_peri = df[df['inside_eddy'] == 1]
#     df_core = df[df['inside_eddy'] == 2]
    
#     n_peri = df_peri.shape[0].compute()
#     print(n_peri)
#     n_core = df_core.shape[0].compute()
#     print(n_core)
#     n_min = min(n_peri, n_core)

#     df_out = df.where(df['inside_eddy'] == 0).sample(n_min)

#     if n_peri == n_min:
#         df_core = df_core.sample(frac=n_min/n_core)
#     elif n_core == n_min:
#         df_peri = df_peri.sample(frac=n_min/n_peri)

#     del df 

#     df_peri_train, df_peri_test = df_peri.random_split(ratios)
#     df_core_train, df_core_test = df_core.random_split(ratios)
#     df_out_train, df_out_test = df_out.random_split(ratios)
#     del df_peri, df_core, df_out
    
#     df_train = da.concat([df_peri_train, df_core_train, df_out_train])
#     df_test = da.concat([df_peri_test, df_core_test, df_out_test])
#     del df_peri_train, df_core_train, df_out_train, df_peri_test, df_core_test, df_out_test

#     other_var = ['lon', 'lat', 'depth', 'time', 'inside_eddy'] 
#     X_train = df_train[var_list + other_var]
#     X_test = df_test[var_list + other_var]
#     Y_train = df_train['inside_eddy']
#     Y_test = df_test['inside_eddy']

#     #return X_train, X_test, Y_train, Y_test
#     return X_train.compute(), X_test.compute(), Y_train.compute(), Y_test.compute()

load_folder = './Data'

#variables = ['dudx_linear', 'dvdx_linear', 'dudy_linear','dvdy_linear', 'T', 'S', 'zoo2', 'zoo', 'alk', 'bfe', 'caco3', 'chl', 'dchl', 'dfe', 'dic', 'doc', 'dsi', 'fe', 'goc', 'gsi', 'nchl', 'nfe', 'nh4', 'no3', 'nppv', 'o2', 'par', 'ph', 'phy2', 'phyc', 'phy', 'po4', 'poc', 'sfe']
variables = ['dudx_linear', 'dvdx_linear', 'dudy_linear','dvdy_linear']

#df = xr.open_mfdataset(os.path.join(load_folder, 'particles_2019-01-01.zarr')).to_dask_dataframe().dropna()
# # For testing, only use a subset of data
# ds = xr.open_mfdataset(os.path.join(load_folder, 'particles_2019-01-01.zarr'))
# ds = sample_traj(ds, 10000)
# df = ds.to_dataframe()
# df.dropna(how='any', inplace=True)
# del ds

df = xr.open_mfdataset(os.path.join(load_folder, 'ds_test_ML.zarr')).to_dataframe()
df.dropna(how='any', inplace=True)

#df = df.dropna()

X_train, X_test, Y_train, Y_test = train_test_split_in_memory(df, variables, (0.75, 0.25))
del df 

print(np.any(np.isnan(Y_train)))

# scaler = preprocessing.StandardScaler().fit(X_train[variables])
# scaler.fit(X_train[variables])
# X_train[variables] = scaler.transform(X_train[variables])
# X_test[variables] = scaler.transform(X_test[variables])

pipeline = make_pipeline(
    StandardScaler(),
    RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=8)
)

pipeline.fit(X_train[variables], Y_train)

Y_pred = pipeline.predict(X_test[variables])

#print("Train accuracy:", pipeline.score(X_train[variables], Y_train))
#print("Test accuracy:", pipeline.score(X_test[variables], Y_test))
confusion_matrix = confusion_matrix(Y_test, Y_pred)
print("Confusion Matrix:\n", confusion_matrix)