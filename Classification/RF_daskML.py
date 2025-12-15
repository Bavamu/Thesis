import dask_ml.ensemble
import dask_ml.metrics
from dask_ml import preprocessing
from sklearn.ensemble import RandomForestClassifier
# import dask_ml.datasets
import dask.dataframe as dd

import xarray as xr
import os

# Function to randomly sample Nsamples trajectories from data set. 
import numpy as np

# from dask.distributed import Client
# client = Client()  # even local client helps

def sample_traj(xarr, Nsamples):
    # Random sampling of trajectories
    Ntraj = xarr.dims['trajectory']
    indices = np.random.randint(0, Ntraj - 1, Nsamples, dtype=int)
    return xarr.isel(trajectory=indices)

# frac_peri and frac_core are fractions of observations in eddy periphery and core, with respect to all observations (N)
def train_test_split(df, var_list, ratios:list, frac_peri:float, frac_core:float):
    # Use frac_peri and frac_core to balance class representations
    frac_outside = 1.0 - (frac_peri + frac_core) # n_outside / N
    
    # Below we calculate the fractions used to get equal number of samples from each class (approximately)
    if frac_peri < frac_core:
        f_peri = 1.0
        f_core = frac_peri/frac_core
        f_out = frac_peri/frac_outside
    else:
        f_core = 1.0
        f_peri = frac_core/frac_peri
        f_out = frac_core/frac_outside

    # For some reason, not specifying random_state, will result in a different number of 
    # rows for features and labels. 
    df_peri = df[df['inside_eddy'] == 1].sample(frac=f_peri, random_state=42)
    df_core = df[df['inside_eddy'] == 2].sample(frac=f_core, random_state=42)
    df_out = df[df['inside_eddy'] == 0].sample(frac=f_out, random_state=42)
    #del df 

    df_peri_train, df_peri_test = df_peri.random_split(ratios, random_state=42)
    df_core_train, df_core_test = df_core.random_split(ratios, random_state=42)
    df_out_train, df_out_test = df_out.random_split(ratios, random_state=42)
    #del df_peri, df_core, df_out
    # print(df_peri_train.shape[0].compute())
    # print(df_peri_train['inside_eddy'].shape[0].compute())

    
    df_train = dd.concat([df_peri_train, df_core_train, df_out_train])
    df_test = dd.concat([df_peri_test, df_core_test, df_out_test])
    #del df_peri_train, df_core_train, df_out_train, df_peri_test, df_core_test, df_out_test

    # print(df_train.shape[0].compute())
    # print(df_train['inside_eddy'].shape[0].compute())

    other_var = ['lon', 'lat', 'z', 'time', 'inside_eddy'] 
    X_train = df_train[var_list + other_var]
    X_test = df_test[var_list + other_var]
    Y_train = df_train['inside_eddy'].astype("category")
    Y_test = df_test['inside_eddy'].astype("category")

    # print(X_train.shape[0].compute())
    # print(Y_train.shape[0].compute())

    return X_train, X_test, Y_train, Y_test


#------------------- Main script -----------------------

if __name__ == '__main__':
    load_folder = './Data'

    #variables = ['dudx_linear', 'dvdx_linear', 'dudy_linear','dvdy_linear', 'T', 'S', 'zoo2', 'zoo', 'alk', 'bfe', 'caco3', 'chl', 'dchl', 'dfe', 'dic', 'doc', 'dsi', 'fe', 'goc', 'gsi', 'nchl', 'nfe', 'nh4', 'no3', 'nppv', 'o2', 'par', 'ph', 'phy2', 'phyc', 'phy', 'po4', 'poc', 'sfe']
    variables = ['dudx_linear', 'dvdx_linear', 'dudy_linear','dvdy_linear']

    #
    #df = xr.open_mfdataset(os.path.join(load_folder, 'particles_2019-01-01.zarr')).to_dask_dataframe().dropna()

    # Testing
    ds = xr.open_mfdataset(os.path.join(load_folder, 'particles_2019-01-01.zarr'))
    ds = sample_traj(ds, 10000)
    df = ds.to_dask_dataframe().dropna(how='any')
    # Drop unwanted columns from df
    columns_to_drop = ['trajectory', 'obs']  # adjust as needed
    df = df.drop(columns=[col for col in columns_to_drop if col in df.columns])
    del ds 

    X_train, X_test, Y_train, Y_test = train_test_split(df, variables, (0.75, 0.25), frac_peri=0.0084039, frac_core=0.0137802)
    del df 

    # With dask arrays instead of dataframes


    # # Get the computation graph for Y_test
    # print("Computation graph for Y_test:")
    # print(Y_test.__dask_graph__())

    subestimator = RandomForestClassifier(n_estimators=10)

    clf = dask_ml.ensemble.BlockwiseVotingClassifier(subestimator, classes=[0, 1, 2])

    # print(X_train.shape[0].compute())
    # print(Y_train.shape[0].compute())
    # print(X_train.shape[1])
    clf.fit(X_train[variables], Y_train)

    y_pred = clf.predict(X_test[variables])

    # accuracy = dask_ml.metrics.accuracy_score(Y_test, y_pred)#.compute()
    # print("Test accuracy:", accuracy)

    # score = clf.score(X_test[variables], Y_test)
    # print("Test score:", score)

    ## Test whether dependency error scoring can be resolved when converting X_test, Y_test to dask array -> no
    # X_test_2d = X_test[variables].to_dask_array(lengths=True)
    # Y_test = Y_test.to_dask_array(lengths=True)
    # score = clf.score(X_test_2d, Y_test)
    # print("Test score:", score.compute())

    ## Test whether persisting X_test, Y_test helps -> no
    #X_test_2d = X_test[variables].to_dask_array(lengths=True)
    #Y_test = Y_test.to_dask_array(lengths=True)
    X_test2 = X_test.persist()
    Y_test2 = Y_test.persist() if hasattr(Y_test, "persist") else Y_test

    score = clf.score(X_test2[variables], Y_test2)
    print("Test score:", score.compute())
    #------------------------------------------------------------------------------------
    ## Generic RF example
    # X, y = dask_ml.datasets.make_classification(n_samples=100_000, chunks=10_000)

    # subestimator = RandomForestClassifier(n_estimators=10)

    # clf = dask_ml.ensemble.BlockwiseVotingClassifier(subestimator, classes=[0, 1])

    # clf.fit(X, y)