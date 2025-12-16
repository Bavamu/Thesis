import dask_ml.ensemble
import dask_ml.metrics
from dask_ml import preprocessing
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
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

# Get ratio of observations inside eddy core and periphery, and outside eddy for a given xarray dataset.
def get_in_eddy_ratios(df):
    total_obs = df.shape[0]
    obs_in_core = (df['inside_eddy'] == 2).sum()
    obs_in_peri = (df['inside_eddy'] == 1).sum()
    obs_outside_eddy = (df['inside_eddy'] == 0).sum()

    ratio_core = obs_in_core / total_obs
    ratio_peri = obs_in_peri / total_obs
    ratio_outside = obs_outside_eddy / total_obs

    return ratio_core, ratio_peri, ratio_outside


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
    #print(get_in_eddy_ratios(df_test.compute()))

    # print(df_train.shape[0].compute())
    # print(df_train['inside_eddy'].shape[0].compute())

    other_var = ['lon', 'lat', 'z', 'time', 'inside_eddy'] 
    X_train = df_train[var_list + other_var]
    X_test = df_test[var_list + other_var]


    Y_train = df_train['inside_eddy'].astype("int64").to_dask_array(lengths=True)
    #print(np.unique(Y_train.compute()))
    Y_test = df_test['inside_eddy'].astype("int64").to_dask_array(lengths=True)

    return X_train, X_test, Y_train, Y_test

def get_confusion_matrix(y_true, y_pred, categories=[0, 1, 2]):
    Ncats = len(categories)
    cm = np.zeros((Ncats, Ncats), dtype=int)

    for i, true_cat in enumerate(categories):
        for j, pred_cat in enumerate(categories):
            mask = (y_true == true_cat) & (y_pred == pred_cat)
            cm[i, j] = mask.sum().compute()

    return cm


#------------------- Main script -----------------------

if __name__ == '__main__':
    load_folder = './Data'

    #variables = ['dudx_linear', 'dvdx_linear', 'dudy_linear','dvdy_linear', 'T', 'S', 'zoo2', 'zoo', 'alk', 'bfe', 'caco3', 'chl', 'dchl', 'dfe', 'dic', 'doc', 'dsi', 'fe', 'goc', 'gsi', 'nchl', 'nfe', 'nh4', 'no3', 'nppv', 'o2', 'par', 'ph', 'phy2', 'phyc', 'phy', 'po4', 'poc', 'sfe']
    variables = ['dudx_linear', 'dvdx_linear', 'dudy_linear','dvdy_linear']

    #
    #df = xr.open_mfdataset(os.path.join(load_folder, 'particles_2019-01-01.zarr')).to_dask_dataframe().dropna()
    # columns_to_drop = ['trajectory', 'obs']  # adjust as needed
    # df = df.drop(columns=[col for col in columns_to_drop if col in df.columns]) 

    # X_train, X_test, Y_train, Y_test = train_test_split(df, variables, (0.75, 0.25), frac_peri=0.0084039, frac_core=0.0137802)

    # Testing
    df = xr.open_mfdataset(os.path.join(load_folder, 'ds_test_ML.zarr')).to_dask_dataframe().dropna(how='any')
    # Drop unwanted columns from df
    columns_to_drop = ['trajectory', 'obs']  # adjust as needed
    df = df.drop(columns=[col for col in columns_to_drop if col in df.columns]) 

    X_train, X_test, Y_train, Y_test = train_test_split(df, variables, (0.75, 0.25), frac_peri=0.2863425925925926, frac_core=0.3388888888888889)
    #del df 

    # Save high-level task graph train data
    #X_train.visualize(filename='X_train_daskML.svg')


    subestimator = RandomForestClassifier(n_estimators=100)

    clf = dask_ml.ensemble.BlockwiseVotingClassifier(subestimator, classes=[0, 1, 2])
    clf.fit(X_train[variables], Y_train)
    y_pred = clf.predict(X_test[variables])

    # y_pred.compute()

    y_test_comp = Y_test.compute()
    y_pred_comp = y_pred.compute()
    cm = confusion_matrix(y_test_comp, y_pred_comp)

    print(np.unique(y_test_comp))
    print(np.unique(y_pred_comp))
    print("Confusion Matrix:\n", cm)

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
    #X_test2 = X_test.persist()
    #Y_test2 = Y_test.persist() if hasattr(Y_test, "persist") else Y_test

    # score = clf.score(X_test2[variables], Y_test2)
    # print("Test score:", score.compute())
    #------------------------------------------------------------------------------------
    ## Generic RF example
    # import dask_ml.datasets
    # X, y = dask_ml.datasets.make_classification(n_samples=100_000, chunks=10_000)

    # subestimator = RandomForestClassifier(n_estimators=10)

    # clf = dask_ml.ensemble.BlockwiseVotingClassifier(subestimator, classes=[0, 1])

    # clf.fit(X, y)
    # y_pred = clf.predict(X)
    # y_pred.compute()