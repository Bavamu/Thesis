from dask_ml import preprocessing
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
# import dask_ml.datasets
import dask.dataframe as dd

import xarray as xr
import os

# Function to randomly sample Nsamples trajectories from data set. 
import numpy as np

# from dask.distributed import Client
# client = Client()  # even local client helps


# # Functions to sample the nmin outside eddy points closest to the eddy center
# def sample_outside_eddy(df, lon_center, lat_center, ):
#     df_out = df[df.inside_eddy == 0]
    
#     # Calculate squared distances from the eddy center 
#     df_out['squared_distance'] = (df_out['lon'] - lon_center) ** 2 + (df_out['lat'] - lat_center) ** 2
    
#     # Sort by squared distance in ascending order
#     df_out.sort_values(by='squared_distance', ascending=True, inplace=True)
    
#     # Select the top n_samples closest points
#     #df_out_sampled = df_out.loc[df_out.index[:n_samples]]
#     df_out = df_out.loc[df_out.index[:n_samples]]
    
#     # Drop the auxiliary column
#     #df_out_sampled.drop(columns=['squared_distance'], inplace=True)
#     df_out.drop(columns=['squared_distance'], inplace=True)
    
#     return df_out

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

    other_var = ['lon', 'lat', 'z', 'time'] 
    X_train = df_train[var_list + other_var]
    X_test = df_test[var_list + other_var]


    Y_train = df_train['inside_eddy'].astype("int64")#.to_dask_array(lengths=True)
    #print(np.unique(Y_train.compute()))
    Y_test = df_test['inside_eddy'].astype("int64")#.to_dask_array(lengths=True)

    #return X_train.compute(), X_test.compute(), Y_train.compute(), Y_test.compute()
    return X_train, X_test, Y_train, Y_test

def score_rf(X_train, Y_train, n_estimators, max_depth, min_samples_split, kfolds=5):
    pipeline = make_pipeline(
        StandardScaler(),
        RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=42,
            n_jobs=4
        )
    )
    scores = cross_val_score(
        pipeline,
        X_train,
        Y_train,
        cv=kfolds,
        scoring='accuracy',
        n_jobs=4
    )
    return scores.mean()

#------------------- Main script -----------------------

if __name__ == '__main__':
    load_folder = '/nethome/6281281/Thesis/Data'

    #variables = ['dudx_linear', 'dvdx_linear', 'dudy_linear','dvdy_linear', 'T', 'S', 'zoo2', 'zoo', 'alk', 'bfe', 'caco3', 'chl', 'dchl', 'dfe', 'dic', 'doc', 'dsi', 'fe', 'goc', 'gsi', 'nchl', 'nfe', 'nh4', 'no3', 'nppv', 'o2', 'par', 'ph', 'phy2', 'phyc', 'phy', 'po4', 'poc', 'sfe']
    variables = ['dudx_linear', 'dvdx_linear', 'dudy_linear','dvdy_linear']

    # Real data
    df = xr.open_mfdataset(os.path.join(load_folder, 'particles_2019-01-01.zarr')).to_dask_dataframe().dropna(how='any')
    # Testing
    # df = xr.open_mfdataset(os.path.join(load_folder, 'ds_test_ML.zarr')).to_dask_dataframe().dropna(how='any')
    
    # Drop unwanted columns from df
    columns_to_drop = ['trajectory', 'obs']  # adjust as needed
    df = df.drop(columns=[col for col in columns_to_drop if col in df.columns]) 

    # Real data
    X_train, X_test, Y_train, Y_test = train_test_split(df, variables, (0.75, 0.25), frac_peri=0.0084039, frac_core=0.0137802) 
    # Testing 
    #X_train, X_test, Y_train, Y_test = train_test_split(df, variables, (0.75, 0.25), frac_peri=0.2863425925925926, frac_core=0.3388888888888889)
    
    del df 

    print(X_train.compute())
    print(Y_train.compute())


