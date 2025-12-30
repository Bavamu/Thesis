#from dask_ml import preprocessing
from tokenize import Number
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.model_selection import GridSearchCV
import matplotlib.pyplot as plt
# import dask_ml.datasets
import dask.dataframe as dd

import xarray as xr
import os
import numpy as np

#import time

n_jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
print(f"Using n_jobs = {n_jobs} for parallel processing.")

# from dask.distributed import Client
# client = Client()  # even local client helps


# # Functions to sample the nmin outside eddy points closest to the eddy center.
# Note: this will not take into account the movement of the eddy center with time;
# it will the observations closest to the time-average location of the eddy center.
# def sample_outside_eddy(df, lon_center, lat_center, n_samples):
#     df_out = df[df.inside_eddy == 0]
    
#     # Calculate squared distances from the eddy center 
#     df_out['squared_distance'] = (df_out['lon'] - lon_center) ** 2 + (df_out['lat'] - lat_center) ** 2
    
#     # Sort by squared distance in ascending order
#     #df_out = df_out.sort_values(by='squared_distance', ascending=True)
#     df_out = df_out.set_index('squared_distance',sorted=True)#.map_partitions(lambda partition: partition.sort_index())

#     # Select the top n_samples closest points
#     #df_out_sampled = df_out.loc[df_out.index[:n_samples]]
#     #df_out = df_out.loc[df_out.index[:n_samples]]
#     df_out = df_out.loc[0:n_samples]
    
#     # Drop the auxiliary column
#     #df_out_sampled.drop(columns=['squared_distance'], inplace=True)
#     df_out = df_out.drop(columns=['squared_distance'])
    
#     return df_out.reset_index()

# Sample outside eddy points within a square lon center +/- dist, lat center +/- dist
# Problem: can only random sample with fraction and don't know how many points
def sample_outside_eddy(df, lon_center, lat_center, n_samples, dist = 1.0):
    df_out = df[df.inside_eddy == 0]
    df_out = df_out[(df_out['lon'] >= lon_center - dist) & (df_out['lon'] <= lon_center + dist) & 
                    (df_out['lat'] >= lat_center - dist) & (df_out['lat'] <= lat_center + dist)]
    
    # Select the top n_samples closest points
    #df_out_sampled = df_out.loc[df_out.index[:n_samples]]
    #df_out = df_out.loc[df_out.index[:n_samples]]
    try:
        df_out = df_out.loc[0:n_samples]
    except:
        raise Exception("The chosen distance is too small to get enough outside eddy samples.")
    
    return df_out

# # Function to sample outside eddy points based on given min and max lon and lat. 
# def sample_outside_eddy(df, extent, f_out):
#     lon_min, lon_max, lat_min, lat_max = extent
#     mask = (df.inside_eddy == 0) & \
#            (df['lon'] >= lon_min) & (df['lon'] <= lon_max) & \
#            (df['lat'] >= lat_min) & (df['lat'] <= lat_max)
#     return df[mask].sample(frac=f_out, random_state=42)

def get_position_eddy_center(df_core):
    lon_center = df_core['lon'].mean().compute()
    lat_center = df_core['lat'].mean().compute()
    return lon_center, lat_center

# frac_peri and frac_core are fractions of observations in eddy periphery and core, with respect to all observations (N)
def train_test_split(df, var_list, ratios:list, n_peri:int, n_core:int, N:int):
    # Use frac_peri and frac_core to balance class representations
    # frac_outside = 1.0 - (frac_peri + frac_core) # n_outside / N
    
    # Below we calculate the fractions used to get equal number of samples from each class (approximately)
    if n_peri < n_core:
        f_peri = 1.0
        f_core = n_peri/n_core
        f_out = n_peri/(N - n_peri - n_core)
    else:
        f_core = 1.0
        f_peri = n_core/n_peri
        f_out = n_core/(N - n_peri - n_core)

    # For some reason, not specifying random_state, will result in a different number of 
    # rows for features and labels. 
    df_peri = df[df['inside_eddy'] == 1].sample(frac=f_peri, random_state=42)
    df_core = df[df['inside_eddy'] == 2].sample(frac=f_core, random_state=42)
    #df_out = df[df['inside_eddy'] == 0].sample(frac=f_out, random_state=42)

    ## Sample outside eddy points. 
    # Option 1&2: Sample outside eddy points either as points closest to eddy center or within a box around eddy center
    lon_center, lat_center = get_position_eddy_center(df_core) # Note: not lazy!
    df_out = sample_outside_eddy(df, lon_center=lon_center, lat_center=lat_center, n_samples=int(N * f_out))
    
    # Option 3: Sample outside eddy points within a given extent (lon_min, lon_max, lat_min, lat_max)
    #df_out = sample_outside_eddy(df, extent=(-180, 180, -90, 90), f_out=f_out)

    df_peri_train, df_peri_test = df_peri.random_split(ratios, random_state=42)
    df_core_train, df_core_test = df_core.random_split(ratios, random_state=42)
    df_out_train, df_out_test = df_out.random_split(ratios, random_state=42)
    #del df_peri, df_core, df_out
    
    df_train = dd.concat([df_peri_train, df_core_train, df_out_train])
    df_test = dd.concat([df_peri_test, df_core_test, df_out_test])

    other_var = ['lon', 'lat', 'z', 'time'] 
    X_train = df_train[var_list + other_var]
    X_test = df_test[var_list + other_var]

    Y_train = df_train['inside_eddy'].astype("int64")#.to_dask_array(lengths=True)
    Y_test = df_test['inside_eddy'].astype("int64")#.to_dask_array(lengths=True)

    return X_train.compute(), X_test.compute(), Y_train.compute(), Y_test.compute()
    #return X_train, X_test, Y_train, Y_test

def score_rf(X_train, Y_train, n_estimators, max_depth, min_samples_split, kfolds=5):
    pipeline = make_pipeline(
        StandardScaler(),
        RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=42,
            #n_jobs=4
        )
    )
    scores = cross_val_score(
        pipeline,
        X_train,
        Y_train,
        cv=kfolds,
        scoring='accuracy',
        n_jobs=n_jobs
    )
    return scores.mean()



#------------------- Main script -----------------------

if __name__ == '__main__':
    ## Data preprocessing
    load_folder = '/nethome/6281281/Thesis/Data'

    #variables = ['dudx_linear', 'dvdx_linear', 'dudy_linear','dvdy_linear', 'T', 'S', 'zoo2', 'zoo', 'alk', 'bfe', 'caco3', 'chl', 'dchl', 'dfe', 'dic', 'doc', 'dsi', 'fe', 'goc', 'gsi', 'nchl', 'nfe', 'nh4', 'no3', 'nppv', 'o2', 'par', 'ph', 'phy2', 'phyc', 'phy', 'po4', 'poc', 'sfe']
    variables = ['dudx_linear', 'dvdx_linear', 'dudy_linear','dvdy_linear']

    # Temporary solution: nrows and percentages of observations in eddy periphery and core should be saved in a file!
    # Real data
    N_total = 339145920
    N_peri = 1575188
    N_core = 3794968
    df = xr.open_mfdataset(os.path.join(load_folder, 'particles_2019-01-01.zarr')).to_dask_dataframe().dropna(how='any')

    # Test data
    # N_total = 4320
    # N_peri = 1237
    # N_core = 1464
    # df = xr.open_mfdataset(os.path.join(load_folder, 'ds_test_ML.zarr')).to_dask_dataframe().dropna(how='any')

    # Drop unwanted columns from df
    columns_to_drop = ['trajectory', 'obs']  # adjust as needed
    df = df.drop(columns=[col for col in columns_to_drop if col in df.columns]) 
    X_train, X_test, Y_train, Y_test = train_test_split(df, variables, (0.75, 0.25), n_peri=N_peri, n_core=N_core, N=N_total) 
    del df 

    #------------------------------------------------------------------------------------------------------
    ## Plot accuracy vs a hyperparameter while keeping other hyperparameters constant

    # Default hyperparameters
    n_estimators = 100
    max_depth = 10
    min_samples_split = 2

    # Range of hyperparameters to test
    n_estimators_arr = np.array([10, 50, 100, 200, 500, 1000])
    max_depth_arr = np.array([5, 10, 15, 20, 25, 30, 35])

    fig, axs = plt.subplots(1, 2, figsize=(10, 6))

    # Accuracy vs n_estimators
    accuracy_n_estimators = np.zeros_like(n_estimators_arr, dtype=float)
    for i, n_est in enumerate(n_estimators_arr):
        accuracy_n_estimators[i] = score_rf(
            X_train[variables], Y_train,
            n_estimators=n_est,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
        )

    axs[0].plot(n_estimators_arr, accuracy_n_estimators, marker='o')
    axs[0].set_xlabel('n_estimators')
    axs[0].set_ylabel('Test Accuracy')
    axs[0].set_title('Accuracy vs n_estimators')

    # Accuracy vs max_depth
    accuracy_max_depth = np.zeros_like(max_depth_arr, dtype=float)
    for i, max_d in enumerate(max_depth_arr):
        accuracy_max_depth[i] = score_rf(
            X_train[variables], Y_train, 
            n_estimators=n_estimators,
            max_depth=max_d,
            min_samples_split=min_samples_split,
        )

    axs[1].plot(max_depth_arr, accuracy_max_depth, marker='o')
    axs[1].set_xlabel('max_depth')
    axs[1].set_ylabel('Test Accuracy')
    axs[1].set_title('Accuracy vs max_depth')


    fig.tight_layout()
    fig.savefig('rf_hyperparameter_tuning.png', dpi=300)


    #------------------------------------------------------------------------------------------------------
    ## Grid search for hyperparameter tuning

    # Note on parallelism:
    # n_jobs in GridSearchCV: Number of parameter settings (i.e., grid search splits) to run in parallel.
    # n_jobs in RandomForestClassifier: Number of trees in the forest to train in parallel for each fit.
    # It’s usually best to set n_jobs for only one of them (typically GridSearchCV) and leave the other at its default (1 or None).

    param_grid = {
        'randomforestclassifier__n_estimators': np.arange(10, 201, 10),
        'randomforestclassifier__max_depth': np.arange(5, 26, 5),
        # 'randomforestclassifier__min_samples_leaf': [1, 2, 4]
    }

    pipeline = make_pipeline(
        #StandardScaler(),
        RandomForestClassifier(n_estimators=100, random_state=42)
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    grid_search = GridSearchCV(
        pipeline,
        param_grid,
        cv=cv,
        scoring='accuracy',
        n_jobs=n_jobs,
        verbose=2
    )

    grid_search.fit(X_train[variables], Y_train)

    print("Best parameters found:", grid_search.best_params_)
    print("Best cross-validation accuracy:", grid_search.best_score_)

    #------------------------------------------------------------------------------------------------------
    ## Train the best model and evaluate on test set
    # n_estimators = 140
    # max_depth = 20
    ## If you run after grid search
    n_estimators = grid_search.best_params_['randomforestclassifier__n_estimators']
    max_depth = grid_search.best_params_['randomforestclassifier__max_depth']


    pipeline = make_pipeline(
        StandardScaler(),
        RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, min_samples_split=2, random_state=42, n_jobs=n_jobs)
    )

    pipeline.fit(X_train[variables], Y_train)
    Y_pred = pipeline.predict(X_test[variables])


    cm = confusion_matrix(Y_test, Y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                display_labels=pipeline.named_steps['randomforestclassifier'].classes_)
    disp.plot()
    plt.savefig('confusion_matrix.png', dpi=300)
    plt.show()