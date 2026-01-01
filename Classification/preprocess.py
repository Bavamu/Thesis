import dask.dataframe as dd
import xarray as xr
import os
import numpy as np

# # Functions to sample the nmin outside eddy points closest to the eddy center.
# # Note: this will not take into account the movement of the eddy center with time;
# # it will the observations closest to the time-average location of the eddy center.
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

# # Sample outside eddy points within a square lon center +/- dist, lat center +/- dist
# # Problem: can only random sample with fraction and don't know how many points
# def sample_outside_eddy(df, lon_center, lat_center, n_samples, dist = 5.0):
#     df_out = df[df.inside_eddy == 0]
#     df_out = df_out[(df_out['lon'] >= lon_center - dist) & (df_out['lon'] <= lon_center + dist) & 
#                     (df_out['lat'] >= lat_center - dist) & (df_out['lat'] <= lat_center + dist)]
    
#     # Select the top n_samples closest points
#     #df_out_sampled = df_out.loc[df_out.index[:n_samples]]
#     #df_out = df_out.loc[df_out.index[:n_samples]]

#     # Note: if n_samples is larger than available samples, then dask will just return 
#     # all available samples without error. So we add a check here (not lazy).
#     df_out = df_out.loc[0:n_samples]
#     n_particles = len(df_out) # The actual number of particles sampled
#     print(f"Difference number of particles and number of samples needed {n_particles - n_samples}")
#     if n_particles < n_samples:
#         # raise Exception(f"Only {n_particles} outside eddy points available, less than requested {n_samples} samples.")
#         print(f"Only {n_particles} outside eddy points available, less than requested {n_samples} samples.")

#     return df_out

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
    
    n_out = N - n_peri - n_core

    # Below we calculate the fractions used to get equal number of samples from each class (approximately)
    if n_peri < n_core:
        f_peri = 1.0
        f_core = n_peri/n_core
        f_out = n_peri/n_out
        #n_sample_out = n_peri
    else:
        f_core = 1.0
        f_peri = n_core/n_peri
        f_out = n_core/n_out
        #n_sample_out = n_core
    # For some reason, not specifying random_state, will result in a different number of 
    # rows for features and labels. 
    df_peri = df[df['inside_eddy'] == 1].sample(frac=f_peri, random_state=42)
    df_core = df[df['inside_eddy'] == 2].sample(frac=f_core, random_state=42)
    

    ## Sample outside eddy points. 
    # Option 1&2: Sample outside eddy points either as points closest to eddy center or within a box around eddy center
    # lon_center, lat_center = get_position_eddy_center(df_core) # Note: not lazy!
    # df_out = sample_outside_eddy(df, lon_center=lon_center, lat_center=lat_center, n_samples=n_sample_out)
    
    # Option 3: Sample outside eddy points within a given extent (lon_min, lon_max, lat_min, lat_max)
    #df_out = sample_outside_eddy(df, extent=(-180, 180, -90, 90), f_out=f_out)

    # Option 4: just randomly sample from all outside eddy points
    df_out = df[df['inside_eddy'] == 0].sample(frac=f_out, random_state=42)

    df_peri_train, df_peri_test = df_peri.random_split(ratios, random_state=42)
    df_core_train, df_core_test = df_core.random_split(ratios, random_state=42)
    df_out_train, df_out_test = df_out.random_split(ratios, random_state=42)
    #del df_peri, df_core, df_out

    # DELETE
    # print(len(df_peri_train), len(df_core_train), len(df_out_train))
    # print(len(df_peri_test), len(df_core_test), len(df_out_test))
    
    df_train = dd.concat([df_peri_train, df_core_train, df_out_train])
    df_test = dd.concat([df_peri_test, df_core_test, df_out_test])

    other_var = ['lon', 'lat', 'z', 'time'] 
    X_train = df_train[var_list + other_var]
    X_test = df_test[var_list + other_var]

    Y_train = df_train['inside_eddy'].astype("int64")#.to_dask_array(lengths=True)
    Y_test = df_test['inside_eddy'].astype("int64")#.to_dask_array(lengths=True)

    return X_train.compute(), X_test.compute(), Y_train.compute(), Y_test.compute()