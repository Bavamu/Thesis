import dask.dataframe as dd
import xarray as xr
import os

# Functions to sample the nmin outside eddy points closest to the eddy center.
# Note: this will not take into account the movement of the eddy center with time;
# it will the observations closest to the time-average location of the eddy center.
def sample_outside_eddy(df, lon_center, lat_center, n_samples):
    df_out = df[df.inside_eddy == 0]
    
    # Calculate squared distances from the eddy center 
    df_out['squared_distance'] = (df_out['lon'] - lon_center) ** 2 + (df_out['lat'] - lat_center) ** 2
    

    #print(df_out.head(10))
    df_out = df_out.nsmallest(n_samples, 'squared_distance')
    #print(df_out.head(10))
    
    # Drop the auxiliary column
    #df_out_sampled.drop(columns=['squared_distance'], inplace=True)
    #df_out = df_out.drop(columns=['squared_distance'])
    
    return df_out.reset_index()

def get_position_eddy_center(df_core):
    lon_center = df_core['lon'].mean().compute()
    lat_center = df_core['lat'].mean().compute()
    return lon_center, lat_center

def sample_equal_class_representation(df, n_peri:int, n_core:int, separate=True):

    # Below we calculate the fractions used to get equal number of samples from each class (approximately)
    if n_peri < n_core:
        f_peri = 1.0
        f_core = n_peri/n_core
        #f_out = n_peri/n_out
        n_sample_out = n_peri
    else:
        f_core = 1.0
        f_peri = n_core/n_peri
        #f_out = n_core/n_out
        n_sample_out = n_core
    # For some reason, not specifying random_state, will result in a different number of 
    # rows for features and labels. 
    df_peri = df[df['inside_eddy'] == 1].sample(frac=f_peri, random_state=42)
    df_core = df[df['inside_eddy'] == 2].sample(frac=f_core, random_state=42)
    

    ## Sample outside eddy points. 
    # Option 1&2: Sample outside eddy points either as points closest to eddy center or within a box around eddy center
    lon_center, lat_center = get_position_eddy_center(df_core) # Note: not lazy!
    df_out = sample_outside_eddy(df, lon_center=lon_center, lat_center=lat_center, n_samples=n_sample_out)

    if separate:
        return df_core, df_peri, df_out
    else:
        return dd.concat([df_core, df_peri, df_out])
    
def preprocess_lazy(file_path:str, n_peri:int, n_core:int, **kwargs):
    # Temporary solution: nrows and percentages of observations in eddy periphery and core should be saved in a file!
    df = xr.open_mfdataset(file_path).to_dask_dataframe().dropna(how='any')

    # Drop unwanted columns from df
    columns_to_drop = kwargs.get('columns_to_drop', [])

    df = df.drop(columns=[col for col in columns_to_drop if col in df.columns]) 

    df_processed = sample_equal_class_representation(df, n_peri=n_peri, n_core=n_core, separate=False)
    return df_processed
    
if __name__ == '__main__':
    ### Data preprocessing

    ## Complete data preprocessing 
    # Real data
    load_folder = '/storage/shared/oceanparcels/output_data/data_Arjen/'
    regridded = True
    #file_name = 'particles_2020-01-01.zarr'
    file_name = "particles_regridded_S_and_T_2020-01-01.zarr"
    file_path = os.path.join(load_folder, file_name)

    #variables = ['dudx_linear', 'dvdx_linear', 'dudy_linear','dvdy_linear']
    variables = ['conservative_temperature', 'absolute_salinity', 'zoo_meso', 'zoo_micro', 'alka', 'Fe_big', 'CaCO3', 'CHL', 'dia_chl', 'dia_Fe','DIC', 'DOC', 'dia_Si', 'Fe', 'GOC', 'GSI', 'CHL_nano', 'nanophyto_Fe', 'NH4', 'NO3', 'PP', 'O2', 'PAR', 'PH', 'dia', 'phyto', 'nanophyto', 'PO4', 'POC', 'Fe_small']
    N_total = 339145920
    N_peri = 4413926
    N_core = 6460810

    data = preprocess_lazy(file_path, n_peri=N_peri, n_core=N_core)

    data = data.compute()

    if regridded:
     fn = "/nethome/6281281/Thesis/Data/Observations/Regridded/EqualClass/2020-01-01.parquet"
    else:
        fn = "/nethome/6281281/Thesis/Data/Observations/NotRegridded/EqualClass/2020-01-01.parquet"
        
    data.to_parquet(fn)
    
    #------------------------------------------------------------------------------------------------------
    # Test data

    # load_folder = '/nethome/6281281/Thesis/Data'
    # file_name = 'ds_test_ML_2020.zarr'
    # file_path = os.path.join(load_folder, file_name)

    # variables = ['conservative_temperature', 'absolute_salinity', 'zoo_meso', 'zoo_micro', 'alka', 'dia_Fe', 'CaCO3', 'CHL', 'dia_chl', 'dia_Fe2','DIC', 'DOC', 'dia_Si', 'Fe', 'GOC', 'GSI', 'CHL_nano', 'nanophyto_Fe', 'NH4', 'NO3', 'PP', 'O2', 'PAR', 'PH', 'dia', 'phyto', 'nanophyto', 'PO4', 'POC', 'Fe_small']
    # N_total = 4320
    # N_peri = 1213
    # N_core = 1197

    # data = preprocess_lazy(file_path, variables, 
    #                         n_peri=N_peri, 
    #                         n_core=N_core)

    # data = data.compute()

    # save_folder = '/nethome/6281281/Thesis/Data/'
    # data.to_parquet(save_folder + 'preprocessed_test_ML.parquet', engine='pyarrow')