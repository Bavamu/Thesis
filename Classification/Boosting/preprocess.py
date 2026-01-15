import os
import sys
sys.path.insert(1, '/nethome/6281281/Thesis/Classification')
from functions_ml import preprocess_lazy


if __name__ == '__main__':
    ### Data preprocessing

    ## Complete data preprocessing 
    # # Real data
    # load_folder = '/storage/shared/oceanparcels/output_data/data_Arjen/'
    # file_name = 'particles_2020-01-01.zarr'
    # file_path = os.path.join(load_folder, file_name)

    # #variables = ['dudx_linear', 'dvdx_linear', 'dudy_linear','dvdy_linear']
    # variables = variables = ['conservative_temperature', 'absolute_salinity', 'zoo_meso', 'zoo_micro', 'alka', 'dia_Fe', 'CaCO3', 'CHL', 'dia_chl', 'dia_Fe2','DIC', 'DOC', 'dia_Si', 'Fe', 'GOC', 'GSI', 'CHL_nano', 'nanophyto_Fe', 'NH4', 'NO3', 'PP', 'O2', 'PAR', 'PH', 'dia', 'phyto', 'nanophyto', 'PO4', 'POC', 'Fe_small']
    # N_total = 339145920
    # N_peri = 4413926
    # N_core = 6460810

    # data = preprocess_lazy(file_path, variables, 
    #                         n_peri=N_peri, 
    #                         n_core=N_core)

    # data = data.compute()

    # save_folder = '/nethome/6281281/Thesis/Data/'
    # data.to_parquet(save_folder + 'preprocessed_2020-01-01.parquet')
    
    #------------------------------------------------------------------------------------------------------
    # Test data

    load_folder = '/nethome/6281281/Thesis/Data'
    file_name = 'ds_test_ML_2020.zarr'
    file_path = os.path.join(load_folder, file_name)

    variables = ['conservative_temperature', 'absolute_salinity', 'zoo_meso', 'zoo_micro', 'alka', 'dia_Fe', 'CaCO3', 'CHL', 'dia_chl', 'dia_Fe2','DIC', 'DOC', 'dia_Si', 'Fe', 'GOC', 'GSI', 'CHL_nano', 'nanophyto_Fe', 'NH4', 'NO3', 'PP', 'O2', 'PAR', 'PH', 'dia', 'phyto', 'nanophyto', 'PO4', 'POC', 'Fe_small']
    N_total = 4320
    N_peri = 1213
    N_core = 1197

    data = preprocess_lazy(file_path, variables, 
                            n_peri=N_peri, 
                            n_core=N_core)

    data = data.compute()

    save_folder = '/nethome/6281281/Thesis/Data/'
    data.to_parquet(save_folder + 'preprocessed_test_ML.parquet', engine='pyarrow')

    print('Preprocessing complete and data saved.')

   