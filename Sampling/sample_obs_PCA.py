'''
Script to create a dataset with the PCA principal components for either the equal class or equal class per time data sets. 
'''
import pandas as pd
import numpy as np
import os
import sys
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

sys.path.insert(1, '/nethome/6281281/Thesis/')
from functions import load_obs_dataset

## PCA functions
def perform_pca(scaled_data, variable_names):
    n_components = scaled_data.shape[1]  # Number of variables = number of principal components

    # Perform PCA
    pca = PCA(n_components=n_components)

    _pc = pca.fit_transform(scaled_data) # numpy array principal components (n_samples, n_components)
    principal_components = pd.DataFrame(
        _pc,
        columns=[f'PC{i+1}' for i in range(n_components)]
    )

    # Explained variance ratio
    _exp_var = pca.explained_variance_ratio_ # i.e. the eigenvalues (Numpy array with entries corresponding to variance explained by each principal component from high (PC1) to low). 
    explained_variance = pd.DataFrame(
        _exp_var,
        columns=['Explained Variance']
    )

    # Loadings (correlation between original variables and principal components)
    # Dataframe has shape (n, n), where n = #variables = #principal components. Columns are the principal components, rows are the original variables. Values are the loadings (correlation between original variable and principal component).
    loadings = pd.DataFrame(    
        pca.components_.T,
        columns=[f'PC{i+1}' for i in range(n_components)],
        index=variable_names
    )

    return principal_components, explained_variance, loadings

def results_folder(regrid:bool, sampling_strategy:str, test=False):
    data_folder = "/nethome/6281281/Thesis/Data/Observations/"

    regrid_folder = "Regridded_PCA/" if regrid else "NotRegridded_PCA/"

    match sampling_strategy:
        case 'equal class': sampling_folder = "EqualClass/"
        case 'equal class per time': sampling_folder = "EqualClassPerTime/"

    if test:
        res_folder = os.path.join(data_folder, regrid_folder, sampling_folder, 'Test')
    else:
        res_folder = os.path.join(data_folder, regrid_folder, sampling_folder)
    return res_folder
    
if __name__ == '__main__':
    #------------------------------------------------------------------------------------------------------
    ### Settings
    test = False

    ## Dataset 
    regridded = True
    sampling_strategy = 'equal class per time' # 'equal class' or 'equal class per time'
    date = "2020-01-01"
        
    variables = ['conservative_temperature', 'absolute_salinity', 'zoo_meso', 'zoo_micro', 'alka', 'Fe_big', 'CaCO3', 'CHL', 'dia_chl', 'dia_Fe','DIC', 'DOC', 'dia_Si', 'Fe', 'GOC', 'GSI', 'CHL_nano', 'nanophyto_Fe', 'NH4', 'NO3', 'PP', 'O2', 'PAR', 'PH', 'dia', 'phyto', 'nanophyto', 'PO4', 'POC', 'Fe_small']
    variables = sorted(variables)

    df = load_obs_dataset(regrid=regridded, sampling_strategy=sampling_strategy, date=date, pca=False)

    if test:
        df = df.sample(n=100, random_state=42)

    #------------------------------------------------------------------------------------------------------
    ## Set folder to which PCA results will be saved
    res_folder = results_folder(regrid=regridded, sampling_strategy=sampling_strategy, test=test)
    os.makedirs(res_folder, exist_ok=True)

    #------------------------------------------------------------------------------------------------------
    ## PCA analysis
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(df[variables].values)

    principal_comp, explained_var, loadings = perform_pca(scaled_data, variable_names=variables)

    #------------------------------------------------------------------------------------------------------
    ## Save results
    if test: # if test, save to csv for easier inspection. 
        principal_comp.to_csv(os.path.join(res_folder, f'{date}_principal_components.csv'), index=False)
        explained_var.to_csv(os.path.join(res_folder, f'{date}_explained_variance.csv'), index=False)
        loadings.to_csv(os.path.join(res_folder, f'{date}_loadings.csv'), index=True)
    else: 
        principal_comp.to_parquet(os.path.join(res_folder, f'{date}_principal_components.parquet'))
        explained_var.to_parquet(os.path.join(res_folder, f'{date}_explained_variance.parquet'))
        loadings.to_parquet(os.path.join(res_folder, f'{date}_loadings.parquet'))

    
    