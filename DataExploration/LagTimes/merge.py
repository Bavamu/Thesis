# Script to merge the csv files containing lag times for different variables

import os
import pandas as pd

def merge_lag_time_csvs(folder_path):
    all_files = [f for f in os.listdir(folder_path) if f.endswith('.csv')]
    df_list = []
    
    for file in all_files:
        file_path = os.path.join(folder_path, file)
        df = pd.read_csv(file_path, index_col=0)
        variable_name = file.replace('lag_', '').replace('.csv', '')
        df['variable'] = variable_name
        df_list.append(df)
    
    merged_df = pd.concat(df_list)
    return merged_df

results_folder = '/nethome/6281281/Thesis/Results/DataExploration/LagTimes/Test/'
merged_df = merge_lag_time_csvs(os.path.join(results_folder, 'VarResults/'))
merged_df.to_csv(os.path.join(results_folder, 'lag_times.csv'))