from tracemalloc import start
import dask.dataframe as dd
import pandas as pd
import xarray as xr
import os
import numpy as np
import joblib
import time
import optuna

from sklearn.model_selection import cross_val_score, StratifiedKFold, GridSearchCV, ParameterGrid
from sklearn.model_selection import train_test_split as sk_train_test_split

n_jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
#print(f"Using n_jobs = {n_jobs} for parallel processing.")

#------------------------------------------------------------------------------------------------------
## Functions for data preprocessing and train-test split

# Functions to sample the nmin outside eddy points closest to the eddy center.
# Note: this will not take into account the movement of the eddy center with time;
# it will the observations closest to the time-average location of the eddy center.
def sample_outside_eddy(df, lon_center, lat_center, n_samples):
    df_out = df[df.inside_eddy == 0]
    
    # Calculate squared distances from the eddy center 
    df_out['squared_distance'] = (df_out['lon'] - lon_center) ** 2 + (df_out['lat'] - lat_center) ** 2
    
    # Sort by squared distance in ascending order
    #df_out = df_out.sort_values(by='squared_distance', ascending=True)
    # df_out = df_out.set_index('squared_distance',sorted=True)#.map_partitions(lambda partition: partition.sort_index())

    # Select the top n_samples closest points
    #df_out_sampled = df_out.loc[df_out.index[:n_samples]]
    #df_out = df_out.loc[df_out.index[:n_samples]]
    #df_out = df_out.loc[0:n_samples]

    #print(df_out.head(10))
    df_out = df_out.nsmallest(n_samples, 'squared_distance')
    #print(df_out.head(10))
    
    # Drop the auxiliary column
    #df_out_sampled.drop(columns=['squared_distance'], inplace=True)
    #df_out = df_out.drop(columns=['squared_distance'])
    
    return df_out.reset_index()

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

def sample_equal_class_representation(df, var_list, n_peri:int, n_core:int, separate=True):
    # Use frac_peri and frac_core to balance class representations
    # frac_outside = 1.0 - (frac_peri + frac_core) # n_outside / N
    
    #n_out = N - n_peri - n_core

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
    
    # Option 3: Sample outside eddy points within a given extent (lon_min, lon_max, lat_min, lat_max)
    #df_out = sample_outside_eddy(df, extent=(-180, 180, -90, 90), f_out=f_out)

    # Option 4: just randomly sample from all outside eddy points
    #df_out = df[df['inside_eddy'] == 0].sample(frac=f_out, random_state=42)

    if separate:
        return df_core, df_peri, df_out
    else:
        return dd.concat([df_core, df_peri, df_out])

# frac_peri and frac_core are fractions of observations in eddy periphery and core, with respect to all observations (N)
def train_test_split_lazy(df_core, df_peri, df_out, ratios:list, var_list:list):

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

    return X_train, X_test, Y_train, Y_test

def preprocess_lazy(file_path:str, variables:list, n_peri:int, n_core:int, **kwargs):
    # Temporary solution: nrows and percentages of observations in eddy periphery and core should be saved in a file!
    df = xr.open_mfdataset(file_path).to_dask_dataframe().dropna(how='any')

    # Drop unwanted columns from df
    columns_to_drop = kwargs.get('columns_to_drop', [])

    split_ratio = kwargs.get('split_ratio', ())

    df = df.drop(columns=[col for col in columns_to_drop if col in df.columns]) 
    
    if split_ratio:
        df_core, df_peri, df_out = sample_equal_class_representation(df, variables, n_peri=n_peri, n_core=n_core, separate=True)
        X_train, X_test, Y_train, Y_test = train_test_split_lazy(df_core, df_peri, df_out, split_ratio, variables) 
        return X_train, X_test, Y_train, Y_test
    else:
        df_processed = sample_equal_class_representation(df, variables, n_peri=n_peri, n_core=n_core, separate=False)
        return df_processed

def train_test_split(df, ratios:list, var_list:list):
    if len(ratios) == 2:
        train_frac, val_frac = ratios
        df_train, df_val = sk_train_test_split(df, test_size=val_frac, random_state=42, stratify=df['inside_eddy'])
        X_train = df_train[var_list]
        X_val = df_val[var_list]
        Y_train = df_train['inside_eddy'].astype("int64")
        Y_val = df_val['inside_eddy'].astype("int64")
        return X_train, X_val, Y_train, Y_val
    elif len(ratios) == 3:
        train_frac, test_frac, val_frac = ratios
        df_train, df_temp = sk_train_test_split(df, test_size=test_frac, random_state=42, stratify=df['inside_eddy'])
        relative_test_frac = test_frac / (test_frac + val_frac)
        df_val, df_test = sk_train_test_split(df_temp, test_size=relative_test_frac, random_state=42, stratify=df_temp['inside_eddy'])
        X_train = df_train[var_list]
        X_val = df_val[var_list]
        Y_train = df_train['inside_eddy'].astype("int64")
        Y_val = df_val['inside_eddy'].astype("int64")
        X_test = df_test[var_list]
        Y_test = df_test['inside_eddy'].astype("int64")
        return X_train, X_val, X_test, Y_train, Y_val, Y_test
    else:
        raise ValueError("ratios must be of length 2 or 3.")
    

#def preprocess(file_path:str, variables:list, n_peri:int, n_core:int, **kwargs):


#    ""
def load_preprocessed_data(folder_path:str):
    X_train = pd.read_parquet(os.path.join(folder_path, 'X_train.parquet'))
    X_test = pd.read_parquet(os.path.join(folder_path, 'X_test.parquet'))
    Y_train = pd.read_parquet(os.path.join(folder_path, 'Y_train.parquet'))
    Y_test = pd.read_parquet(os.path.join(folder_path, 'Y_test.parquet'))
    return X_train, X_test, Y_train, Y_test

#------------------------------------------------------------------------------------------------------
## Functions for model training, hyperparameter tuning and validation

# class timeBlock():
#     def __init__(self, X:pd.DataFrame, y:pd.DataFrame, n_splits:int):
#         self.obs_val = np.unique(X["obs"])
#         self.n_obs = len(self.obs_val)
#         #self.obs_split = np.random.permutation(self.obs_val)

#         self.n_splits = n_splits
#         self.n_samples_per_obs = len(X) // len(self.obs_val) # Assuming equal number of samples per obs
#         self.split_size = self.n_samples_per_obs // self.n_splits

#         self.index_table = self.get_index_table(X, y)
        
        
#         print("")

#     def get_index_table(self, X:pd.DataFrame, y: pd.DataFrame):
#         table = np.zeros((self.n_obs, self.n_samples_per_obs//3, 3), dtype=int)
#         for cl in range(3):
#             df_class = X[y == cl]
#             for i, obs in enumerate(self.obs_val):
#                 table[i, :, cl] = df_class[df_class['obs'] == obs].index.values

#         return table

#     def get_split_indices(self):
#         split_size = self.split_size // 3
#         n_samples = self.n_samples_per_obs//3 

#         i = 0
#         while i < self.n_splits:
#             start = i * split_size
#             stop = start + split_size

#             if stop < n_samples:
#                 test_indices = self.index_table[:, start:stop].flatten()
#                 train_indices = np.concatenate((self.index_table[:, :start].flatten(), self.index_table[:, stop:].flatten()))
#             else:
#                 test_indices = self.index_table[:, start:].flatten()
#                 train_indices = self.index_table[:, :start].flatten()
            
#             yield train_indices, test_indices
#             i += 1


# class TemporalStratifiedKFold:
#     def __init__(self, n_splits, block_size, random_state=42): 
#         self.n_splits = n_splits
#         self.random_state = random_state
#         self.block_size = block_size # Block size in obs

#         #n_obs = 481 # Number of observations per trajectory

#         # Check whether input block size results in an integer number of time blocks. 
#         # rest = n_obs % self.block_size
#         # if rest != 0:
#         #     print(f"Block size {self.block_size} does not result in an integer number of time blocks for 481 obs per trajectory. \n \
#         #           {rest} observations are dropped.")

#         # self.n_blocks = n_blocks
#         # block_size = n_obs // self.n_blocks
#         # self.block_boundaries = np.arange(0, 481, block_size)#.reshape((n_blocks, block_size)) # Block indices in obs

#         # self.split_size = block_size // self.n_splits

    

#         # ## Observations in each fold should be random. Shuffle indices per time-block. 
#         # # Generate permutation indices for each row
#         # permutation_indices = np.array([np.random.permutation(self.block_size) for _ in range(n_blocks)], dtype=int)
        
#         # # Shuffle all rows based on the permutation indices
#         # self.block_indices = self.block_indices[np.arange(0, n_blocks, 1, dtype=int)[:, np.newaxis], 
#         #                         permutation_indices]
        
#     def create_time_blocks(self, X, y):
#         obs = np.unique(X["obs"].values)
#         # self.n_blocks = n_blocks
#         # block_size = len(obs) // self.n_blocks
#         block_boundaries = np.arange(0, len(obs) + self.block_size, self.block_size)
#         n_blocks = len(block_boundaries) - 1

#         time_blocks = []
#         for b in range(n_blocks):
#             start = block_boundaries[b]
#             stop = block_boundaries[b + 1] 

#             mask = (X["obs"] >= start) & (X["obs"] < stop)
#             X_bl = X.loc[mask]
#             y_bl = y.loc[mask]
#             time_blocks.append(timeBlock(X_bl, y_bl, self.n_splits))

#         self.time_blocks = time_blocks

#     def split(self, X, y):
#         self.create_time_blocks(X, y)

#         for _ in range(self.n_splits):
#             train_ind, test_ind = [], []
#             for block in self.time_blocks:
#                 train_indices, test_indices = block.get_split_indices()
#                 train_ind.append(train_indices)
#                 test_ind.append(test_indices)

#             train_indices = np.column_stack(train_ind)
#             test_indices = np.column_stack(test_ind)

#             np.random.shuffle(train_indices)
#             np.random.shuffle(test_indices)

#             yield train_indices, test_indices
    

class TemporalStratifiedKFold:
    def __init__(self, n_splits, block_size, random_state=42):
        self.n_splits = n_splits
        self.random_state = random_state

        # Stratified k-fold splitter used to split the time blocks. 
        #self.skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)

        self.block_size = block_size # Block size in obs 
        n_obs = 4

        # Check whether input block size results in an integer number of time blocks. 
        if n_obs % self.block_size != 0:
            print(f"Block size {self.block_size} does not result in an integer number of time blocks for {n_obs} obs per trajectory.")
        
        self.n_blocks = n_obs // self.block_size
        self.block_boundaries = np.arange(0, n_obs, self.block_size) # Block indices in obs

    @classmethod
    def train_validation_split(cls, df:pd.DataFrame, ratios:list):

        # # Count the number of samples per class per observation
        N_samples = df[(df["obs"] == 0) & (df["inside_eddy"] == 0)].shape[0] # Assuming equal number of samples per obs and class

        # Determine number of samples that should be included in train and validation set 
        # for each class at each obs. 
        m_train = int(np.ceil(ratios[0] * N_samples))
        #m_val = N_samples - m_train

        #------------------------------------------------------------
        # Pandas group version
        def sample_grouped(df_group, M_train:int):
            #df_group = group
            indices = df_group.index.values
            np.random.shuffle(indices)
            return indices[:M_train]#, df.loc[indices[M_train:]]


        df_grouped = df.groupby(['obs', 'inside_eddy'])
        # df_train = df_grouped.apply(lambda group: group.sample(n=m_train, random_state=42))
        # df_val = df_grouped.apply(lambda group: group.drop(df_train.loc[group.index].index)).reset_index(drop=True)
        train_indices = df_grouped.apply(lambda group: sample_grouped(group, m_train))
        train_indices = np.concatenate(train_indices.values)

        #------------------------------------------------------------
        # For-loop version
        # N_obs = len(np.unique(df["obs"]))
        # train_indices = []

        # for obs in range(N_obs):
        #     for cl in np.unique(df["inside_eddy"]):
        #         group = df[(df["obs"] == obs) & (df["inside_eddy"] == cl)]
        #         indices = group.index.values
        #         np.random.shuffle(indices)
        #         train_indices.extend(indices[:m_train])
        #------------------------------------------------------------

        df_train = df.loc[train_indices]
        df_val = df.drop(train_indices)

        return df_train, df_val

    def create_time_blocks(self, X, y):
        X_blocks, y_blocks = [], []
        for block_index in range(self.n_blocks):
            start = self.block_boundaries[block_index]
            if block_index < self.n_blocks - 1:  
                end = self.block_boundaries[block_index + 1]
                mask = (X["obs"] >= start) & (X["obs"] < end)
            else: 
                mask = (X["obs"] >= start)

            X_block = X[mask]
            y_block = y[mask]

            X_blocks.append(X_block)
            y_blocks.append(y_block)

        return X_blocks, y_blocks
        
    def split(self, X, y):
        
        X_blocks, y_blocks = self.create_time_blocks(X, y)

        skf_blocks = [StratifiedKFold(n_splits=self.n_splits) for _ in range(self.n_blocks)]
        block_splitters = []
        for block_nr in range(self.n_blocks):
            block_splitters.append(skf_blocks[block_nr].split(X_blocks[block_nr], y_blocks[block_nr]))

        for split in range(self.n_splits):
            train_indices = []
            test_indices = []
            for block_nr in range(self.n_blocks):
                splitter = block_splitters[block_nr]
                train_block_indices, test_block_indices = next(splitter)
                train_indices.append(X_blocks[block_nr].iloc[train_block_indices].index.values)
                test_indices.append(X_blocks[block_nr].iloc[test_block_indices].index.values)
            
            train_indices = np.concatenate(train_indices)
            test_indices = np.concatenate(test_indices)
            
            # for train_block_indices, test_block_indices in [self.split_block(block_nr) for block_nr in range(self.n_blocks)]:
            #     train_indices.extend(train_block_indices)
            #     test_indices.extend(test_block_indices)
            yield train_indices, test_indices

    # def split_block(self, block_nr):

    #     for train_index, test_index in self.skf_blocks[block_nr].split(self.X_blocks[block_nr], self.y_blocks[block_nr]):
    #         yield train_index, test_index
    
    def get_n_splits(self, X, y=None, groups=None):
        return self.n_splits

class saver:
    def __init__(self, base_folder, model_type):
        self.time_str = time.strftime('%Y-%m-%d_%H:%M:%S')
        self.folder_path = f"{base_folder}/{model_type}/{self.time_str}/"

    def save_model(self, model):
        os.makedirs(self.folder_path, exist_ok=True)
        joblib.dump(model, f"{self.folder_path}model.joblib")

    def save_hp(self, params:dict, accuracy:float=None):
        os.makedirs(self.folder_path, exist_ok=True)
        with open(f"{self.folder_path}hyperparameters.txt", "w") as f:
            for key, value in params.items():
                f.write(f"{key}: {value}\n")

            if accuracy:
                f.write(f"\n Accuracy on test data: {accuracy}\n")

    def save_hp_tuning_info_to_txt(self, study, train_test_ratio, accuracy:float=None,  cv_folds:int=None, random_state:int=None, timeout:int|float=None):
        with open(f"{self.folder_path}hp_tuning_info.txt", "w") as f:
            f.write("Hyperparameter Tuning Information\n")
            f.write(f'\t N trials: {len(study.trials)}\n')
            f.write('\t Best trial:\n')
            trial = study.best_trial
            f.write(f'\t log-loss: {trial.value}\n') # Check: what does value represent?
            f.write('\t Params:\n')
            for key, value in trial.params.items():
                f.write(f'\t \t {key}: {value}\n')

            if train_test_ratio:
                f.write(f"\n Train-test split ratio: {train_test_ratio}\n")
            if accuracy:
                f.write(f"\n Accuracy on test data: {accuracy}\n")

            if cv_folds:
                f.write(f"\n Cross-validation folds: {cv_folds}\n")
            if random_state:
                f.write(f"\n Random state: {random_state}\n")

            if timeout:
                f.write(f"\n Timeout: {timeout}\n")

    def save_hp_study(self, study):
        os.makedirs(self.folder_path, exist_ok=True)
        joblib.dump(study, f"{self.folder_path}hp_study.joblib")

    def save_fig(self, fig, filename, dpi=300):
        os.makedirs(self.folder_path, exist_ok=True)
        fig.savefig(f"{self.folder_path}{filename}", dpi=300)

    @property
    def folder_path(self):
        return self._folder_path

    @folder_path.setter
    def folder_path(self, value):
        self._folder_path = value
    

# Function to get accuracy of a model 
def get_accuracy(trained_model, X_test, Y_test):
    y_pred = trained_model.predict(X_test)
    accuracy = np.mean(y_pred == Y_test)
    return accuracy

# Function to perform grid search for hyperparameter tuning, by just training on train data and 
# getting accuracy based on test data. Intended for large datasets in which train data is 
# representative enough of overall data distribution and cross-validation is computationally too expensive.
def grid_search(model_constructor, X_train, Y_train, X_test, Y_test, param_grid:dict):
    best_score = -np.inf
    best_params = None
    best_model = None

    for params in ParameterGrid(param_grid):
        model, accuracy = get_accuracy(
            model_constructor,
            X_train, Y_train,
            X_test, Y_test,
            hyperparameters=params
        )
        if accuracy > best_score:
            best_score = accuracy
            best_params = params
            best_model = model
    return best_model,best_params, best_score


# Function to get the accuracy the model for a range of hyperparameter values, while keeping other hyperparameters constant.
def get_accuracy_hyperparameter(model_constructor, X_train, Y_train, X_test, Y_test, hp_range:dict, hp_default:dict):
    hp_values = list(hp_range.values())[0]
    hp_name = list(hp_range.keys())[0]

    accuracy_values = np.zeros_like(hp_values, dtype=float)

    for i, hp_value in enumerate(hp_values):
        params = hp_default.copy()
        params[hp_name] = hp_value
        _, accuracy_values[i] = get_accuracy(
            model_constructor,
            X_train, Y_train,
            X_test, Y_test,
            hyperparameters=params
        )

    return accuracy_values

def acc_hyperparameter_plot(ax, hp_name, hp_values, acc_values, hp_default:dict=None):
    ax.plot(hp_values, acc_values, marker='o')
    ax.set_xlabel(hp_name)
    ax.set_ylabel('Test Accuracy')

    #if hp_default:
