import dask.dataframe as dd
import pandas as pd
import os
import numpy as np
import joblib
import time

from sklearn.model_selection import ParameterGrid
from sklearn.model_selection import train_test_split as sk_train_test_split

n_jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
#print(f"Using n_jobs = {n_jobs} for parallel processing.")

#------------------------------------------------------------------------------------------------------
## Functions for data preprocessing and train-test split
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


def train_test_split(df, ratios:list):
    if len(ratios) == 2:
        train_frac, val_frac = ratios
        df_train, df_val = sk_train_test_split(df, test_size=val_frac, random_state=42, stratify=df['inside_eddy'])
        X_train = df_train.drop(columns=["inside_eddy"])
        X_val = df_val.drop(columns=["inside_eddy"])
        Y_train = df_train['inside_eddy'].astype("int64")
        Y_val = df_val['inside_eddy'].astype("int64")
        return X_train, X_val, Y_train, Y_val
    elif len(ratios) == 3:
        train_frac, test_frac, val_frac = ratios
        df_train, df_temp = sk_train_test_split(df, test_size=test_frac, random_state=42, stratify=df['inside_eddy'])
        relative_test_frac = test_frac / (test_frac + val_frac)
        df_val, df_test = sk_train_test_split(df_temp, test_size=relative_test_frac, random_state=42, stratify=df_temp['inside_eddy'])
        X_train = df_train.drop(columns=["inside_eddy"])
        X_val = df_val.drop(columns=["inside_eddy"])
        Y_train = df_train['inside_eddy'].astype("int64")
        Y_val = df_val['inside_eddy'].astype("int64")
        X_test = df_test.drop(columns=["inside_eddy"])
        Y_test = df_test['inside_eddy'].astype("int64")
        return X_train, X_val, X_test, Y_train, Y_val, Y_test
    else:
        raise ValueError("ratios must be of length 2 or 3.")

def load_preprocessed_data(folder_path:str):
    X_train = pd.read_parquet(os.path.join(folder_path, 'X_train.parquet'))
    X_test = pd.read_parquet(os.path.join(folder_path, 'X_test.parquet'))
    Y_train = pd.read_parquet(os.path.join(folder_path, 'Y_train.parquet'))
    Y_test = pd.read_parquet(os.path.join(folder_path, 'Y_test.parquet'))
    return X_train, X_test, Y_train, Y_test

#------------------------------------------------------------------------------------------------------
## Functions for model training, hyperparameter tuning and validation

class TemporalStratifiedKFold:
    def __init__(self, n_splits, random_state=42):
        self.n_splits = n_splits
        self.random_state = random_state
        np.random.seed(self.random_state) # Set random seed for reproducibility

    @classmethod
    def train_validation_split(cls, df:pd.DataFrame, ratios:list):
        def sample_grouped(df_group, M_train:int):
            #df_group = group
            indices = df_group.index.values
            np.random.shuffle(indices)
            return indices[:M_train]

        # Count the number of samples per class per observation
        N_samples = df[(df["obs"] == 0) & (df["inside_eddy"] == 0)].shape[0] # Assuming equal number of samples per obs and class

        # Determine number of samples that should be included in train and validation set 
        # for each class at each obs. 
        m_train = int(np.ceil(ratios[0] * N_samples))

        df_grouped = df.groupby(['obs', 'inside_eddy'])
        train_indices = df_grouped.apply(lambda group: sample_grouped(group, m_train))
        train_indices = np.concatenate(train_indices.values)

        df_train = df.loc[train_indices]
        df_val = df.drop(train_indices)

        X_train = df_train.drop(columns=["inside_eddy"])
        X_val = df_val.drop(columns=["inside_eddy"])
        Y_train = df_train['inside_eddy'].astype("int64")
        Y_val = df_val['inside_eddy'].astype("int64")

        return X_train, X_val, Y_train, Y_val

    def get_block_indices(self, X):
        X = X.reset_index(drop=True) # Ensure indices are from 0 to len(X)-1

        obs = np.unique(X["obs"].values)
        N_obs = len(obs)

        block_size = N_obs // self.n_splits
        if len(obs) % self.n_splits != 0:
            print(f"Warning: block size {block_size} does not result in an integer number of time blocks for {len(obs)} obs. \n \
                  The last time block has an additional number of {N_obs - block_size * self.n_splits} observations.")

        # Get array with lower boundary (in terms of obs) of each time block. 
        block_boundaries = np.arange(0, obs[-1], block_size)

        block_indices = []
        for b in range(self.n_splits):
            start = block_boundaries[b]

            if b < self.n_splits - 1:
                stop = block_boundaries[b + 1]
                indices = X[(X["obs"] >= start) & (X["obs"] < stop)].index.values
#             X_bl = X.loc[mask]

            else:
                indices = X[X["obs"] >= start].index.values

            block_indices.append(indices)

        self.block_indices = block_indices
        self.block_numbers = np.arange(0, self.n_splits, 1, dtype=int)
        
    def split(self, X, y, groups=None):

        if not hasattr(self, 'block_indices'):
            raise Exception("Block indices not computed. Call get_block_indices(X) before calling split(X, y).")

        for test in range(self.n_splits):
            train = self.block_numbers[self.block_numbers != test]
            train_indices = np.concatenate([self.block_indices[i] for i in train])
            test_indices = self.block_indices[test]

            yield train_indices, test_indices

    # def split_block(self, block_nr):

    #     for train_index, test_index in self.skf_blocks[block_nr].split(self.X_blocks[block_nr], self.y_blocks[block_nr]):
    #         yield train_index, test_index
    
    def get_n_splits(self, X, y=None, groups=None):
        return self.n_splits

class MLModelSaver:
    def __init__(self, model_type:str, regrid:bool, sampling_strategy:str,  pca = False, cv_strategy:str="", test=False):
        self.time_str = time.strftime('%Y-%m-%d_%H:%M:%S')
        results_folder = '/nethome/6281281/Thesis/Results/Classification/'

        regrid_folder = "Regridded" if regrid else "NotRegridded"
        if pca:
            regrid_folder += "_PCA/"
        else:
            regrid_folder += "/"
        if sampling_strategy == "equal class":
            assert (cv_strategy == "") or (cv_strategy == "StratifiedKFold"), "When using equal class sampling, either set cv_strategy to empty string or to 'StratifiedKFold'."
            sampling_folder = "EqualClass/"
        elif sampling_strategy == "equal class per time": 
            assert cv_strategy != "", "Please specify CV strategy when using equal class per time sampling."
            sampling_folder = f"EqualClassPerTime/{cv_strategy}/"
        if test:
            self.folder_path = f"{results_folder}{model_type}/{regrid_folder}{sampling_folder}TEST_{self.time_str}/"
        else:
            self.folder_path = f"{results_folder}{model_type}/{regrid_folder}{sampling_folder}{self.time_str}/"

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

            if "cv_accuracy" in study.best_trial.user_attrs:
                f.write(f"\n Mean cross-validation accuracy: {study.best_trial.user_attrs["cv_accuracy"]}\n")  
            if accuracy:
                f.write(f"\n Accuracy model on test data: {accuracy}\n")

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
