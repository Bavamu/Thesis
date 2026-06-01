import dask.dataframe as dd
import pandas as pd
import os
import numpy as np
import joblib
import time

from sklearn.model_selection import ParameterGrid
from sklearn.model_selection import train_test_split as sk_train_test_split

n_jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
np.random.seed(42) # Set random seed for reproducibility
'''
Class with methods to split data into train and validation sets. 
The 'train_validation_split_equal_class' method splits the data into train and validation sets with equal inside eddy class observations. However, it does not guarantee the number of samples at each time is the same in train and validation set. The 'train_validation_split_equalTime' method splits the data into train and validation sets, in which the number of samples per class is the same at each observation. The 'split' method calls either of the two methods based on the specified sampling strategy.
'''
class splitter:
    # Function to split data into train and test set with equal inside eddy class observation.
    @classmethod
    def train_test_split_equal_class(cls, df, ratios:list):
        train_frac, val_frac = ratios
        df_train, df_val = sk_train_test_split(df, test_size=val_frac, random_state=42, stratify=df['inside_eddy'])
        X_train = df_train.drop(columns=["inside_eddy"])
        X_val = df_val.drop(columns=["inside_eddy"])
        Y_train = df_train['inside_eddy'].astype("int64")
        Y_val = df_val['inside_eddy'].astype("int64")
        return X_train, X_val, Y_train, Y_val

    # Function to split data into train and test sets, in which the number of samples per class is the same at each observation. 
    @classmethod
    def train_test_split_equal_class_per_time(cls, df:pd.DataFrame, ratios:list):
        def sample_grouped(df_group, M_train:int):
            #df_group = group
            #indices = df_group.index.values
            indices = df_group.index.to_numpy(copy=True)
            np.random.shuffle(indices)
            return indices[:M_train]

        # Count the number of samples per class per observation
        N_samples = df[(df["obs"] == 0) & (df["inside_eddy"] == 0)].shape[0] # Assuming equal number of samples per obs and class

        # Determine number of samples that should be included in train and test set 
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
    
    @classmethod
    def split(cls, df, ratios:list, sampling_strategy:str):
        if sampling_strategy == "equal class":
            return cls.train_test_split_equal_class(df, ratios)
        elif sampling_strategy == "equal class per time":
            return cls.train_test_split_equal_class_per_time(df, ratios)
        else:
            raise ValueError(f"Invalid sampling strategy: {sampling_strategy}. Please choose either 'equal class' or 'equal class per time'.")

#------------------------------------------------------------------------------------------------------
# class StratifiedKFoldPerTime:
#     def __init__(self, n_splits, random_state=42):
#         self.n_splits = n_splits
#         self.random_state = random_state
#         np.random.seed(self.random_state) # Set random seed for reproducibility

#     def get_fold_indices(self, X, Y): 
#         def sample_grouped(df_group, M_train:int):
#             #df_group = group
#             indices = df_group.index.values
#             np.random.shuffle(indices)
#             return indices[:M_train]

#         # Count the number of samples per class per observation
#         N_samples = Y[(X["obs"] == 0) & (Y["inside_eddy"] == 0)].shape[0] # Assuming equal number of samples per obs and class

## Functions for model training, hyperparameter tuning and validation
class TemporalStratifiedKFold:
    def __init__(self, n_splits, random_state=42):
        self.n_splits = n_splits
        self.random_state = random_state
        np.random.seed(self.random_state) # Set random seed for reproducibility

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

# Note: root_folder should be a Path object pointing to the root folder of the project.
class folderManager:
    def __init__(self, root_folder, ml_task:str,  model_type:str, regrid:bool, sampling_strategy:str):
        self.time_str = time.strftime('%Y-%m-%d_%H_%M_%S')
        results_folder = root_folder / "Results/"

        assert ml_task in ["Classification", "Clustering"], "Invalid machine learning task. Please choose either 'Classification' or 'Clustering'."

        regrid_folder = "Regridded" if regrid else "NotRegridded"

        if sampling_strategy == "equal class":
            self.sampling_strategy = "EqualClass"
        elif sampling_strategy == "equal class per time":
             self.sampling_strategy = "EqualClassPerTime"

        #self._base_folder = f"{results_folder}{ml_task}/{model_type}/{regrid_folder}/{self.sampling_strategy}/"
        self._base_folder = results_folder / ml_task / model_type / regrid_folder / self.sampling_strategy 

        # If no model name is specified in the methods to save a single model, the name of the model will be the time at which the MLModelSaver class is instantiated. This ensures that the model name is unique and that models are not overwritten when saving multiple models with the same name.
        self.model_default_name = time.strftime('%Y-%m-%d_%H_%M_%S') 

    def single_model_folder(self, model_name:str=None, add_to_name:str=None):
        if model_name is None:
            model_name = self.model_default_name
        if add_to_name:
            model_name = f"{model_name}_{add_to_name}"
        save_path = self._base_folder / "trained_models" / model_name
        return save_path
    
    def hp_tuning_folder(self, cv_strategy:str, add_to_name:str=None):
        if self.sampling_strategy == "equal class":
            assert (cv_strategy == "") or (cv_strategy == "StratifiedKFold"), "When using equal class sampling, either set cv_strategy to empty string or to 'StratifiedKFold'."
        elif self.sampling_strategy == "equal class per time": 
            assert cv_strategy != "", "Please specify CV strategy when using equal class per time sampling."
        
        return self._base_folder / "hp_tuning" / f"{cv_strategy}_{add_to_name}"
    # Method to save a single trained model. 
    def save_model(self, model):
        joblib.dump(model, f"{self.save_path}model.joblib")

    # Methods to save a single trained model's hyperparameters to txt. 
    def save_model_hp(self, params:dict, accuracy:float=None, model_name:str=None):
        with open(f"{self.save_path}hyperparameters.txt", "w") as f:
            for key, value in params.items():
                f.write(f"{key}: {value}\n")
            if accuracy:
                f.write(f"\n Accuracy on test data: {accuracy}\n")

    def save_optuna_hp_tuning_info(self, study, train_test_ratio, accuracy:float=None,  cv_folds:int=None, random_state:int=None, timeout:int|float=None):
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

    def save_optuna_hp_study(self, study):
        os.makedirs(self.folder_path, exist_ok=True)
        joblib.dump(study, f"{self.folder_path}hp_study.joblib")

    def save_fig(self, fig, filename, dpi=300):
        os.makedirs(self.folder_path, exist_ok=True)
        fig.savefig(f"{self.folder_path}{filename}", dpi=300)

    @property
    def base_folder(self):
        return self._base_folder

    @base_folder.setter
    def base_folder(self, value):
        self._base_folder = value
    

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

def get_SHAP_background_dataset(X_test, Y_test, n_samples_per_class):
    def group_sample(df_group, n): # Function to sample one random observation per obs (for each class) 
            indices = df_group.index.to_numpy(copy=True) 
            rand_ind = np.random.randint(n, size=(1))
            return indices[rand_ind[0]]

    df = X_test.copy()
    df["inside_eddy"] = Y_test

    # Count the number of samples per class per observation
    N = df[(df["obs"] == 0) & (df["inside_eddy"] == 0)].shape[0]

    indices = np.zeros((3, n_samples_per_class), dtype=int)

    for cl in range(3):
        df_grouped = df[df.inside_eddy == cl].groupby(by=["obs"])
        ind = df_grouped.apply(lambda group: group_sample(group, N))

        indices[cl] = ind[np.random.choice(range(381), size=(n_samples_per_class), replace=False)].values

    indices = indices.flatten()

    df_bg = df.loc[indices] # df of samples in background
    df_test = df.drop(indices)

    X_bg = df_bg.drop(columns=["inside_eddy"])
    X_tst = df_test.drop(columns=["inside_eddy"])
    Y_bg = df_bg['inside_eddy'].astype("int64")
    Y_tst = df_test['inside_eddy'].astype("int64")

    return X_bg, X_tst, Y_bg, Y_tst