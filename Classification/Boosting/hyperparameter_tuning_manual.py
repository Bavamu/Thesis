# In this script we define a trainer that trains an XGBoost boosting algorithm using CV, but stores the accuracy and the evaluation metric for each number of trees during training.  
import os
import pandas as pd
import numpy as np

import sys
sys.path.insert(1, '/nethome/6281281/Thesis/Classification')
from functions_ml import train_test_split, TemporalStratifiedKFold
sys.path.insert(1, '/nethome/6281281/Thesis/')
from functions import load_obs_dataset

import xgboost as xgb
from sklearn.model_selection import StratifiedKFold
from joblib import Parallel, delayed

default_trained = False

class BoostingTrainer:
        def __init__(self, n_trees, fixed_hyperparameters, X_train, Y_train, variables, **kwargs):
                self.n_trees = n_trees
                self.fixed_hyperparameters = fixed_hyperparameters

                #self.clf = XGBClassifier(**self.fixed_hyperparameters)

                if "cv_parameters" in kwargs:
                        cv_parameters = kwargs["cv_parameters"]

                        self.cv_folds = cv_parameters["k_folds"]
                        self.cv_type = cv_parameters["type"]
                        self.cv_random_state = cv_parameters.get("random_state", 42)

                        if self.cv_type == "StratifiedKFold":
                                self.cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.cv_random_state)
                        elif self.cv_type == "TemporalStratifiedKFold":
                                self.cv = TemporalStratifiedKFold(n_splits=self.cv_folds, random_state=self.cv_random_state)
                                self.cv.get_block_indices(X_train)

                        self.cv_split_iterator = self.cv.split(X_train, Y_train)
                
                self.n_jobs_cv = kwargs.get("n_jobs_cv", 1)
                self.fixed_hyperparameters["nthread"] = kwargs.get("n_jobs_xgb", -1)

                self.dtrain = self.data_to_dmatrix(X_train[variables], Y_train)
                        
        def data_to_dmatrix(self, X, Y):
                return xgb.DMatrix(X.values, label=Y.values)
        
        def accuracy_metric(self, predt, dmatrix):
                # predt is the predicted probabilities for each class, shape (n_samples, n_classes)
                y_true = dmatrix.get_label()
                # Class prediction is the class with the highest predicted probability for each sample
                y_pred = np.argmax(predt, axis=1)  # CHeck
                acc = (y_pred == y_true).mean()
                return "accuracy", float(acc)

        def train_model(self, train_idx, test_idx):
                evals_result = {}
                booster = xgb.train(
                                self.fixed_hyperparameters,
                                self.dtrain.slice(train_idx),
                                num_boost_round=self.n_trees,
                                evals=[(self.dtrain.slice(train_idx), "train"), (self.dtrain.slice(test_idx), "test")],
                                custom_metric=self.accuracy_metric,
                                evals_result=evals_result,
                                verbose_eval=False,
                                #n_jobs=self.n_jobs_xgb
                                )
        
                # evals_result is a dictionary with two keys; "train" and "test", each containing an ordered dictionary with keys corresponding to the evaluation metrics (e.g., "mlogloss" and "accuracy") and values being lists of metric values for each boosting round.

                for k in evals_result.keys():
                        for metric in evals_result[k].keys():
                                evals_result[k][metric] = np.array(evals_result[k][metric])
                
                return booster, evals_result

        def cv_train_models(self):
                self.cv_models = []
                cv_train_metric, cv_test_metric, cv_train_acc, cv_test_acc = [], [], [], []

                for train_idx, test_idx in self.cv_split_iterator:
                        booster, evals_result = self.train_model(train_idx, test_idx)
                        self.cv_models.append(booster)
                        cv_train_metric.append(evals_result["train"]["mlogloss"])
                        cv_test_metric.append(evals_result["test"]["mlogloss"])
                        cv_train_acc.append(evals_result["train"]["accuracy"])
                        cv_test_acc.append(evals_result["test"]["accuracy"])
                
                # Stack the results into arrays of shape (n_folds, n_trees)
                self.cv_train_metric = np.vstack(cv_train_metric)
                self.cv_test_metric = np.vstack(cv_test_metric)
                self.cv_train_accuracies = np.vstack(cv_train_acc)
                self.cv_test_accuracies = np.vstack(cv_test_acc)

        # Parallelized version of cv_train_models made by Copilot.       
        def cv_train_models_parallel(self):
                self.cv_models = []
                cv_train_metric, cv_test_metric, cv_train_acc, cv_test_acc = [], [], [], []

                def train_one_fold(train_idx, test_idx):
                        booster, evals_result = self.train_model(train_idx, test_idx)
                        return booster, evals_result["train"]["mlogloss"], evals_result["test"]["mlogloss"], evals_result["train"]["accuracy"], evals_result["test"]["accuracy"]

                results = Parallel(n_jobs=self.n_jobs_cv)(
                        delayed(train_one_fold)(train_idx, test_idx)
                        for train_idx, test_idx in self.cv_split_iterator
                )

                for booster, train_metric, test_metric, train_acc, test_acc in results:
                        self.cv_models.append(booster)
                        cv_train_metric.append(train_metric)
                        cv_test_metric.append(test_metric)
                        cv_train_acc.append(train_acc)
                        cv_test_acc.append(test_acc)

                self.cv_train_metric = np.vstack(cv_train_metric)
                self.cv_test_metric = np.vstack(cv_test_metric)
                self.cv_train_accuracies = np.vstack(cv_train_acc)
                self.cv_test_accuracies = np.vstack(cv_test_acc)


        ## Attempted parallel CV training. 
        # def cv_train_models(self):
        #         def cv_train(train_idx, test_idx):
        #                 evals_result = {}
        #                 booster = xgb.train(
        #                                 self.fixed_hyperparameters,
        #                                 self.dtrain.slice(train_idx),
        #                                 num_boost_round=self.n_trees,
        #                                 evals=[(self.dtrain.slice(test_idx), "test")],
        #                                 custom_metric=self.accuracy_metric,
        #                                 evals_result=evals_result,
        #                                 verbose_eval=False,
        #                                 )
        #                 return booster, evals_result

        #         cv_iterator = self.cv.split(X_train, Y_train)
        #         self.models, self.cv_results = Parallel(n_jobs=-1)(
        #                                         delayed(cv_train)(train_idx, test_idx) 
        #                                         for train_idx, test_idx in cv_iterator 
        #                                 )
                
        #         print(self.cv_results)

        # def cv_evaluate_models(self, X_train, Y_train):
        #         self.cv_scores = np.zeros((len(self.cv_models), self.n_trees))
        #         self.cv_accuracies = np.zeros((len(self.cv_models), self.n_trees))

        #         cv_iterator = self.cv.split(X_train, Y_train)

        #         def evaluate_fold(i, model, test_idx):
        #                 X_test, y_test = X_train.iloc[test_idx], Y_train.iloc[test_idx]
        #                 return self.evaluate_model(model, X_test, y_test)
                
        #         results = Parallel(n_jobs=-1)(
        #                 delayed(evaluate_fold)(i, model, next(cv_iterator)[1]) 
        #                 for i, model in enumerate(self.cv_models)
        #         )
                
        #         for i, (scores, accuracies) in enumerate(results):
        #                 self.cv_scores[i] = scores
        #                 self.cv_accuracies[i] = accuracies


        def get_cv_accuracies(self, type="test"):
                if type == "test":
                        return self.cv_test_accuracies
                else:
                        return self.cv_train_accuracies

        def get_cv_eval_metric(self, type="test"):
                if type == "test":
                        return self.cv_test_metric
                else:
                        return self.cv_train_metric
        
        def get_mean_cv_accuracy(self, type="test"):
                if type == "test":
                        return np.mean(self.cv_test_accuracies, axis=0)
                else:
                        return np.mean(self.cv_train_accuracies, axis=0)

        def get_mean_cv_eval_metric(self, type="test"):
                if type == "test":
                        return np.mean(self.cv_test_metric, axis=0)
                else:
                        return np.mean(self.cv_train_metric, axis=0)

# Function which trains boosting models for different values of the same hyperparameter.  
def tune_hyperparameter(results_folder, hp_name, hp_values, N_trees, fixed_hp, cv_par, X_train, Y_train, variables):
    
    nr_of_trees = np.arange(1, N_trees + 1, 1)

    for hp_val in hp_values:
        hp_fixed = fixed_hp.copy()
        hp_fixed[hp_name] = hp_val

        # Check if hyperparameters model correspond to default values (only train default model once)
        default_model = True if hp_fixed == fixed_hp else False
        global default_trained
        if default_model and (default_trained == False):
                default_trained = True
        elif default_model and (default_trained == True):
                print("Default model already trained, skipping training for default hyperparameter values.")
                continue

        trainer = BoostingTrainer(N_trees, hp_fixed, X_train, Y_train, variables, cv_parameters=cv_par, n_jobs_xgb=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))

        trainer.cv_train_models()

        eval_metric_train_mean = trainer.get_mean_cv_eval_metric(type="train")
        eval_metric_test_mean = trainer.get_mean_cv_eval_metric(type="test")
        acc_train_mean = trainer.get_mean_cv_accuracy(type="train")
        acc_test_mean = trainer.get_mean_cv_accuracy(type="test")

        df_train = pd.DataFrame({"eval_metric": eval_metric_train_mean, "accuracy": acc_train_mean}, index=nr_of_trees)
        df_test = pd.DataFrame({"eval_metric": eval_metric_test_mean, "accuracy": acc_test_mean}, index=nr_of_trees)
        
        if default_model:
                df_train.to_csv(os.path.join(results_folder, f"mean_cv_train_evalMet_and_acc_default.csv"))
                df_test.to_csv(os.path.join(results_folder, f"mean_cv_test_evalMet_and_acc_default.csv"))
        else:
                df_train.to_csv(os.path.join(results_folder, f"mean_cv_train_evalMet_and_acc_{hp_name}={hp_val}.csv"))
                df_test.to_csv(os.path.join(results_folder, f"mean_cv_test_evalMet_and_acc_{hp_name}={hp_val}.csv"))

def save_fixed_hp(results_folder, fixed_hp, cv_parameters):
        file_path = os.path.join(results_folder, f"fixed_hyperparameters.txt")
        with open(file_path, "w") as f:
                f.write("DEFAULT HYPERPARAMETERS\n")
                for key, value in fixed_hp.items():
                        f.write(f'\t {key}: {value}\n')
                
                f.write("CROSS-VALIDATION SETTINGS\n")
                for key, value in cv_parameters.items():
                        f.write(f'\t {key}: {value}\n')

def results_folder(model_type:str, regrid:bool, sampling_strategy:str, pca = False, cv_strategy="", test=False):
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
        return f"{results_folder}{model_type}/{regrid_folder}{sampling_folder}TEST_Hyperparameter_tuning/"
    else:
        return f"{results_folder}{model_type}/{regrid_folder}{sampling_folder}Hyperparameter_tuning/"

if __name__ == '__main__':
        #------------------------------------------------------------------------------------------------------
        ### Settings
        test = False

        ## Dataset 
        regridded = True
        sampling_strategy = 'equal class' # 'equal class' or 'equal class per time'
        pca = False

        variables = ['conservative_temperature', 'absolute_salinity', 'zoo_meso', 'zoo_micro', 'alka', 'Fe_big', 'CaCO3', 'CHL', 'dia_chl', 'dia_Fe','DIC', 'DOC', 'dia_Si', 'Fe', 'GOC', 'GSI', 'CHL_nano', 'nanophyto_Fe', 'NH4', 'NO3', 'PP', 'O2', 'PAR', 'PH', 'dia', 'phyto', 'nanophyto', 'PO4', 'POC', 'Fe_small']
        #variables = ['conservative_temperature', 'absolute_salinity']

        ## Machine learning
        # Cross-validation
        cv_parameters = {
                        "k_folds": 4,
                        "type": "StratifiedKFold", #"StratifiedKFold" or "TemporalStratifiedKFold"
                        "random_state": 42
                        }

        # Train-test split
        train_test_ratio = (0.75, 0.25)
        
        # Boosting settings 
        # Parameter below corresponds to default values hyperparameters. 
        fixed_hyperparameters = {
                                                        'objective': 'multi:softprob',
                                                        'num_class': 3,
                                                        'eval_metric': 'mlogloss',
                                                        'max_depth': 10,
                                                        'colsample_bytree': 0.8,
                                                        'eta': 0.1,
                                                        'reg_lambda': 1,
                                                        "tree_method": "hist",  # use "gpu_hist" if available
                                                        "random_state": 42,
                                                        }
        n_trees = 5000 if not test else 5 
        n_jobs_xgb = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))

        #------------------------------------------------------------------------------------------------------
        ### Data preprocessing

        df = load_obs_dataset(regrid=regridded, sampling_strategy=sampling_strategy, date="2020-01-01", pca=pca)

        if test:
                if cv_parameters["type"] == "StratifiedKFold":
                        df = df.sample(n=100, random_state=42)
                # To test temporal k-fold, select only first 40 obs and randomly sample 4 samples per obs and eddy class (n = 12, m_train = 3, m_val = 1)
                elif cv_parameters["type"] == "TemporalStratifiedKFold":
                        df = df[df["obs"] < 40]
                        df = df.groupby(["obs", "inside_eddy"]).sample(n=4)

        if cv_parameters["type"] == "StratifiedKFold":
                X_train, X_val, Y_train, Y_val = train_test_split(df, train_test_ratio)
        elif cv_parameters["type"] == "TemporalStratifiedKFold":
                X_train, X_val, Y_train, Y_val = TemporalStratifiedKFold.train_validation_split(df, train_test_ratio)

        del df

        #------------------------------------------------------------------------------------------------------
        
        res_folder = results_folder(model_type='XGBoost', regrid=regridded, sampling_strategy=sampling_strategy, pca=pca, cv_strategy=cv_parameters["type"], test=test)
        os.makedirs(res_folder, exist_ok=True)
        
        ###  One hyperparameter
        #     tune_hyperparameter(res_folder, hp_name="reg_lambda", hp_values=[0], N_trees=n_trees, fixed_hp=fixed_hyperparameters, cv_par=cv_parameters, X_train=X_train[variables], Y_train=Y_train)
        #     save_fixed_hp(res_folder, fixed_hyperparameters, cv_parameters)

        ### Multiple hyperparameters
        ## Note that below, we exclude eta = 0.1 and reg_lambda = 1, because these are the same as model max_depth = 10
        for hp_name, hp_values in zip(["max_depth", "eta", "reg_lambda"], [[6, 8, 10, 15, 20], [0.01, 0.05, 0.1, 0.5], [0, 1, 5, 10]]):
                tune_hyperparameter(res_folder, hp_name=hp_name, hp_values=hp_values, N_trees=n_trees, fixed_hp=fixed_hyperparameters, cv_par=cv_parameters, X_train=X_train, Y_train=Y_train, variables=variables)

        save_fixed_hp(res_folder, fixed_hyperparameters, cv_parameters)
