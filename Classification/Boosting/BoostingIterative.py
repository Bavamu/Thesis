# Script to train a boosting classifier given a specific set of hyperparameters.
import os
import pandas as pd
import numpy as np

import sys
sys.path.insert(1, '/nethome/6281281/Thesis/Classification')
from functions_ml import train_test_split,  get_accuracy, saver, TemporalStratifiedKFold

import xgboost as xgb
from sklearn.model_selection import StratifiedKFold
from joblib import Parallel, delayed

class BoostingTrainer:
        def __init__(self, n_trees, fixed_hyperparameters, X_train, Y_train, **kwargs):
                self.n_trees = n_trees
                self.fixed_hyperparameters = fixed_hyperparameters

                #self.clf = XGBClassifier(**self.fixed_hyperparameters)

                if "cv_parameters" in kwargs:
                        cv_parameters = kwargs["cv_parameters"]

                        self.cv_folds = cv_parameters["k_folds"]
                        self.cv_type = cv_parameters["type"]
                        self.cv_random_state = cv_parameters.get("random_state", 42)

                        match self.cv_type:
                                case "stratified_kfold": self.cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.cv_random_state)
                                case "temporal_stratified_kfold": self.cv = TemporalStratifiedKFold(n_splits=self.cv_folds, random_state=self.cv_random_state)

                        self.cv_split_iterator = self.cv.split(X_train, Y_train)
                
                self.n_jobs_cv = kwargs.get("n_jobs_cv", -1)
                #self.n_jobs_xgb = kwargs.get("n_jobs_xgb", 1)
                self.fixed_hyperparameters["nthread"] = kwargs.get("n_jobs_xgb", 1)

                self.dtrain = self.data_to_dmatrix(X_train, Y_train)
                        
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

  
if __name__ == "__main__":
        # Test
        load_folder = '/nethome/6281281/Thesis/Data/Observations/Test/'
        #variables = ['conservative_temperature', 'absolute_salinity', 'zoo_meso', 'zoo_micro', 'alka', 'Fe_big', 'CaCO3', 'CHL', 'dia_chl', 'dia_Fe','DIC', 'DOC', 'dia_Si', 'Fe', 'GOC', 'GSI', 'CHL_nano', 'nanophyto_Fe', 'NH4', 'NO3', 'PP', 'O2', 'PAR', 'PH', 'dia', 'phyto', 'nanophyto', 'PO4', 'POC', 'Fe_small']
        variables = ['conservative_temperature', 'absolute_salinity']
        df = pd.read_parquet(os.path.join(load_folder, 'obs_test_2019-01-01.parquet')).iloc[:1000]
        train_test_ratio = (0.75, 0.25)
        X_train, X_val, Y_train, Y_val = train_test_split(df, train_test_ratio)

        #---------------------------------------------------------------------------------------
        ## Settings
        n_trees = 100
        k_folds = 4

        # Add fixed hyperparameters
        fixed_hyperparameters = {
                                'objective': 'multi:softprob',
                                'num_class': 3,
                                'eval_metric': 'mlogloss',
                                'max_depth': 6,
                                'colsample_bytree': 0.8,
                                'eta': 0.01,
                                'reg_lambda': 1,
                                "tree_method": "hist",  # use "gpu_hist" if available
                                "random_state": 42,
                                }

        cv_parameters = {
                        "k_folds": k_folds,
                        "type": "stratified_kfold",
                        "random_state": 42
                        }

        #---------------------------------------------------------------------------------------
        trainer = BoostingTrainer(n_trees, fixed_hyperparameters, X_train[variables], Y_train, cv_parameters=cv_parameters, n_jobs_cv=k_folds, n_jobs_xgb=4)

        trainer.cv_train_models()

        # trainer = BoostingTrainer(n_trees, fixed_hyperparameters, X_train[variables], Y_train, cv_parameters=cv_parameters)

        # trainer.cv_train_models()

        ## Test
        import matplotlib.pyplot as plt

        # Test evaluation metric
        eval_metric_train_mean = trainer.get_mean_cv_eval_metric(type="train")
        eval_metric_test_mean = trainer.get_mean_cv_eval_metric(type="test")

        fig, axs = plt.subplots(1, 2, figsize=(12, 5))
        for ax in axs:
                ax.set_xlabel('Number of Trees')
                ax.set_ylabel('Log Loss') 
        
        for m in range(trainer.cv_train_metric.shape[0]):
                axs[0].plot(range(1, trainer.n_trees + 1), trainer.cv_train_metric[m], label=f'Model {m+1}')
                axs[1].plot(range(1, trainer.n_trees + 1), trainer.cv_test_metric[m], label=f'Model {m+1}')

        axs[0].set_title('Train Log Loss')
        axs[1].set_title('Test Log Loss')
        axs[0].plot(range(1, trainer.n_trees + 1), eval_metric_train_mean, label='Mean Train', color='black', linestyle='--')
        axs[1].plot(range(1, trainer.n_trees + 1), eval_metric_test_mean, label='Mean Test', color='black', linestyle='--')
        axs[1].legend()
        fig.tight_layout()
        fig.savefig('/nethome/6281281/Thesis/boosting_eval_metric_over_trees.png', dpi=300)

        # Test accuracy
        acc_train_mean = trainer.get_mean_cv_accuracy(type="train")
        acc_test_mean = trainer.get_mean_cv_accuracy(type="test")

        fig, axs = plt.subplots(1, 2, figsize=(12, 5))
        for ax in axs:
                ax.set_xlabel('Number of Trees')
                ax.set_ylabel('Accuracy') 
        
        for m in range(trainer.cv_train_metric.shape[0]):
                axs[0].plot(range(1, trainer.n_trees + 1), trainer.cv_train_accuracies[m], label=f'Model {m+1}')
                axs[1].plot(range(1, trainer.n_trees + 1), trainer.cv_test_accuracies[m], label=f'Model {m+1}')

        axs[0].set_title('Train Accuracy')
        axs[1].set_title('Test Accuracy')

        axs[0].plot(range(1, trainer.n_trees + 1), acc_train_mean, label='Mean', color='black', linestyle='--')
        axs[1].plot(range(1, trainer.n_trees + 1), acc_test_mean, label='Mean', color='black', linestyle='--')
        axs[1].legend()
        fig.tight_layout()
        fig.savefig('/nethome/6281281/Thesis/boosting_accuracy_over_trees.png', dpi=300)
