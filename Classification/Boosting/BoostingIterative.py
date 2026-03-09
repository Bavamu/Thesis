# Script to train a boosting classifier given a specific set of hyperparameters.
import os
import pandas as pd
import numpy as np

import sys
sys.path.insert(1, '/nethome/6281281/Thesis/Classification')
from functions_ml import train_test_split,  get_accuracy, saver

from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, TemporalStratifiedKFold

class BoostingTrainer:
        def __init__(self, fixed_hyperparameters, **kwargs):
                self.n_trees = fixed_hyperparameters['n_estimators']
                self.fixed_hyperparameters = fixed_hyperparameters

                if "cv_parameters" in kwargs:
                        cv_parameters = kwargs["cv_parameters"]

                        self.cv_folds = cv_parameters["k_folds"]
                        self.cv_type = cv_parameters["type"]
                        self.cv_random_state = cv_parameters.get("random_state", 42)

                        match self.cv_type:
                                case "stratified_kfold": self.cv = StratifiedKFold(n_splits=self.cv_folds, random_state=self.cv_random_state)
                                case "temporal_stratified_kfold": self.cv = TemporalStratifiedKFold(n_splits=self.cv_folds, random_state=self.cv_random_state)

        def train_model(self, X_train, Y_train):
                clf = XGBClassifier(**self.fixed_hyperparameters)
                clf.fit(X_train, Y_train, verbose=False)
                return clf

        def cv_train_models(self, X_train, Y_train):
                self.cv_models = []
                for train_idx, _ in self.cv.split(X_train, Y_train):
                        X_tr, Y_tr = X_train.iloc[train_idx], Y_train.iloc[train_idx]
                        #X_val, Y_val = X_train.iloc[val_idx], Y_train.iloc[val_idx]
                        model = self.train_model(X_tr, Y_tr)
                        self.cv_models.append(model)
        
        def evaluate_model(self, clf, X_test, y_test):
                scores = np.zeros(self.n_trees)
                accuracies = np.zeros(self.n_trees)
                for i in range(0, self.n_trees):
                        tree_nr = i + 1
                        proba = clf.predict_proba(X_test, iteration_range=(0, tree_nr))
                        scores[i] = log_loss(y_test, proba, labels=[0, 1, 2])
                        y_pred = clf.predict(X_test, iteration_range=(0, tree_nr))
                        accuracies[i] = np.count_nonzero(y_pred == y_test) / len(y_test)
                return scores, accuracies
        
        def cv_evaluate_models(self, X_train, Y_train):
                self.cv_scores = np.zeros((len(self.cv_models), self.n_trees))
                self.cv_accuracies = np.zeros((len(self.cv_models), self.n_trees))

                cv_iterator = self.cv.split(X_train, Y_train)

                for i, model in enumerate(self.cv_models):
                        _, test_idx = next(cv_iterator)
                        X_test, y_test = X_train.iloc[test_idx], Y_train.iloc[test_idx]
                        scores, accuracies = self.evaluate_model(model, X_test, y_test)
                        self.cv_scores[i] = scores
                        self.cv_accuracies[i] = accuracies

        def get_cv_accuracies(self):
                return self.cv_accuracies

        def get_cv_eval_metric(self):
                return self.cv_scores
        
        def get_mean_cv_accuracy(self):
                return np.mean(self.cv_accuracies, axis=0)
                
        def get_mean_cv_eval_metric(self):
                return np.mean(self.cv_scores, axis=0)
        

  


# Test
load_folder = '/nethome/6281281/Thesis/Data/Observations/Test/'
#variables = ['conservative_temperature', 'absolute_salinity', 'zoo_meso', 'zoo_micro', 'alka', 'Fe_big', 'CaCO3', 'CHL', 'dia_chl', 'dia_Fe','DIC', 'DOC', 'dia_Si', 'Fe', 'GOC', 'GSI', 'CHL_nano', 'nanophyto_Fe', 'NH4', 'NO3', 'PP', 'O2', 'PAR', 'PH', 'dia', 'phyto', 'nanophyto', 'PO4', 'POC', 'Fe_small']
variables = ['conservative_temperature', 'absolute_salinity']
df = pd.read_parquet(os.path.join(load_folder, 'obs_test_2019-01-01.parquet'))
train_test_ratio = (0.75, 0.25)
X_train, X_val, Y_train, Y_val = train_test_split(df, train_test_ratio)

#---------------------------------------------------------------------------------------
## Settings
# Add fixed hyperparameters
fixed_hyperparameters = {
                        'objective': 'multi:softprob',
                        'num_class': 3,
                        'eval_metric': 'mlogloss',
                        'max_depth': 6,
                        'n_estimators': 100,
                        'colsample_bytree': 0.8,
                        'eta': 0.01,
                        'reg_lambda': 1,
                        "tree_method": "hist",  # use "gpu_hist" if available
                        "random_state": 42,
                        }

#---------------------------------------------------------------------------------------
trainer = BoostingTrainer(fixed_hyperparameters)

cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)

trainer.cv_train_models(X_train[variables], Y_train, cv)
cv_scores, cv_accuracies = trainer.evaluate_models_cv(X_train[variables], Y_train, cv)
#scores, accuracies = trainer.mean_cv_performance(cv_scores, cv_accuracies)
#scores, accuracies = trainer.evaluate_model(model, X_val[variables], Y_val)

import matplotlib.pyplot as plt
# fig, axs = plt.subplots(1, 2, figsize=(12, 5))
# axs[0].plot(range(1, fixed_hyperparameters['n_estimators'] + 1), scores, label='Log Loss')
# axs[0].set_xlabel('Number of Trees')
# axs[0].set_ylabel('Log Loss') 
# axs[0].legend()   
# axs[1].plot(range(1, fixed_hyperparameters['n_estimators'] + 1), accuracies, label='Accuracy')
# axs[1].set_xlabel('Number of Trees')
# axs[1].set_ylabel('Accuracy')
# axs[1].legend()
# fig.tight_layout()
# fig.savefig('/nethome/6281281/Thesis/boosting_performance_over_trees.png', dpi=300)

fig, axs = plt.subplots(1, 2, figsize=(12, 5))
for i in range(cv_scores.shape[0]):
        axs[0].plot(range(1, fixed_hyperparameters['n_estimators'] + 1), cv_scores[i], label=f'Model {i+1}')
        axs[1].plot(range(1, fixed_hyperparameters['n_estimators'] + 1), cv_accuracies[i], label=f'Model {i+1}')

axs[0].set_xlabel('Number of Trees')
axs[0].set_ylabel('Log Loss')
axs[0].legend()
axs[1].set_xlabel('Number of Trees')
axs[1].set_ylabel('Accuracy')
axs[1].legend()
fig.tight_layout()
fig.savefig('/nethome/6281281/Thesis/boosting_performance_over_trees.png', dpi=300)