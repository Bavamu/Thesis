import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import pandas as pd
import os
import joblib

import sys
sys.path.insert(1, '/nethome/6281281/Thesis/Classification')
from functions_ml import train_test_split, get_accuracy, get_accuracy_hyperparameter, grid_search, acc_hyperparameter_plot, saver

#sys.path.insert(2, '/nethome/6281281/Thesis/')
#from functions import VariableLabelFormatter

variable_settings = pd.read_csv("/nethome/6281281/Thesis/variables.csv", sep=";").fillna("")
variable_settings.set_index('variable_name', inplace=True)

## Load model
#------------------------------------------------------------------------------------------------------
# Model trained on real data
model_path = "/nethome/6281281/Thesis/Results/Classification/obs_preprocessed_noTime_2020-01-01/XGBoost/2026-01-15_14:43:00/"
model = joblib.load(os.path.join(model_path, "model.joblib"))

# Model trained on test data
# model_path = "/nethome/6281281/Thesis/Results/Classification/XGBoost/2026-01-28_12:32:30_test/"
# model = joblib.load(os.path.join(model_path, "model.joblib"))

## Preprocessed Parquet data loading
#------------------------------------------------------------------------------------------------------
# Real data
load_folder = '/nethome/6281281/Thesis/Data/'
variables = ['conservative_temperature', 'absolute_salinity', 'zoo_meso', 'zoo_micro', 'alka', 'Fe_big', 'CaCO3', 'CHL', 'dia_chl', 'dia_Fe','DIC', 'DOC', 'dia_Si', 'Fe', 'GOC', 'GSI', 'CHL_nano', 'nanophyto_Fe', 'NH4', 'NO3', 'PP', 'O2', 'PAR', 'PH', 'dia', 'phyto', 'nanophyto', 'PO4', 'POC', 'Fe_small']
df = pd.read_parquet(os.path.join(load_folder, 'obs_preprocessed_noTime_2020-01-01.parquet'))
train_test_ratio = (0.75, 0.25)
X_train, X_val, Y_train, Y_val = train_test_split(df, train_test_ratio, variables)
del df, X_train, Y_train

# Test
# load_folder = '/nethome/6281281/Thesis/Data/'
# variables = ['conservative_temperature', 'absolute_salinity', 'zoo_meso', 'zoo_micro', 'alka', 'Fe_big', 'CaCO3', 'CHL', 'dia_chl', 'dia_Fe','DIC', 'DOC', 'dia_Si', 'Fe', 'GOC', 'GSI', 'CHL_nano', 'nanophyto_Fe', 'NH4', 'NO3', 'PP', 'O2', 'PAR', 'PH', 'dia', 'phyto', 'nanophyto', 'PO4', 'POC', 'Fe_small']
# df = pd.read_parquet(os.path.join(load_folder, 'obs_test_noTime_2020-01-01.parquet'))
# train_test_ratio = (0.75, 0.25)
# X_train, X_val, Y_train, Y_val = train_test_split(df, train_test_ratio, variables)

#------------------------------------------------------------------------------------------------------
# Predict labels for validation set
#Y_pred = model.predict(X_val)

# Compute confusion matrix
#cm = confusion_matrix(Y_val, Y_pred)

# Plot confusion matrix
#disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp = ConfusionMatrixDisplay.from_estimator(model, X_val, Y_val, cmap='Blues', normalize='all')
disp.ax_.set_xticklabels(['Outside', 'Periphery', 'Core'])
disp.ax_.set_yticklabels(['Outside', 'Periphery', 'Core'])
#fig, ax = plt.subplots(figsize=(8, 8))
#disp.plot(ax=ax, cmap='Blues')
#plt.title("Classification Matrix (Confusion Matrix)")
plt.savefig(os.path.join(model_path, "_confusion_matrix.jpg"), dpi=300)