import matplotlib.pyplot as plt
import os
import pandas as pd

import sys
sys.path.insert(1, '/nethome/6281281/Thesis/')
from functions import VariableLabelFormatter as vlf

variable_settings = pd.read_csv("variables.csv", sep=";").fillna("")
variable_settings.set_index('variable_name', inplace=True)

model_folder = '/nethome/6281281/Thesis/Results/Classification/obs_reg_preprocessed_noTime_2020-01-01/XGBoost/2026-03-04_15:11:29/'
pfi_path = os.path.join(model_folder, "permutation_importances.csv")

# model_folder = "/nethome/6281281/Thesis/OLD_results/Classification/obs_preprocessed_noTime_2020-01-01/XGBoost/2026-01-15_14:43:00/"
# pfi_path = os.path.join(model_folder, "permutation_importance_seedPFI=42.csv")

pfi_val = pd.read_csv(pfi_path)

## REMOVE: temporary fix for wrong variable names in model features.
# rename_dict = {"dia_Fe": "Fe_big",
#                "dia_Fe2": "dia_Fe"}
pfi_val = pfi_val.rename(columns=rename_dict)


var_names = pfi_val.columns

# Get variable symbols for y-axis labels
symbols = []
for var in var_names:
    symbol = vlf.get_symbol(var, variable_settings)
    if symbol == "$$":
        symbol = vlf.get_Desc(var, variable_settings)
    symbols.append(symbol)
    #print(symbol)

# Plot permutation importances as boxplots
ax = pfi_val.plot.box(vert=False, whis=10)
ax.set_title("Permutation Importances (validation set)")
ax.axvline(x=0, color="k", linestyle="--")
ax.set_xlabel("Decrease in accuracy score")

ax.set_yticklabels(symbols, fontsize=9)
ax.figure.tight_layout()

ax.set_xlim(0, 0.25)

ax.figure.savefig(os.path.join(model_folder, "permutation_importance.png"), dpi=300)
