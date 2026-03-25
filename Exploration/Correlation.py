'''
This script is old: it contains functions to both calculate and plot PCA related quantities. Script is plit into a script for calculation and a notebook for plotting. 
'''

import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d import proj3d
from matplotlib.pyplot import cm
import cmocean.cm as ocm

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, scale, scale


import sys
sys.path.insert(1, '/nethome/6281281/Thesis/')
from functions import VariableLabelFormatter as vlf

variable_settings = pd.read_csv("/nethome/6281281/Thesis/variables.csv", sep=";").fillna("")
variable_settings.set_index('variable_name', inplace=True)

#---------------------------------------------------------------------------------------------------
def plot_correlation_matrix(corr_matrix, absolute=False):
    plt.figure(figsize=(16, 12))
    if absolute:
        corr_matrix = np.abs(corr_matrix)
        im = plt.imshow(corr_matrix, cmap='Reds', vmin=0, vmax=1)
    else: 
        im = plt.imshow(corr_matrix, cmap='coolwarm', vmin=-1, vmax=1)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.xticks(range(len(corr_matrix.columns)), corr_matrix.columns, rotation=90)
    plt.yticks(range(len(corr_matrix.index)), corr_matrix.index)
    plt.title('Correlation Matrix')
    plt.tight_layout()
    plt.show()

#---------------------------------------------------------------------------------------------------
## PCA functions
def perform_pca(scaled_data, variable_names):
    n_components = scaled_data.shape[1]  # Number of variables = number of principal components

    # Perform PCA
    pca = PCA(n_components=n_components)

    principal_components = pca.fit_transform(scaled_data) # numpy array (n_samples, n_components)

    # Explained variance ratio
    explained_variance = pca.explained_variance_ratio_ # i.e. the eigenvalues. 
    cumulative_variance = np.cumsum(explained_variance)

    # Loadings (correlation between original variables and principal components)
    loadings = pd.DataFrame(
        pca.components_.T,
        columns=[f'PC{i+1}' for i in range(n_components)],
        index=variable_names
    )

    return principal_components, explained_variance, cumulative_variance, loadings


# Scree plot is a plot of the explained variance by each principal component.
def scree_plot(ax, explained_variance, cumulative_variance):
    ax.bar(range(1, len(explained_variance) + 1), explained_variance, alpha=0.7, label='Individual Variance')
    ax.plot(range(1, len(cumulative_variance) + 1), cumulative_variance, marker='o', linestyle='--', label='Cumulative Variance')
    ax.set_xlabel('Principal Components')
    ax.set_ylabel('Explained Variance')
    ax.set_title('PCA Scree Plot')
    ax.legend()

'''
If a predictor and a principal component correspond then you should see a line trend if you plot them vs one another. 
Function plots each of the predictors against each of the principal components.

For more information: see ISLP, page 256 (https://www.statlearning.com/)
'''
def plot_variable_vs_pc(principal_components, data, variable_names):
    # Get min/max for each variable or commponent
    def get_minmax(arr):
        return np.min(arr, axis=0), np.max(arr, axis=0)

    Nvar = data.shape[1]
    fig, axs = plt.subplots(Nvar, Nvar, figsize=(20, 20))

    min_var, max_var = get_minmax(data)
    min_pc, max_pc = get_minmax(principal_components)

    for ii, ax in enumerate(axs.flatten()):
        var_number = ii//Nvar # i.e. the row number
        pc_number = ii%Nvar  # i.e. the column number

        pc = principal_components[:, pc_number]
        var = data[:, var_number] 
        ax.scatter(pc, var, s=0.1)

        ax.set_xlim(min_pc[pc_number], max_pc[pc_number])
        ax.set_ylim(min_var[var_number], max_var[var_number])
        
        # Only give the axes in the first column y-labels
        if pc_number == 0:
            var_name = variable_names[var_number]
            ax.set_ylabel(var_name)
        else: 
            #ax.set_yticks([])
            ax.set_yticklabels([])
        # Only give the axes in the last row x-labels
        if var_number == Nvar - 1:
            ax.set_xlabel("Principal component {}".format(pc_number+1))
        else: 
            #ax.set_xticks([])
            ax.set_xticklabels([])

def pca_arrow_plot(ax, variables, loadings, **kwargs):
    color = cm.rainbow(np.linspace(0, 1, len(variables)))

    for ii, var in enumerate(variables):
        xv = loadings.loc[var,'PC1'] 
        yv = loadings.loc[var,'PC2'] 

        ax.add_patch(FancyArrowPatch(
                        (0,0), (xv, yv),
                        arrowstyle='-|>',
                        mutation_scale=20,
                        #lw=6, 
                        color=color[ii],
                        shrinkA=0, shrinkB=0
                        ))

        label = vlf.get_symbol(var, variable_settings)
        if label == '$$':
            label = var  # Fallback to variable name if no symbol is found

        ax.text(xv*1.1, yv*1.1, label, fontsize=14, color=color[ii], ha='center', va='center')

    #
    x_max = loadings["PC1"].abs().max()
    y_max = loadings["PC2"].abs().max()
    ax.set_xlim(-x_max*1.1, x_max*1.1)
    ax.set_ylim(-y_max*1.1, y_max*1.1)

    exp_var = kwargs.get('explained_variance', None)
    if exp_var:
        xlabel = f'Principal component 1 ({exp_var[0]*100:.1f}%)'
        ylabel = f'Principal component 2 ({exp_var[1]*100:.1f}%)'
    else :
        xlabel = 'Principal component 1'
        ylabel = 'Principal component 2'

    ax.set_xlabel(xlabel, fontsize=16)
    ax.set_ylabel(ylabel, fontsize=16)

    ax.tick_params(axis='both', which='major', labelsize=14)

    ax.axhline(0, color='black', linewidth=2, linestyle='--')
    ax.axvline(0, color='black', linewidth=2, linestyle='--')
    ax.grid()

class Arrow3D(FancyArrowPatch):
    def __init__(self, xs, ys, zs, *args, **kwargs):
        super().__init__((0,0), (0,0), *args, **kwargs)
        self._verts3d = xs, ys, zs

    def do_3d_projection(self, renderer=None):
        xs3d, ys3d, zs3d = self._verts3d
        xs, ys, zs = proj3d.proj_transform(xs3d, ys3d, zs3d, self.axes.M)
        self.set_positions((xs[0],ys[0]),(xs[1],ys[1]))
        return np.min(zs)

def pca_arrow_plot_3d(ax, variables, loadings, **kwargs):
    color = cm.rainbow(np.linspace(0, 1, len(variables)))

    for ii, var in enumerate(variables):
        xv = loadings.loc[var,'PC1'] 
        yv = loadings.loc[var,'PC2'] 
        zv = loadings.loc[var,'PC3']

        arrow_prop_dict = dict(mutation_scale=20, arrowstyle="-|>", color=color[ii])
        arrow = Arrow3D([0, xv], [0, yv], [0, zv], **arrow_prop_dict)
        ax.add_artist(arrow)

        label = vlf.get_symbol(var, variable_settings)
        if label == '$$':
            label = var  # Fallback to variable name if no symbol is found

        ax.text(xv*1.1, yv*1.1, zv*1.1, label, fontsize=14, color=color[ii], ha='center', va='center')

    #
    x_max = loadings["PC1"].abs().max()
    y_max = loadings["PC2"].abs().max()
    z_max = loadings["PC3"].abs().max()
    ax.set_xlim3d(-x_max*1.1, x_max*1.1)
    ax.set_ylim3d(-y_max*1.1, y_max*1.1)
    ax.set_zlim3d(-z_max*1.1, z_max*1.1)

    exp_var = kwargs.get('explained_variance', None)
    if exp_var is not None:
        xlabel = f'Principal component 1 ({exp_var[0]*100:.1f}%)'
        ylabel = f'Principal component 2 ({exp_var[1]*100:.1f}%)'
        zlabel = f'Principal component 3 ({exp_var[2]*100:.1f}%)'
    else :
        xlabel = 'Principal component 1'
        ylabel = 'Principal component 2'
        zlabel = 'Principal component 3'

    ax.set_xlabel(xlabel, fontsize=16)
    ax.set_ylabel(ylabel, fontsize=16)
    ax.set_zlabel(zlabel, fontsize=16)

    ax.tick_params(axis='both', which='major', labelsize=14)

    ax.plot([-x_max, x_max], [0, 0], [0, 0], color='black', linewidth=2, linestyle='--')
    ax.plot([0, 0], [-y_max, y_max], [0, 0], color='black', linewidth=2, linestyle='--')
    ax.plot([0, 0], [0, 0], [-z_max, z_max], color='black', linewidth=2, linestyle='--')
    ax.grid()
#---------------------------------------------------------------------------------------------------
## Load preprocessed observational data
load_folder = '/nethome/6281281/Thesis/Data/'
file_name = 'obs_preprocessed_time_2020-01-01.parquet'
df = pd.read_parquet(os.path.join(load_folder, file_name))

variables = ['conservative_temperature', 'absolute_salinity', 'zoo_meso', 'zoo_micro', 'alka', 'Fe_big', 'CaCO3', 'CHL', 'dia_chl', 'dia_Fe','DIC', 'DOC', 'dia_Si', 'Fe', 'GOC', 'GSI', 'CHL_nano', 'nanophyto_Fe', 'NH4', 'NO3', 'PP', 'O2', 'PAR', 'PH', 'dia', 'phyto', 'nanophyto', 'PO4', 'POC', 'Fe_small']
variables = sorted(variables)

results_folder = '/nethome/6281281/Thesis/Results/DataExploration/' + file_name.split('.')[0] + '/Correlation/'


#---------------------------------------------------------------------------------------------------
## Get correlation matrix with variables in alphabetical order
# corr_matrix = df[variables].corr()
# corr_matrix

# plot_correlation_matrix(corr_matrix)

#---------------------------------------------------------------------------------------------------
## Group variables in groups which have high correlation and very similar correlation to other variables. 
group1 = ["CHL", "CHL_nano", "phyto", "nanophyto", "nanophyto_Fe", "dia","dia_Fe", "dia_chl", "PH", "DOC", "NH4", "zoo_meso", "zoo_micro"]
group2 = ["Fe", "NO3", "PO4", "DIC"]
group3 = ["Fe_big", "GSI", "CaCO3", "GOC"]
group4 = ["Fe_small", "POC"]
group5 = ["PP", "PAR"]
group6 = ["alka", "conservative_temperature", "absolute_salinity", "dia_Si", "O2"]

combined = group1 + group2 + group3 + group4 + group5 + group6 
for var in variables:
    if var not in combined:
        print(f"{var} is not included in any group.")

corr_matrix = df[combined].corr()
plot_correlation_matrix(corr_matrix, absolute=False)
plot_correlation_matrix(corr_matrix, absolute=True)
#---------------------------------------------------------------------------------------------------
## PCA analysis
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df[variables].values)

pcas, explained_variance, cumulative_variance, loadings = perform_pca(scaled_data, variable_names=variables)

#print(loadings[["PC1", "PC2", "PC3"]].sort_values("PC3", ascending=False))

## Scree plot
# fig, ax = plt.subplots(figsize=(8, 6))
# scree_plot(ax, explained_variance, cumulative_variance)
# fig.savefig(os.path.join(results_folder, 'PCA_scree_plot.png'), dpi=300)

## PCA arrow plot (2D)
# fig, ax = plt.subplots(figsize=(16, 16))
# pca_arrow_plot(ax, variables, loadings, explained_variance=explained_variance)
# fig.savefig(os.path.join(results_folder, 'PCA_variable_arrow_plot.png'), dpi=300)

## PCA arrow plot (3D)
# fig = plt.figure(figsize=(16, 16))
# ax = fig.add_subplot(111, projection='3d')
# ax.view_init(azim=45)
# pca_arrow_plot_3d(ax, variables, loadings, explained_variance=explained_variance)
# fig.savefig(os.path.join(results_folder, 'PCA_variable_arrow_plot_3D.png'), dpi=300)
