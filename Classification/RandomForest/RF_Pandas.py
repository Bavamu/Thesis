import numpy as np
import xarray as xr
import pandas as pd
import os
import matplotlib.pyplot as plt
#import dask.dataframe as da
#from dask_ml.preprocessing import StandardScaler

from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import cross_val_score

# Functions to sample the nmin outside eddy points closest to the eddy center
def sample_outside_eddy(df, lon_center, lat_center, n_samples):
    df_out = df[df.inside_eddy == 0].copy()
    
    # Calculate squared distances from the eddy center 
    df_out['squared_distance'] = (df_out['lon'] - lon_center) ** 2 + (df_out['lat'] - lat_center) ** 2
    
    # Sort by squared distance in ascending order
    df_out.sort_values(by='squared_distance', ascending=True, inplace=True)
    
    # Select the top n_samples closest points
    #df_out_sampled = df_out.loc[df_out.index[:n_samples]]
    df_out = df_out.loc[df_out.index[:n_samples]]
    
    # Drop the auxiliary column
    #df_out_sampled.drop(columns=['squared_distance'], inplace=True)
    df_out.drop(columns=['squared_distance'], inplace=True)
    
    return df_out

# Function to get equally-sized datasets for inside eddy periphery, core, and outside eddy
def get_datasets_in_eddy(df):

    df_peri = df[df['inside_eddy'] == 1]
    df_core = df[df['inside_eddy'] == 2]
    
    n_peri = df_peri.shape[0]
    n_core = df_core.shape[0]
    n_min = min(n_peri, n_core)

    df_peri = df_peri.sample(n_min)
    df_core = df_core.sample(n_min)

    avg_lon_core = df_core['lon'].mean()
    avg_lat_core = df_core['lat'].mean()
    df_out = sample_outside_eddy(df, avg_lon_core, avg_lat_core, n_min)

    return df_peri, df_core, df_out

def train_test_split_in_memory(df, var_list, ratios:list):
    def random_split(df, ratios:list):
        shuffled_df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        n = len(shuffled_df)
        train_end = int(ratios[0] * n)
        test_end = train_end + int(ratios[1] * n)

        df_train = shuffled_df.iloc[:train_end]
        df_test = shuffled_df.iloc[train_end:test_end]
        #df_val = shuffled_df.iloc[test_end:]

        return df_train, df_test
    
    df_peri, df_core, df_out = get_datasets_in_eddy(df)

    df_peri_train, df_peri_test = random_split(df_peri, ratios)
    df_core_train, df_core_test = random_split(df_core, ratios)
    df_out_train, df_out_test = random_split(df_out, ratios)
    del df_peri, df_core, df_out
    
    # Use sample(frac=1) to shuffle the combined dataframes
    df_train = pd.concat([df_peri_train, df_core_train, df_out_train])#.sample(frac=1).reset_index(drop=True)
    df_test = pd.concat([df_peri_test, df_core_test, df_out_test])#.sample(frac=1).reset_index(drop=True)
    del df_peri_train, df_core_train, df_out_train, df_peri_test, df_core_test, df_out_test

    other_var = ['lon', 'lat', 'z', 'time', 'inside_eddy'] 
    X_train = df_train[var_list + other_var]
    X_test = df_test[var_list + other_var]
    Y_train = df_train['inside_eddy']
    Y_test = df_test['inside_eddy']

    return X_train, X_test, Y_train, Y_test

def score_rf(X_train, Y_train, n_estimators, max_depth, min_samples_split, kfolds=5):
    pipeline = make_pipeline(
        StandardScaler(),
        RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=42,
            n_jobs=4
        )
    )
    scores = cross_val_score(
        pipeline,
        X_train,
        Y_train,
        cv=kfolds,
        scoring='accuracy',
        n_jobs=4
    )
    return scores.mean()


load_folder = './Data'

#variables = ['dudx_linear', 'dvdx_linear', 'dudy_linear','dvdy_linear', 'T', 'S', 'zoo2', 'zoo', 'alk', 'bfe', 'caco3', 'chl', 'dchl', 'dfe', 'dic', 'doc', 'dsi', 'fe', 'goc', 'gsi', 'nchl', 'nfe', 'nh4', 'no3', 'nppv', 'o2', 'par', 'ph', 'phy2', 'phyc', 'phy', 'po4', 'poc', 'sfe']
variables = ['dudx_linear', 'dvdx_linear', 'dudy_linear','dvdy_linear']

#df = xr.open_mfdataset(os.path.join(load_folder, 'ds_test_ML.zarr')).to_dataframe()
df = xr.open_mfdataset(os.path.join(load_folder, 'particles_2019-01-01.zarr'))#.to_dataframe()
print(df)
#df.dropna(how='any', inplace=True)

# X_train, X_test, Y_train, Y_test = train_test_split_in_memory(df, variables, (0.75, 0.25))
# del df 

# fig, ax = plt.subplots(1, 1, figsize=(6, 4))
# ax.scatter(X_test['lon'], X_test['lat'], c=X_test['inside_eddy'], s=1)
# fig.savefig('test_data_distribution.png', dpi=300)

#------------------------------------------------------------------------------------------------------
## Plot accuracy vs a hyperparameter while keeping other hyperparameters constant

# cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# pipeline = make_pipeline(
#     StandardScaler(),
#     RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_split=2, random_state=42, n_jobs=4)
# )


# # Default hyperparameters
# n_estimators = 100
# max_depth = 10
# min_samples_split = 2

# # Range of hyperparameters to test
# n_estimators_arr = np.array([10, 50, 100, 200, 500, 1000])
# max_depth_arr = np.array([5, 10, 15, 20, 25, 30, 35])

# fig, axs = plt.subplots(1, 2, figsize=(10, 6))

# # Accuracy vs n_estimators
# accuracy_n_estimators = np.zeros_like(n_estimators_arr, dtype=float)
# for i, n_est in enumerate(n_estimators_arr):
#     accuracy_n_estimators[i] = score_rf(
#         X_train[variables], Y_train,
#         n_estimators=n_est,
#         max_depth=max_depth,
#         min_samples_split=min_samples_split,
#     )

# axs[0].plot(n_estimators_arr, accuracy_n_estimators, marker='o')
# axs[0].set_xlabel('n_estimators')
# axs[0].set_ylabel('Test Accuracy')
# axs[0].set_title('Accuracy vs n_estimators')

# # Accuracy vs max_depth
# accuracy_max_depth = np.zeros_like(max_depth_arr, dtype=float)
# for i, max_d in enumerate(max_depth_arr):
#     accuracy_max_depth[i] = score_rf(
#         X_train[variables], Y_train, 
#         n_estimators=n_estimators,
#         max_depth=max_d,
#         min_samples_split=min_samples_split,
#     )

# axs[1].plot(max_depth_arr, accuracy_max_depth, marker='o')
# axs[1].set_xlabel('max_depth')
# axs[1].set_ylabel('Test Accuracy')
# axs[1].set_title('Accuracy vs max_depth')


# fig.tight_layout()
# fig.savefig('rf_hyperparameter_tuning.png', dpi=300)

#------------------------------------------------------------------------------------------------------
## Grid search for hyperparameter tuning
# param_grid = {
#     'randomforestclassifier__n_estimators': np.arange(10, 201, 10),
#     'randomforestclassifier__max_depth': np.arange(5, 26, 5),
#     # 'randomforestclassifier__min_samples_leaf': [1, 2, 4]
# }

# pipeline = make_pipeline(
#     StandardScaler(),
#     RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=4)
# )

# cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# grid_search = GridSearchCV(
#     pipeline,
#     param_grid,
#     cv=cv,
#     scoring='accuracy',
#     n_jobs=4,
#     verbose=2
# )

# grid_search.fit(X_train[variables], Y_train)

# print("Best parameters found:", grid_search.best_params_)
# print("Best cross-validation accuracy:", grid_search.best_score_)

#------------------------------------------------------------------------------------------------------
## Train the best model and evaluate on test set
# n_estimators = 150
# max_depth = 15

# pipeline = make_pipeline(
#     StandardScaler(),
#     RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, min_samples_split=2, random_state=42, n_jobs=4)
# )

# pipeline.fit(X_train[variables], Y_train)
# Y_pred = pipeline.predict(X_test[variables])


# cm = confusion_matrix(Y_test, Y_pred)
# disp = ConfusionMatrixDisplay(confusion_matrix=cm,
#                             display_labels=pipeline.named_steps['randomforestclassifier'].classes_)
# disp.plot()
# plt.savefig('confusion_matrix.png', dpi=300)
# plt.show()

#------------------------------------------------------------------------------------------------------
## Calculate SHAP values for feature importance
# import shap
# scaler = StandardScaler()
# scaler.fit(X_train[variables])
# X_train[variables] = scaler.transform(X_train[variables])
# X_test[variables] = scaler.transform(X_test[variables])

# clf = RandomForestClassifier(n_estimators=150, max_depth=15, random_state=42, n_jobs=4)
# clf.fit(X_train[variables], Y_train)

# # Create the SHAP explainer for the Random Forest model
# explainer = shap.TreeExplainer(clf)
# # Calculate SHAP values for the test set
# shap_values = explainer.shap_values(X_test[variables])

# shap.plots.beeswarm(shap_values, X_test[variables])

# Generate a SHAP summary plot
# shap.summary_plot(shap_values[1], X_test[variables])

# # Extract grid search results
# results = grid_search.cv_results_


# # Combine all plots into one figure with subplots
# fig, axs = plt.subplots(1, 3, figsize=(20, 5))
# fig.ax 

# # Plot accuracy vs n_estimators
# for max_depth in param_grid['randomforestclassifier__max_depth']:
#     mask = results['param_randomforestclassifier__max_depth'] == max_depth
#     axs[0].plot(
#         [int(x) for x in results['param_randomforestclassifier__n_estimators'][mask]],
#         results['mean_test_score'][mask],
#         marker='o',
#         label=f"max_depth={max_depth}"
#     )
# axs[0].set_xlabel('n_estimators')
# axs[0].set_ylabel('Mean CV Accuracy')
# axs[0].set_title('Accuracy vs n_estimators')
# axs[0].legend()

# # Plot accuracy vs max_depth
# for n_estimators in param_grid['randomforestclassifier__n_estimators']:
#     mask = results['param_randomforestclassifier__n_estimators'] == n_estimators
#     axs[1].plot(
#         [int(x) for x in results['param_randomforestclassifier__max_depth'][mask]],
#         results['mean_test_score'][mask],
#         marker='o',
#         label=f"n_estimators={n_estimators}"
#     )
# axs[1].set_xlabel('max_depth')
# axs[1].set_ylabel('Mean CV Accuracy')
# axs[1].set_title('Accuracy vs max_depth')
# axs[1].legend()

# # Plot accuracy vs min_samples_split
# for n_estimators in param_grid['randomforestclassifier__n_estimators']:
#     mask = results['param_randomforestclassifier__n_estimators'] == n_estimators
#     axs[2].plot(
#         [int(x) for x in results['param_randomforestclassifier__min_samples_split'][mask]],
#         results['mean_test_score'][mask],
#         marker='o',
#         label=f"n_estimators={n_estimators}"
#     )
# axs[2].set_xlabel('min_samples_split')
# axs[2].set_ylabel('Mean CV Accuracy')
# axs[2].set_title('Accuracy vs min_samples_split')
# axs[2].legend()

# fig.tight_layout()

# fig.savefig('rf_hyperparameter_tuning.png', dpi=300)

# pipeline = make_pipeline(
#     #StandardScaler(),
#     RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=4)
# )

# scores = cross_validate(
#     pipeline,
#     X_train, Y_train,
#     cv=cv,
#     scoring=["accuracy"],
#     return_train_score=False,
#     n_jobs=4
# )



# pipeline.fit(X_train[variables], Y_train)

# Y_pred = pipeline.predict(X_test[variables])

# #print("Train accuracy:", pipeline.score(X_train[variables], Y_train))
# #print("Test accuracy:", pipeline.score(X_test[variables], Y_test))
# confusion_matrix = confusion_matrix(Y_test, Y_pred)
# print("Confusion Matrix:\n", confusion_matrix)