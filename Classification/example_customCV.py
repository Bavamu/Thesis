from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit
from sklearn.model_selection import cross_val_score
import numpy as np
import pandas as pd

# class CustomSplit:
#     def __init__(self, n_splits=5, max_train_size=None):
#         self.n_splits = n_splits
#         self.max_train_size = max_train_size
#         self.tscv = TimeSeriesSplit(n_splits=self.n_splits, max_train_size=self.max_train_size)
#         self.skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=42)

#     # def split(self, X, y=None, groups=None):
#     #     for train_index, test_index in self.tscv.split(X):
#     #         yield train_index, test_index

#     def split(self, X, y):
#         for train_index, test_index in self.skf.split(X, y):
#             X_train, y_train = X[train_index], y[train_index]

            
#             yield train_index, test_index

#     def get_n_splits(self, X, y=None, groups=None):
#         return self.n_splits

# # Example usage:
# X = np.random.rand(100, 5)
# y = np.random.randint(0, 2, 100)

# # Instantiate custom generator
# custom_split = CustomSplit(n_splits=5)
# for train_index, test_index in custom_split.split(X, y):
#     print("TRAIN:", len(train_index), "TEST:", len(test_index))

# # Using the custom generator with cross_val_score
# from sklearn.linear_model import Ridge

# model = Ridge()

# scores = cross_val_score(model, X, y, cv=custom_time_series_cv.split(X, y))
# print("Cross-validation scores with custom time series split:", scores)

## Test TemporalStratifiedKFold
from functions_ml import TemporalStratifiedKFold

# df = pd.DataFrame({
#     "obs": [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3],
#     "var": [37, 1, 16, 1, 37, 1, 16, 1, 37, 1, 16, 1, 37, 1, 16, 1, 37, 1, 16, 1, 37, 1, 16, 1],
#     "inside_eddy":[0, 0, 1, 1, 2, 2, 0, 0, 1, 1, 2, 2, 0, 0, 1, 1, 2, 2, 0, 0, 1, 1, 2, 2]
#   })  

# df = pd.DataFrame({
#     "obs": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
#     "var": [37, 1, 16, 1, 37, 1, 16, 1, 37, 1, 16, 1, 37, 1, 16, 1, 37, 1, 16, 1, 37, 1, 16, 1],
#     "inside_eddy":[0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]
#   }) 

df = pd.DataFrame({
    "obs": np.arange(0, 481, 1, dtype=int),
    "var": np.random.rand(481)*10,
    "inside_eddy": np.random.randint(0, 3, 481)
  }) 

# Test train-validation split
#df_train, df_val = TemporalStratifiedKFold.train_validation_split(df, ratios=[0.75, 0.25])

cv = TemporalStratifiedKFold(n_splits=4, random_state=42)
for train_ind, test_ind in cv.split(df[["obs", "var"]], df["inside_eddy"]):
    print("Train indices:", train_ind)
    print("Test indices:", test_ind)