import xgboost as xgb
import pandas as pd

X = pd.read_parquet("train.parquet")   # example
y = X.pop("target")

dtrain = xgb.DMatrix(X, label=y)

params = {
    "tree_method": "hist",
    "max_depth": 8,
    "eta": 0.1,
    "objective": "binary:logistic",
    "nthread": 32,
}
bst = xgb.train(params, dtrain, num_boost_round=200)
bst.save_model("model.json")
