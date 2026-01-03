# import xarray as xr
# import dask
# from dask.distributed import Client, LocalCluster
# from xgboost.dask import DaskXGBClassifier
# import os

from xgboost import dask as dxgb

import dask.array as da
import dask.distributed

import os
import xarray as xr

if __name__ == "__main__":
    cluster = dask.distributed.LocalCluster()
    client = dask.distributed.Client(cluster)

    load_folder = './Data'
    df = xr.open_zarr(os.path.join(load_folder, 'particles_2019-01-01.zarr'), consolidated=True).to_dask_dataframe(dim_order=["trajectory", "obs"])

    # Build a Dask DataFrame with one row per (trajectory, obs)
    # Split features/target
    y = df["inside_eddy"].astype("int16")
    X = df.drop(columns=["inside_eddy"])

    dtrain = dxgb.DaskDMatrix(client, X, y)

    output = dxgb.train(
        client,
        {"verbosity": 2, "tree_method": "hist", "objective": "multi:softprob"},
        dtrain,
        num_boost_round=4,
        evals=[(dtrain, "train")],
    )

    prediction = dxgb.predict(client, output, dtrain)

    print(prediction)

# if __name__ == "__main__":
#     cluster = LocalCluster(processes=True)
#     client = Client(cluster)

#     load_folder = './Data'
#     df = xr.open_zarr(os.path.join(load_folder, 'particles_2019-01-01.zarr'), consolidated=True).to_dask_dataframe(dim_order=["trajectory", "obs"])

#     # Build a Dask DataFrame with one row per (trajectory, obs)
#     #df = ds.to_dask_dataframe(dim_order=["trajectory", "obs"])
#     # Split features/target
#     y = df["inside_eddy"].astype("int16")
#     X = df.drop(columns=["inside_eddy"])

#     #del df  # free up memory

#     # (Optional but often helpful) keep data in memory across steps (still distributed/out-of-core)
#     X = X.persist()
#     y = y.persist()

#     clf = DaskXGBClassifier(
#         tree_method="hist",
#         objective="multi:softprob",
#         eval_metric="mlogloss",
#         # You can set num_class explicitly; XGBoost can often infer it but explicit is safer:
#         num_class=3,
#         max_depth=8,
#         n_estimators=500,
#         learning_rate=0.05,
#         subsample=0.8,
#         colsample_bytree=0.8,
#     )

#     clf.client = client
#     clf.fit(X, y)

#     # Predictions are Dask objects
#     proba = clf.predict_proba(X)
#     pred = clf.predict(X)
