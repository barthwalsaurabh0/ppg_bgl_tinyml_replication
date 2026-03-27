import pandas as pd
import os
import numpy as np
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score


dataset_labels_file = r"/mnt/project2/must/Total.csv"
labels_df = pd.read_csv(dataset_labels_file)
subject_ids = sorted(labels_df["ID"].astype(int).unique())
rows = []


def compute_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mard = np.mean(np.abs(y_pred - y_true) / y_true) * 100
    return mae, mard, rmse, r2


for subject_id in subject_ids:
    train_set = labels_df[labels_df["ID"] != subject_id]["Glucose"]
    test_set = labels_df[labels_df["ID"] == subject_id]["Glucose"]

    predictions = [train_set.median()] * len(test_set)
    mae, mard, rmse, r2 = compute_metrics(test_set, predictions)

    rows.append({
        "Test_Subject_ID": subject_id,
        "MAE": mae,
        "MARD": mard,
        "RMSE": rmse,
        "R2": r2
    })


laso_df = pd.DataFrame(rows)
mean_metrics = laso_df[["MAE", "MARD", "RMSE", "R2"]].mean()

print(mean_metrics)