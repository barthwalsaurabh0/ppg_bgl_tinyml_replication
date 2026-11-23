import pandas as pd
import numpy as np
import clarke_error_grid as ceg

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split



def clarke_error_grid(actual, predicted):
    zone = ceg.zone(actual, predicted)
    zone_label = {"A": zone[0], "B": zone[1], "C": zone[2], "D": zone[3], "E": zone[4]}

    return zone_label


def mean_absolute_relative_difference(y_true, y_pred, eps=1e-6):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    mask = y_true > eps   # avoid divide-by-zero
    y_true = y_true[mask]
    y_pred = y_pred[mask]

    mard = np.mean(np.abs((y_pred - y_true) / y_true)) * 100
    return mard


def get_metrics(actuals, predictions):
    mae = mean_absolute_error(actuals, predictions)
    mse = mean_squared_error(actuals, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(actuals, predictions)
    mard = mean_absolute_relative_difference(actuals, predictions)
    ceg = clarke_error_grid(actuals, predictions)

    return mae, rmse, r2, mard, ceg






seed=42
vdf = pd.read_parquet("dataset_full.parquet", columns=["glucose_value"])

indices = np.arange(len(vdf))

# 70 / 15 / 15 split random split matching the paper's proportions
idx_train, idx_temp = train_test_split(
    indices, test_size=0.30, random_state=seed)
idx_val, idx_test   = train_test_split(
    idx_temp, test_size=0.50, random_state=seed)

vdf_train_glucose_values = vdf["glucose_value"].values[idx_train]
vt_train_median_glucose_value = np.median(vdf_train_glucose_values)


mdf = pd.read_csv("/mnt/project2/DST-SERB/AIIMS-data/Dataset_open/mendeley_dataset/dataset_combined.csv")
actuals = mdf["Glucose"].values
predictions = np.full(len(actuals), vt_train_median_glucose_value, dtype=float)


mae, rmse, r2, mard, ceg_zones = get_metrics(actuals, predictions)











print("MUST Distribution")
print(mdf["Glucose"].describe(), "\n\n\n")

print("External MUST Evaluation Metrics (Median VitalDB)")
print(f"VitalDB train median: {vt_train_median_glucose_value}")
print(f"MAE:  {mae:.2f} mg/dL")
print(f"RMSE: {rmse:.2f} mg/dL")
print(f"R2:   {r2:.4f}")
print(f"MARD: {mard:.2f} %")
print(f"CEG:  {ceg_zones}")


## CI

rng = np.random.default_rng(seed)
ids = mdf["ID"].unique()
stats = []
for _ in range(2000):
    s = rng.choice(ids, size=len(ids), replace=True)
    b = pd.concat([mdf[mdf["ID"] == i] for i in s])
    y = b["Glucose"].values
    p = np.full(len(y), vt_train_median_glucose_value)
    stats.append([mean_absolute_error(y, p),
                  mean_absolute_relative_difference(y, p),
                  np.sqrt(mean_squared_error(y, p))])
lo, hi = np.percentile(stats, [2.5, 97.5], axis=0)

print("Low:", lo)
print("High:", hi)