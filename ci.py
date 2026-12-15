import os
import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
from pathlib import Path
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from train_all_authors_setup import case_to_patient, ResNet34_1D, PPGDataset, evaluate, get_metrics
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.metrics import r2_score
import argparse


## model evaluation CI

parser = argparse.ArgumentParser()
parser.add_argument("split_type", choices=["random", "subject"])
split_type = parser.parse_args().split_type



dataset_path = rf"dataset_full.parquet"
model_path = rf"best_resnet34_authors_setup_{split_type}.pt"
ci_file_path = rf"ci_{split_type}.csv"
res_file_path = rf"res_{split_type}.csv"

seed = 42
rng = np.random.default_rng(seed=seed)
batch_size = 2048
criterion = nn.MSELoss()
dataset_df = pd.read_parquet(dataset_path)
dataset_df = case_to_patient(dataset_df)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
max_workers = None
n_experiments = 2000



model = ResNet34_1D().to(device)
model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))


np.random.seed(seed)
print(f"Using device: {device}")


if max_workers is None:
    max_workers = os.cpu_count() or 1
    max_workers = max(1, max_workers - 1)  # Leave one CPU free


cycles         = dataset_df["cycle"].tolist()
glucose_values = dataset_df["glucose_value"].to_numpy(dtype=np.float32)
indices        = np.arange(len(cycles))

if split_type == "random":
    # 70 / 15 / 15 split random split matching the paper's proportions
    idx_train, idx_temp = train_test_split(
        indices, test_size=0.30, random_state=seed)
    idx_val, idx_test   = train_test_split(
        idx_temp, test_size=0.50, random_state=seed)

elif split_type == "subject":
     # 70 / 15 / 15 Subject-wise split 
    subjects = dataset_df["subject_id"].unique()
    np.random.seed(seed)
    np.random.shuffle(subjects)

    n = len(subjects)
    train_subjects = subjects[:int(0.70 * n)]
    val_subjects   = subjects[int(0.70 * n):int(0.85 * n)]
    test_subjects  = subjects[int(0.85 * n):]

    idx_train = dataset_df.index[dataset_df["subject_id"].isin(train_subjects)].to_numpy()
    idx_val   = dataset_df.index[dataset_df["subject_id"].isin(val_subjects)].to_numpy()
    idx_test  = dataset_df.index[dataset_df["subject_id"].isin(test_subjects)].to_numpy()

    print(f"Subjects → train: {len(train_subjects)} | val: {len(val_subjects)} | test: {len(test_subjects)}")

else:
    raise Exception("Split type values can only be random or subject")


print(f"Samples  → train: {len(idx_train):,} | val: {len(idx_val):,} | test: {len(idx_test):,}")


full_dataset = PPGDataset(cycles, glucose_values)

# train_loader = DataLoader(Subset(full_dataset, idx_train),
#                           batch_size=batch_size, shuffle=True,
#                           num_workers=max_workers, pin_memory=True)
# val_loader   = DataLoader(Subset(full_dataset, idx_val),
#                           batch_size=batch_size, shuffle=False,
#                           num_workers=max_workers, pin_memory=True)


test_loader  = DataLoader(Subset(full_dataset, idx_test),
                          batch_size=batch_size, shuffle=False,
                          num_workers=max_workers, pin_memory=True)

_, test_preds, test_targets = evaluate(model, test_loader, criterion, device)
print(get_metrics(test_targets, test_preds))




# idx_test = dataset_df.index[dataset_df["subject_id"].isin(test_subjects)].to_numpy()
test_df = dataset_df.iloc[idx_test]

# test_targets = test_df["glucose_value"]


res = pd.DataFrame({
    "subject_id": test_df["subject_id"].values,
    "y": test_targets.astype(float),
    "resnet": test_preds.astype(float),
    "median": np.median(dataset_df.iloc[idx_train]["glucose_value"].values),
})

res.to_csv(res_file_path, index=False)



def calc(y, p):
    e = np.abs(p - y)
    return [e.mean(), np.sqrt((e**2).mean()), r2_score(y, p), 100 * (e / y).mean()]



test_subjects = res["subject_id"].unique()
subject_rows = {s: g for s, g in res.groupby("subject_id")}



metrics = []
for i in tqdm(range(n_experiments)):
    sample_subjects = rng.choice(test_subjects, size=len(test_subjects), replace=True)
    # sample_res = res[res["subject_id"].isin(sample_subjects)] # this wrong
    sample_res = pd.concat([subject_rows[s] for s in sample_subjects])
    
    target_y = sample_res["y"].values
    # mae, rmse, r2, mard, ceg = get_metrics(test_targets, test_preds)
    # metrics.append((*get_metrics(target_y, sample_res["resnet"].values),
    #               *get_metrics(target_y, sample_res["median"].values)))

    metrics.append((*calc(target_y, sample_res["resnet"].values),
                    *calc(target_y, sample_res["median"].values)))



y = res["y"].values
pt_r = np.array(calc(y, res["resnet"].values))
pt_m = np.array(calc(y, res["median"].values))
names = ["MAE", "RMSE", "R2", "MARD"]
m = np.array(metrics)

out = []
for label, point, boot in [("resnet", pt_r, m[:,:4]),
                           ("median", pt_m, m[:,4:]),
                           ("resnet-median", pt_r-pt_m, m[:,:4]-m[:,4:])]:
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    for k, v, l, h in zip(names, point, lo, hi):
        out.append((label, k, v, l, h))



ci_df = pd.DataFrame(out, columns=["model", "metric", "value", "low", "high"])
ci_df.to_csv(ci_file_path, index=False)

print(f"Saved to: {ci_file_path}")