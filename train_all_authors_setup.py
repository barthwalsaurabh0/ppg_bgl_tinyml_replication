import sys
import torch
import numpy as np
import pandas as pd
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import clarke_error_grid as ceg
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import train_test_split
import argparse
import os



"""
Non-invasive Blood Glucose Monitoring using PPG Signals
ResNet34 with 1D convolutions — based on Zeynali et al., Scientific Reports (2025)

Assumptions:
  - dataset_df has columns: 'cycle' (list/array of floats) and 'glucose_value' (float)
  - get_metrics(actuals, predictions) -> (mae, rmse, r2, mard, ceg) is available
  - 70% train / 15% val / 15% test split (per paper)
"""


CLINICAL = "/mnt/project2/DST-SERB/AIIMS-data/Dataset_open/vitaldb/clinical_data.csv"
def case_to_patient(dataset_df):
    """Replace VitalDB caseid with patient id (subjectid), so splits are by patient."""
    c = pd.read_csv(CLINICAL).set_index("caseid")["subjectid"]
    dataset_df["subject_id"] = dataset_df["subject_id"].astype(int).map(c)
    assert dataset_df["subject_id"].notna().all()
    return dataset_df


# ──────────────────────────────────────────────
# 1. DATASET
# ──────────────────────────────────────────────

class PPGDataset(Dataset):
    """Wraps the preprocessed 1-second PPG cycles and glucose labels."""

    def __init__(self, cycles: list, glucose_values: np.ndarray):
        # cycles: list of 1-D arrays, each of length ~100 (100 Hz × 1 s)
        data = np.stack([np.array(c, dtype=np.float32) for c in cycles])

        
        # Min-Max Scaling
        mn = data.min(axis=1, keepdims=True)
        mx = data.max(axis=1, keepdims=True)
        data = 2 * (data - mn) / (mx - mn + 1e-8) - 1
        data = data.astype(np.float32)

        
        self.X = torch.from_numpy(data).unsqueeze(1)   # (N, 1, L)
        self.y = torch.from_numpy(glucose_values.astype(np.float32))

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ──────────────────────────────────────────────
# 2. MODEL — ResNet34 adapted for 1-D PPG signals
#    Paper spec:
#      • Initial Conv1D: 64 filters, kernel 3, stride 1, same padding → BN → ReLU
#      • Residual blocks: [64]×3, [128]×4, [256]×6, [512]×3
#      • Flatten → Dense(256, ReLU) → Dense(128, ReLU) → Dense(1, linear)
# ──────────────────────────────────────────────

class ResidualBlock1D(nn.Module):
    """Basic residual block with two Conv1D layers and a skip connection."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm1d(out_ch)
        self.relu  = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2   = nn.BatchNorm1d(out_ch)

        # Projection shortcut when dimensions change
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return self.relu(out)


class ResNet34_1D(nn.Module):
    """
    ResNet34 architecture modified with Conv1D layers for PPG biosignal regression.
    Matches the paper's description exactly:
      • 3 + 4 + 6 + 3 = 16 residual blocks (+ initial conv = 17 layers of conv)
      • Three dense layers at the head
    """

    def __init__(self):
        super().__init__()

        # Stem
        self.conv1 = nn.Conv1d(1, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1   = nn.BatchNorm1d(64)
        self.relu  = nn.ReLU(inplace=True)
        
        self.dropout = nn.Dropout(p=0.5)

        # Residual stages — [64]×3, [128]×4, [256]×6, [512]×3
        self.layer1 = self._make_layer(64,  64,  n_blocks=3, stride=1)
        self.layer2 = self._make_layer(64,  128, n_blocks=4, stride=2)
        self.layer3 = self._make_layer(128, 256, n_blocks=6, stride=2)
        self.layer4 = self._make_layer(256, 512, n_blocks=3, stride=2)

        # Global average pool → collapse temporal dimension to 1
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)

        # Dense head (paper: 256 → 128 → 1)
        self.fc1 = nn.Linear(512, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 1)
        # self.dropout = nn.Dropout(p=0.5)

        #for m in self.modules():
        #    if isinstance(m, nn.Conv1d):
        #        nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        #    elif isinstance(m, nn.BatchNorm1d):
        #        nn.init.constant_(m.weight, 1)
        #        nn.init.constant_(m.bias, 0)

    @staticmethod
    def _make_layer(in_ch: int, out_ch: int, n_blocks: int, stride: int) -> nn.Sequential:
        layers = [ResidualBlock1D(in_ch, out_ch, stride=stride)]
        for _ in range(1, n_blocks):
            layers.append(ResidualBlock1D(out_ch, out_ch, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Stem
        x = self.relu(self.bn1(self.conv1(x)))

        # Residual blocks
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        # Flatten
        x = self.global_avg_pool(x)   # (B, 512, 1)
        x = x.flatten(start_dim=1)    # (B, 512)

        # # Dense layers
        # x = self.relu(self.fc1(x))
        # # x = self.dropout(x)
        # x = self.relu(self.fc2(x))
        # x = self.fc3(x)               # (B, 1)

        x = self.dropout(x)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        
        return x.squeeze(1)           # (B,)


# ──────────────────────────────────────────────
# 3. TRAINING LOOP
# ──────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        preds = model(X)
        loss  = criterion(preds, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds, all_targets = [], []
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        preds = model(X)
        total_loss += criterion(preds, y).item() * len(y)
        all_preds.append(preds.cpu().numpy())
        all_targets.append(y.cpu().numpy())
    avg_loss = total_loss / len(loader.dataset)
    return avg_loss, np.concatenate(all_preds), np.concatenate(all_targets)


    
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

    
# ──────────────────────────────────────────────
# 4. MAIN — DATA SPLIT, TRAIN, EVALUATE
# ──────────────────────────────────────────────

def main(dataset_df, get_metrics, epochs=60, early_stopping_patience=15, batch_size=1024, lr=1e-3, seed=42, split_type="random", max_workers=None):
    """
    Parameters
    ----------
    dataset_df  : pd.DataFrame with columns 'subject_id', 'cycle' and 'glucose_value'
    get_metrics : callable(actuals, predictions) -> (mae, rmse, r2, mard, ceg)
    epochs      : training epochs (paper trains until convergence, ~60 for 1-s model)
    batch_size  : mini-batch size
    lr          : initial learning rate
    seed        : random seed for reproducibility
    split_type  : random / subject
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")


    if max_workers is None:
        max_workers = os.cpu_count() or 1
        max_workers = max(1, max_workers - 1)  # Leave one CPU free


    # ── 4a. Prepare arrays ──────────────────────────────────────────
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

    train_loader = DataLoader(Subset(full_dataset, idx_train),
                              batch_size=batch_size, shuffle=True,
                              num_workers=max_workers, pin_memory=True)
    val_loader   = DataLoader(Subset(full_dataset, idx_val),
                              batch_size=2048, shuffle=False,
                              num_workers=max_workers, pin_memory=True)
    test_loader  = DataLoader(Subset(full_dataset, idx_test),
                              batch_size=2048, shuffle=False,
                              num_workers=max_workers, pin_memory=True)

    # ── 4b. Model, loss, optimiser ──────────────────────────────────
    model     = ResNet34_1D().to(device)
    criterion = nn.MSELoss()                      # paper uses MSE as training objective
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0)
    # scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    #     optimizer, mode="min", factor=0.5, patience=5, verbose=True)

    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {param_count:,}")   # paper: 7,382,337

    # ── 4c. Training loop ───────────────────────────────────────────
    best_val_loss  = float("inf")
    best_ckpt_path = f"best_resnet34_authors_setup_{split_type}.pt"
    history        = {"train_loss": [], "val_loss": []}

    patience = 0
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_preds, val_targets = evaluate(model, val_loader, criterion, device)

        # scheduler.step(val_loss)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

            
        # if epoch % 5 == 0 or epoch == 1:
        print(f"Epoch [{epoch:3d}/{epochs}]  "
              f"train MSE: {train_loss:.2f}  val MSE: {val_loss:.2f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_ckpt_path)
            patience=0
        else:
            patience += 1
            if patience == early_stopping_patience:
                break
                
        # mae, rmse, r2, mard, ceg = get_metrics(val_targets, val_preds)
    
        # # print("\nEvaluation Metrics (VitalDB test set — 1-second segmentation):")
        # print(f"MAE:  {mae:.2f} mg/dL")
        # print(f"RMSE: {rmse:.2f} mg/dL")
        # print(f"R2:   {r2:.4f}")
        # print(f"MARD: {mard:.2f} %")
        # print(f"CEG:  {ceg}")

    # ── 4d. Evaluation on test set ──────────────────────────────────
    print("\n── Loading best checkpoint for test evaluation ──")
    model.load_state_dict(torch.load(best_ckpt_path, map_location=device))

    _, test_preds, test_targets = evaluate(model, test_loader, criterion, device)

    mae, rmse, r2, mard, ceg = get_metrics(test_targets, test_preds)

    print("\nEvaluation Metrics (VitalDB test set — 1-second segmentation):")
    print(f"MAE:  {mae:.2f} mg/dL")
    print(f"RMSE: {rmse:.2f} mg/dL")
    print(f"R2:   {r2:.4f}")
    print(f"MARD: {mard:.2f} %")
    print(f"CEG:  {ceg}")
    # Paper targets (VitalDB test): RMSE ~27.5, MAE ~18.5, MARD ~15.5%, R2 ~0.40
    # Paper targets (MUST test):    RMSE ~19.7, MAE ~14.8, MARD ~12.8%
    # CEG paper target: Zone A ≥72.6%, Zone B ≥25.9%, Zones C/D/E → 0% (100% clinical acceptance)

    return model, history, (test_targets, test_preds)


# ──────────────────────────────────────────────
# 5. ENTRY POINT
# ──────────────────────────────────────────────

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Train the model using a specific split type.")
    parser.add_argument("dataset_path", default="dataset.parquet", help="Preprocessed dataset file path")
    parser.add_argument("split_type", choices=['random', 'subject'], help="Choose 'random' for random splitting or 'subject' for subject-wise splitting.")
    
    args = parser.parse_args()

    dataset_df = pd.read_parquet(args.dataset_path)

    dataset_df = case_to_patient(dataset_df)
    
    model, history, (test_targets, test_preds) = main(dataset_df=dataset_df, get_metrics=get_metrics, epochs=60, early_stopping_patience=15, batch_size=32, lr=1e-3, seed=42, split_type=args.split_type)
