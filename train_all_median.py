import sys
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import clarke_error_grid as ceg
from sklearn.model_selection import train_test_split
import argparse

from train_all_authors_setup import case_to_patient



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



def main(dataset_df, get_metrics, seed=42, split_type="random"):
    """
    Parameters
    ----------
    dataset_df  : pd.DataFrame with columns 'subject_id', 'cycle' and 'glucose_value'
    get_metrics : callable(actuals, predictions) -> (mae, rmse, r2, mard, ceg)
    seed        : random seed for reproducibility

    split_type  : random / subject
    """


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




    # ── 4b. Median Baseline Calculation ─────────────────────────────
    # Calculate the median from the training set targets
    train_targets = glucose_values[idx_train]
    median_val = np.median(train_targets)
    print(f"\nTraining Median calculated as: {median_val:.2f} mg/dL")


    # ── 4d. Evaluation on test set ──────────────────────────────────
    print("\n── Evaluating Median Baseline on Test Set ──")
    
    # Get ground truth from the test indices
    test_targets = glucose_values[idx_test]
    
    # Predict the calculated training median for all test samples
    test_preds = np.full_like(test_targets, fill_value=median_val)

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

    # Returning None for model and an empty dict for history to maintain tuple unpacking signature
    return None, {}, (test_targets, test_preds)


# ──────────────────────────────────────────────
# 5. ENTRY POINT
# ──────────────────────────────────────────────

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Train the model using a specific split type.")
    parser.add_argument("dataset_path", default="dataset_sorted.parquet", help="Preprocessed dataset file path")
    parser.add_argument("split_type", choices=['random', 'subject'], help="Choose 'random' for random splitting or 'subject' for subject-wise splitting.")
    
    args = parser.parse_args()

    dataset_df = pd.read_parquet(args.dataset_path)
    dataset_df = case_to_patient(dataset_df)
    model, history, (test_targets, test_preds) = main(dataset_df=dataset_df, get_metrics=get_metrics, seed=42, split_type=args.split_type)