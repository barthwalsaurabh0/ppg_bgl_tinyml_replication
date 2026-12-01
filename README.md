# Re-evaluation of PPG-Based Blood Glucose Estimation

Replication and baseline comparison for:

> Zeynali et al., "Non-invasive blood glucose monitoring using PPG signals with various deep learning models and implementation using TinyML", *Scientific Reports* 15, 581 (2025). https://doi.org/10.1038/s41598-024-84265-8

This repository asks two questions about the 1-second ResNet34 pipeline:

1. **Does performance hold on unseen subjects?** A random cycle-level split is compared with a subject-wise split on VitalDB.
2. **Does the model beat a constant predictor?** It is compared with a baseline that ignores the PPG signal and always predicts the training-set median glucose.

## Main results

### VitalDB, subject-wise split

425 test subjects, 437,695 test cycles. Training median: 108 mg/dL. Values are point estimates (95% CI).

| Metric | ResNet34 | Constant median | Difference (ResNet34 − median) |
|---|---|---|---|
| MAE (mg/dL) | 26.30 (23.98 to 28.84) | 24.24 (21.61 to 27.11) | +2.07 (+1.32 to +2.83) |
| RMSE (mg/dL) | 35.56 (31.77 to 39.62) | 33.68 (29.23 to 38.40) | +1.88 (+0.92 to +2.96) |
| MARD (%) | 23.13 (21.20 to 25.21) | 20.64 (18.58 to 22.82) | +2.50 (+1.84 to +3.18) |
| R² | −0.172 (−0.251 to −0.121) | −0.051 (−0.110 to −0.014) | −0.121 (−0.216 to −0.055) |

For MAE, RMSE and MARD, a positive difference means ResNet34 is worse. For R², a negative difference means ResNet34 is worse.

Per-subject MAE, two-sided Wilcoxon signed-rank test: n = 425, W = 27,591, p = 3.07 × 10⁻¹². ResNet34 had the lower error in 33.4% of subjects.

| Clarke Error Grid zone | ResNet34 | Constant median |
|---|---|---|
| A | 53.90% | 58.24% |
| B | 42.99% | 38.70% |
| C | 0.06% | 0.00% |
| D | 3.04% | 3.06% |
| E | 0.00% | 0.00% |

### VitalDB, random split

<!-- TODO: fill in when log_authors_random.txt shows "Evaluation Metrics" and ci_random.csv exists. -->
TODO: Training results

This split is included to show the effect of leakage, not to estimate performance on new subjects. In the random split:

| Test cycles that... | Share |
|---|---|
| come from a glucose measurement also present in training | 99.987% |
| come from a subject also present in training | 99.997% |

### MUST, external zero-shot baseline

The VitalDB training median (109 mg/dL, from the random split) is predicted for all 67 MUST recordings from 23 subjects. No MUST data is used to choose it.

| Metric | Constant median (95% CI) | Reported by Zeynali et al. |
|---|---|---|
| MAE (mg/dL) | 13.33 (10.13 to 17.20) | 14.8 |
| RMSE (mg/dL) | 19.54 (14.02 to 25.59) | 19.7 |
| MARD (%) | 10.62 (8.62 to 12.79) | 12.8 |
| R² | −0.1046 | – |

Clarke zones for the baseline: A 88.06%, B 11.94%, C, D and E 0%.

The constant predictor is comparable to the reported model. MUST has limited glucose variability (mean 115.0, SD 18.7, range 88 to 183 mg/dL), so low absolute errors are possible without using the signal.

## Repository structure

| File | Purpose |
|---|---|
| `cycles_df.py` | Preprocess VitalDB and build `dataset_full.parquet` |
| `train_all_authors_setup.py` | Train and test ResNet34 (**main results**) |
| `ci.py` | Predict the test set and compute bootstrap CIs |
| `code.ipynb` | Leakage measurement and Wilcoxon test |
| `train_all_median.py` | Constant-median baseline on VitalDB, including Clarke zones |
| `external_test_median_cd.py` | Zero-shot constant-median baseline on MUST |
| `ci_subject.csv` | CI output for the subject-wise split |
| `log_authors_subject.txt`, `log_authors_random.txt` | Training logs |
| `requirements.txt` | Python packages |

Datasets, checkpoints (`*.pt`) and per-cycle predictions (`res_*.csv`) are not tracked.

## Installation

Python 3.11; a CUDA GPU is recommended for training.

```bash
pip install -r requirements.txt
```

## Data

| Dataset | Use | Link |
|---|---|---|
| VitalDB | Training, validation, test | https://physionet.org/content/vitaldb/1.0.0/ |
| MUST | External baseline only | https://data.mendeley.com/datasets/37pm7jk7jn/1 |

Expected VitalDB layout:

```text
vitaldb/
├── vital_files/
│   ├── 0001.vital
│   └── ...
└── lab_data.csv
```

Before running, edit these hard-coded paths:

- `cycles_df.py`: `vitaldb_path`
- `external_test_median_cd.py`: the MUST CSV path. The file needs one row per recording, with `ID` and `Glucose` columns.

## Reproducing the results

Run all commands from the repository root.

**1. Build the dataset**

```bash
python cycles_df.py
```

Creates `dataset_full.parquet`: 2,961,049 cycles, 2,833 subjects and 5,905 glucose measurements (unique subject and time pairs).

| Column | Description |
|---|---|
| `dt` | Glucose measurement time (s from start of recording) |
| `cycle` | 100 samples (1 s at 100 Hz) |
| `glucose_value` | Blood glucose (mg/dL) |
| `subject_id` | VitalDB case ID |

**2. Train and test**

```bash
python -u train_all_authors_setup.py dataset_full.parquet subject 2>&1 | tee log_authors_subject.txt
python -u train_all_authors_setup.py dataset_full.parquet random  2>&1 | tee log_authors_random.txt
```

Saves `best_resnet34_authors_setup_{subject,random}.pt`.

**3. Confidence intervals** (requires the finished checkpoint from step 2)

```bash
python ci.py subject
python ci.py random
```

Saves `ci_{split}.csv` (estimates and CIs) and `res_{split}.csv` (per-cycle predictions).

**4. Leakage and Wilcoxon test**

Open `code.ipynb`. The Wilcoxon cells read `res_subject.csv` from step 3.

**5. Baselines**

```bash
python train_all_median.py dataset_full.parquet subject
python external_test_median_cd.py
```

## Methods

### Preprocessing

1. Load `SNUADC/PLETH` at 100 Hz; fill missing values.
2. Apply a 0.5–8 Hz Butterworth band-pass filter (order 3), then NeuroKit2 cleaning.
3. Remove duplicate glucose rows (same case, time and value).
4. Crop ±8 minutes around each glucose measurement.
5. Detect peaks (height > 20, more than 0.8 s apart).
6. Extract a 1-second window around each peak; keep windows with exactly one detected peak.
7. Discard windows with cosine similarity below 0.85 to the segment's mean template.

### Splits

Both splits are 70/15/15 with seed 42. The random split assigns individual cycles. The subject-wise split assigns whole subjects (1,983 / 425 / 425), so no subject appears in more than one set.

### Training setup

We reproduced the method as closely as possible from the paper, using the authors' [released code](https://github.com/mahdinet1/BGL-Estmiation-from-PPG-Signal) (commit `b3d7568`) for settings the paper does not state. The released training code could not be run as provided because of multiple errors, such as input-shape and device mismatches, best-validation weights not being saved, no usable test split, and missing VitalDB preprocessing code.

**Input scaling.** Scaling is not consistent between the authors' released internal and external code. The internal (VitalDB) training loader (`process.py`) applies min-max scaling column-wise across the 10-s segments in each file, while the external (MUST) test code (`maz_data.py`) scales each 1-s cycle independently. We scaled each cycle independently to [−1, 1] for all splits, consistent with the released external-test code

| Setting | Value |
|---|---|
| Model | 1D ResNet34, 7,382,337 trainable parameters |
| Blocks | 3, 4, 6, 3 (64, 128, 256, 512 channels) |
| Head | Global average pooling, dense 256, 128, 1 |
| Dropout | 0.5 |
| Input scaling | Each cycle independently min-max scaled to [−1, 1] |
| Loss | MSE |
| Optimizer | Adam, learning rate 1e-3, no weight decay |
| Batch size | 32 |
| Epochs | Up to 60, early stopping patience 15 |
| Model selection | Lowest validation MSE |
| Seed | 42 |


### Statistics

- **Confidence intervals:** subject-level percentile bootstrap. All test subjects are drawn with replacement, keeping repeats, 2,000 times. Both models use the same draws, so the difference is paired.
- **Wilcoxon test:** paired, two-sided, on per-subject MAE. Each subject counts once.
- **Scope:** CIs reflect test-subject sampling only, not retraining, different seeds or different splits.


## References

```bibtex
@article{zeynali_2025,
  title   = {Non-invasive blood glucose monitoring using {PPG} signals with various deep learning models and implementation using {TinyML}},
  author  = {Zeynali, M. and Alipour, K. and Tarvirdizadeh, B. and Ghamari, M.},
  journal = {Scientific Reports},
  volume  = {15},
  pages   = {581},
  year    = {2025},
  doi     = {10.1038/s41598-024-84265-8}
}

@article{lee_vitaldb_2022,
  title   = {{VitalDB}, a high-fidelity multi-parameter vital signs database in surgical patients},
  author  = {Lee, Hyung-Chul and Park, Yoonsang and Yoon, Soo Bin and Yang, Seong Mi and Park, Dongnyeok and Jung, Chul-Woo},
  journal = {Scientific Data},
  volume  = {9},
  pages   = {279},
  year    = {2022},
  doi     = {10.1038/s41597-022-01411-5}
}

@misc{kermani_must_2023,
  title     = {The dataset of photoplethysmography signals collected from a pulse sensor to measure blood glucose level},
  author    = {Kermani, Ali},
  publisher = {Mendeley Data},
  year      = {2023},
  doi       = {10.17632/37PM7JK7JN.1}
}
```
