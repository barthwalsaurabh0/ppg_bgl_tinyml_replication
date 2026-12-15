# Re-evaluation of PPG-Based Blood Glucose Estimation

Replication and baseline comparison for:

> Zeynali et al., "Non-invasive blood glucose monitoring using PPG signals with various deep learning models and implementation using TinyML", *Scientific Reports* 15, 581 (2025). https://doi.org/10.1038/s41598-024-84265-8

This repository asks two questions about the 1-second ResNet34 pipeline:

1. **Does performance hold on unseen subjects?** A random cycle-level split is compared with a subject-wise split on VitalDB.
2. **Does the model beat a constant predictor?** It is compared with a baseline that ignores the PPG signal and always predicts the training-set median glucose.

## Main results

### VitalDB, subject-wise split

415 test subjects, 449,802 test cycles. Training median: 109 mg/dL.

| Metric | ResNet34 (95% CI) | Constant median (95% CI) | Difference, ResNet34 − median (95% CI) |
|---|---|---|---|
| MAE (mg/dL) | 28.68 (26.15 to 31.36) | 26.02 (23.31 to 28.73) | +2.66 (+1.80 to +3.49) |
| RMSE (mg/dL) | 39.52 (35.64 to 43.68) | 36.73 (32.55 to 41.19) | +2.79 (+1.76 to +3.84) |
| MARD (%) | 24.74 (22.15 to 27.78) | 22.14 (19.55 to 25.21) | +2.60 (+1.73 to +3.44) |
| R² | −0.237 (−0.322 to −0.170) | −0.068 (−0.133 to −0.024) | −0.169 (−0.249 to −0.102) |

For MAE, RMSE and MARD, a positive difference means ResNet34 is worse. For R², a negative difference means ResNet34 is worse.

Per-subject MAE, two-sided Wilcoxon signed-rank test: n = 415, W = 23,942, p = 3.83 × 10⁻¹⁵. ResNet34 had the higher error in 67.5% of subjects (280 of 415).

| Clarke Error Grid zone | ResNet34 | Constant median |
|---|---|---|
| A | 51.80% | 56.45% |
| B | 43.43% | 38.81% |
| C | 0.04% | 0.00% |
| D | 4.71% | 4.74% |
| E | 0.02% | 0.00% |

### VitalDB, random split

Test set: 15% of cycles, assigned at random. CIs are from a subject-level bootstrap (2,000 resamples).

| | ResNet-34 (95% CI) | Constant median (95% CI) | Difference (95% CI) |
|---|---|---|---|
| MAE (mg/dL) | 16.06 (15.44 to 16.73) | 25.02 (23.76 to 26.36) | −8.96 (−9.75 to −8.20) |
| RMSE (mg/dL) | 24.97 (23.63 to 26.50) | 36.41 (34.07 to 39.08) | −11.44 (−12.74 to −10.20) |
| MARD (%) | 12.93 (12.60 to 13.28) | 20.48 (19.66 to 21.37) | −7.55 (−8.23 to −6.91) |
| R² | 0.503 (0.475 to 0.528) | −0.056 (−0.077 to −0.039) | +0.560 (+0.525 to +0.591) |

Clarke error grid (ResNet-34): A 81.57%, B 17.49%, C 0.01%, D 0.92%, E 0.01%.

This split is included to show the effect of leakage, not to estimate performance on new subjects. In the random split:

| Test cycles that... | Share |
|---|---|
| come from a glucose measurement also present in training | 99.987% |
| come from a subject also present in training | 99.997% |

### MUST, external validation

**Zero-shot constant baseline**


The VitalDB training median (109 mg/dL, the same for both splits) is predicted for all 67 MUST recordings from 23 subjects. No MUST data is used to choose it.

| Metric | Constant median (95% CI) | Reported by Zeynali et al. |
|---|---|---|
| MAE (mg/dL) | 13.33 (10.13 to 17.20) | 14.8 |
| RMSE (mg/dL) | 19.54 (14.02 to 25.59) | 19.7 |
| MARD (%) | 10.62 (8.62 to 12.79) | 12.8 |
| R² | −0.1046 | – |

Clarke zones for the baseline: A 88.06%, B 11.94%, C, D and E 0%.

The constant predictor is comparable to the reported model. MUST has limited glucose variability (mean 115.0, SD 18.7, range 88 to 183 mg/dL), so low absolute errors are possible without using the signal.

**ResNet-34 vs constant baseline (paired)**

The random-split ResNet-34 (the setting of the original study) is applied to MUST, preprocessed as for VitalDB (resampled from 2175 to 100 Hz; peaks found with NeuroKit2, because the VitalDB amplitude threshold does not transfer to MUST units). 66 of 67 recordings give at least one valid window (605 windows in total). The baseline is the same 109 mg/dL. CIs: subject-level bootstrap, 2,000 resamples. Wilcoxon: per-subject MAE, n = 23, two-sided.

The original evaluation scores VitalDB per window but averages the window predictions of each MUST recording (authors' `maz_data.py`; not described in the paper). As in the authors' code, predictions are averaged per recording:

| | MAE (mg/dL) (95% CI) | RMSE (mg/dL) (95% CI) | MARD (%) (95% CI) | R² (95% CI) |
|---|---|---|---|---|
| Reported by Zeynali et al. | 14.8 | 19.7 | 12.8 | – |
| ResNet-34, random split | 13.83 (10.74 to 17.79) | 19.72 (14.87 to 24.98) | 11.60 (9.45 to 14.19) | −0.119 (−0.466 to +0.097) |
| Constant median | 13.21 (9.96 to 17.13) | 19.52 (13.80 to 25.65) | 10.53 (8.50 to 12.73) | −0.096 (−0.274 to −0.005) |

ResNet-34 − baseline, MAE: +0.62 (95% CI, −1.40 to +2.71). Wilcoxon: ResNet-34 worse in 13/23 subjects, W = 129, p = 0.80.

The reported values lie within the CIs of our model, so the reimplementation is consistent with the original result, but it does not outperform the constant baseline.


## Repository structure

| File | Purpose |
|---|---|
| `cycles_df.py` | Preprocess VitalDB and build `dataset_full.parquet` |
| `train_all_authors_setup.py` | Train and test ResNet34 (**main results**) |
| `ci.py` | Predict the test set and compute bootstrap CIs |
| `code.ipynb` | Leakage measurement, Wilcoxon test, and ResNet-34 vs baseline on MUST |
| `train_all_median.py` | Constant-median baseline on VitalDB, including Clarke zones |
| `external_test_median_cd.py` | Zero-shot constant-median baseline on MUST |
| `ci_subject.csv`, `ci_random.csv` | CI output for the VitalDB splits |
| `ci_MUST_resnet_random_{grouped,non_grouped}.csv` | MUST CIs for the random-split model, per recording (grouped) and per window (non-grouped) |
| `best_resnet34_authors_setup_{subject,random}.pt` | Trained ResNet-34 weights used for all reported results |
| `requirements.txt` | Python packages |

The trained weights are included, so all results can be reproduced from step 3 onwards without retraining. GPU training is not bit-for-bit deterministic, so retraining with the same settings and seed gives slightly different numbers. Datasets and per-cycle predictions (`res_*.csv`) are not tracked.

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
├── lab_data.csv
└── clinical_data.csv      # maps case ID (caseid) to patient ID (subjectid)
```

Before running, edit these hard-coded paths:

- `cycles_df.py`: `vitaldb_path`
- `train_all_authors_setup.py`: `CLINICAL` (path to `clinical_data.csv`)
- `external_test_median_cd.py`: the MUST CSV path. The file needs one row per recording, with `ID` and `Glucose` columns.

## Reproducing the results

Run all commands from the repository root.

**1. Build the dataset**

```bash
python cycles_df.py
```

Creates `dataset_full.parquet`: 2,961,049 cycles and 5,905 glucose measurements (unique case and time pairs) from 2,833 surgical cases of 2,765 patients.

| Column | Description |
|---|---|
| `dt` | Glucose measurement time (s from start of recording) |
| `cycle` | 100 samples (1 s at 100 Hz) |
| `glucose_value` | Blood glucose (mg/dL) |
| `subject_id` | VitalDB case ID (mapped to the patient ID with `case_to_patient()` before splitting) |

**2. Train and test**

```bash
python -u train_all_authors_setup.py dataset_full.parquet subject
python -u train_all_authors_setup.py dataset_full.parquet random
```

Saves `best_resnet34_authors_setup_{subject,random}.pt`. The trained weights are already included, so this step can be skipped. Retraining overwrites them.

**3. Confidence intervals** (uses the included checkpoints, or those from step 2)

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

**6. ResNet-34 on MUST**

Open `code.ipynb`, section "MUST test" (needs both `.pt` checkpoints and the MUST CSV path). It writes `res_must.csv` (per-window predictions) and the two `ci_MUST_resnet_random_*.csv` files, and prints the Wilcoxon tests.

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

Both splits are 70/15/15 with seed 42. The random split assigns individual cycles. The subject-wise split assigns whole patients (1,935 / 415 / 415), so no patient appears in more than one set. A few patients had more than one surgical case; all their cases go to the same set.

### Training setup

We reproduced the method as closely as possible from the paper, using the authors' [released code](https://github.com/mahdinet1/BGL-Estmiation-from-PPG-Signal) (commit `b3d7568`) for settings the paper does not state. The released training code could not be run as provided because of multiple errors, such as input-shape and device mismatches, best-validation weights not being saved, no usable test split, and missing VitalDB preprocessing code.

**Input scaling.** Scaling is not consistent between the authors' released internal and external code. The internal (VitalDB) training loader (`process.py`) applies min-max scaling column-wise across the 10-s segments in each file, while the external (MUST) test code (`maz_data.py`) scales each 1-s cycle independently. We scaled each cycle independently to [−1, 1] for all splits, consistent with the released external-test code

| Setting | Value |
|---|---|
| Model | 1D ResNet34, 7,382,337 trainable parameters |
| Blocks | 3, 4, 6, 3 (64, 128, 256, 512 channels) |
| Head | Global average pooling, dense 256, 128, 1 |
| Dropout | 0.5 |
| Initialization | PyTorch default |
| Input scaling | Each cycle independently min-max scaled to [−1, 1] |
| Loss | MSE |
| Optimizer | Adam, learning rate 1e-3, no weight decay |
| Batch size | 32 |
| Epochs | Up to 60 (as in the paper's training curve), early stopping patience 15 (as in the authors' code) |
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
