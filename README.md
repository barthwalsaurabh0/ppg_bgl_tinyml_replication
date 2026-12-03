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

Test set: 15% of cycles, assigned at random. Values are point estimates (95% CI from a subject-level bootstrap, 2,000 resamples).

| | ResNet-34 | Constant median | Difference |
|---|---|---|---|
| MAE (mg/dL) | 15.22 (14.66 to 15.80) | 25.02 (23.85 to 26.20) | −9.80 (−10.58 to −9.06) |
| RMSE (mg/dL) | 24.24 (22.93 to 25.64) | 36.41 (34.16 to 38.81) | −12.17 (−13.53 to −10.90) |
| MARD (%) | 12.28 (11.93 to 12.65) | 20.48 (19.67 to 21.30) | −8.20 (−8.85 to −7.57) |
| R² | 0.532 (0.503 to 0.559) | −0.056 (−0.077 to −0.039) | +0.588 (+0.554 to +0.621) |

Clarke error grid (ResNet-34): A 82.46%, B 16.45%, C 0.02%, D 1.07%, E 0.00%. Best checkpoint: epoch 57 of 60.

This split is included to show the effect of leakage, not to estimate performance on new subjects. In the random split:

| Test cycles that... | Share |
|---|---|
| come from a glucose measurement also present in training | 99.987% |
| come from a subject also present in training | 99.997% |

### MUST, external validation

**Zero-shot constant baseline**


The VitalDB training median (109 mg/dL, from the random split) is predicted for all 67 MUST recordings from 23 subjects. No MUST data is used to choose it.

| Metric | Constant median (95% CI) | Reported by Zeynali et al. |
|---|---|---|
| MAE (mg/dL) | 13.33 (10.13 to 17.20) | 14.8 |
| RMSE (mg/dL) | 19.54 (14.02 to 25.59) | 19.7 |
| MARD (%) | 10.62 (8.62 to 12.79) | 12.8 |
| R² | −0.1046 | – |

Clarke zones for the baseline: A 88.06%, B 11.94%, C, D and E 0%.

The constant predictor is comparable to the reported model. MUST has limited glucose variability (mean 115.0, SD 18.7, range 88 to 183 mg/dL), so low absolute errors are possible without using the signal.

**ResNet-34 vs constant baseline (paired)**

Both trained ResNet-34 checkpoints are applied to MUST, preprocessed as for VitalDB (resampled from 2175 to 100 Hz; peaks found with NeuroKit2, because the VitalDB amplitude threshold does not transfer to MUST units). 66 of 67 recordings give at least one valid window (605 windows in total). The baseline is the same 109 mg/dL. CIs: subject-level bootstrap, 2,000 resamples. Wilcoxon: per-subject MAE, n = 23.

The original evaluation scores VitalDB per window but averages the window predictions of each MUST recording (authors' `maz_data.py`; not described in the paper). Both are reported.

*Per recording (mean over windows, as in the authors' code)*

| | MAE (mg/dL) | RMSE (mg/dL) | MARD (%) | R² | ResNet − baseline, MAE | Wilcoxon |
|---|---|---|---|---|---|---|
| Reported by Zeynali et al. | 14.8 | 19.7 | 12.8 | – | – | – |
| ResNet-34, subject-wise | 14.26 (12.04 to 17.16) | 19.29 | 12.22 | −0.071 | +1.05 (−1.59 to +3.65) | better in 10/23, p = 0.56 |
| ResNet-34, random | 14.76 (11.69 to 18.31) | 21.08 | 12.36 | −0.278 | +1.55 (−0.61 to +3.87) | better in 10/23, p = 0.39 |
| Constant median | 13.21 (9.96 to 17.13) | 19.52 | 10.53 | −0.096 | – | – |

*Per window (as on VitalDB)*

| | MAE (mg/dL) | RMSE (mg/dL) | MARD (%) | R² | ResNet − baseline, MAE | Wilcoxon |
|---|---|---|---|---|---|---|
| ResNet-34, subject-wise | 19.05 (15.95 to 22.34) | 26.58 | 16.12 | −1.084 | +5.85 (+3.90 to +7.79) | better in 3/23, p = 4.9e-5 |
| ResNet-34, random | 22.22 (18.57 to 26.16) | 30.19 | 18.73 | −1.689 | +9.02 (+7.02 to +11.02) | better in 2/23, p = 1.2e-6 |
| Constant median | 13.20 (9.81 to 17.17) | 19.48 | 10.47 | −0.119 | – | – |

Averaged per recording, ResNet-34 reproduces the reported MUST performance but does not beat the constant baseline. Per window, it is significantly worse. The random-split model, best on VitalDB, is the worst on MUST.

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
| `ci_MUST_resnet_{subject,random}_{grouped,non_grouped}.csv` | MUST CIs, per recording (grouped) and per window (non-grouped) |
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

**6. ResNet-34 on MUST**

Open `code.ipynb`, section "MUST test" (needs both `.pt` checkpoints from step 2 and the MUST CSV path). It writes `res_must.csv` (per-window predictions) and the four `ci_MUST_*.csv` files, and prints the Wilcoxon tests.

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
