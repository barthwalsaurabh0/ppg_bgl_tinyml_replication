# Non-Invasive Blood Glucose Monitoring via PPG Signals
### Replication of Zeynali et al., *Scientific Reports* (2025)
> **Paper:** "Non-invasive blood glucose monitoring using PPG signals with various deep learning models and implementation using TinyML"  
> **DOI:** https://doi.org/10.1038/s41598-024-84265-8

---

## Overview

This repo replicates the 1-second PPG segmentation + ResNet34 pipeline from the paper. The method:
1. Crops a ±8-minute PPG window around each blood glucose lab measurement
2. Detects cardiac cycle peaks and extracts 1-second windows centered on each peak
3. Filters windows by cosine similarity against a template (threshold: 0.85)
4. Trains a 1D-ResNet34 to regress blood glucose from each cleaned cycle

---

## Repository Structure

```
.
├── cycles_df.py       # Data preprocessing & cycle extraction for vitladb → saves dataset_full.parquet
├── train_all.py       # Model definition, training, evaluation for vitaldb → saves best .pt checkpoint
├── requirements.txt   # Libraries version
├── external_test_median_loso.py # LOSO median prediction cofe for MUST dataset
└── README.md
```

---

## Datasets

| Dataset | Role | Link |
|---|---|---|
| **VitalDB** | Train + Test (6,388 subjects) | https://physionet.org/content/vitaldb/1.0.0/ |
| **MUST** | Train + Test (23 subjects) | https://data.mendeley.com/datasets/37pm7jk7jn/1 | 

After downloading VitalDB, your directory should look like:
```
/path/to/vitaldb/
├── vital_files/
│   ├── 0001.vital
│   ├── 0002.vital
│   └── ...
└── lab_data.csv          # Contains glucose measurements (name == 'gluc')
```

---

## Installation

```bash
pip install -r requirements.txt
```

> **Python:** 3.11
> **PyTorch:** 2.x (CUDA recommended for training)

---

## Step 1 — Build the Dataset

`cycles_df.py` reads the raw `.vital` files, extracts and cleans PPG cycles, and saves a flat parquet file.

**Edit the path at the bottom of `cycles_df.py`:**
```python
vitaldb_path = Path("/your/path/to/vitaldb/")
```

**Run:**
```bash
python cycles_df.py
```

**Output:** `dataset_full.parquet` with columns:

| Column | Description |
|---|---|
| `cycle` | 1-D numpy array of length 100 (1 s @ 100 Hz) |
| `glucose_value` | Blood glucose label (mg/dL) |
| `subject_id` | Patient case ID |

**Key pipeline steps inside `cycles_df.py`:**

| Step | Function | Detail |
|---|---|---|
| Load PPG | `get_ppg()` | Reads `.vital` file, extracts `SNUADC/PLETH` track at 100 Hz |
| Load glucose | `get_gluc()` | Filters `lab_data.csv` for `name == 'gluc'` |
| Crop window | `segmentation()` | ±8 min (48,000 samples) around each glucose timestamp |
| Filter signal | `butter_bandpass_filter()` | Butterworth band-pass 0.5–8 Hz, order 3 |
| Peak detection | `detect_peaks()` | Local maxima with height > 20 and min distance 80 samples (0.8 s) |
| Extract cycles | `extract_clean_cycles()` | 1-s window centred on each peak; keeps windows with exactly 1 internal peak |
| Quality filter | cosine similarity | Discard cycles with similarity < 0.85 vs. the mean template |

---

## Step 2 — Train the Model

```bash
# Random 70/15/15 split (matches paper's primary experiment)
python train_all.py dataset_full.parquet random

# Subject-wise 70/15/15 split (stricter generalisation test)
python train_all.py dataset_full.parquet subject
```

**Hyperparameters (matching the paper):**

| Parameter | Value |
|---|---|
| Epochs | 60 |
| Batch size | 8192 |
| Optimizer | Adam (lr=1e-3, weight_decay=1e-4) |
| LR scheduler | ReduceLROnPlateau (factor=0.5, patience=5) |
| Loss | MSE |
| Train/Val/Test | 70% / 15% / 15% |

**Output:** `best_resnet34_random_split_ppg_100_epochs.pt`

---

## Model Architecture — ResNet34 (1D)

```
Input (B, 1, 100)
  │
  ├─ Conv1d(1→64, k=3, s=1) → BN → ReLU
  │
  ├─ Layer1: 3 × ResBlock(64→64,  s=1)
  ├─ Layer2: 4 × ResBlock(64→128, s=2)
  ├─ Layer3: 6 × ResBlock(128→256, s=2)
  ├─ Layer4: 3 × ResBlock(256→512, s=2)
  │
  ├─ GlobalAvgPool1d → Flatten (B, 512)
  │
  ├─ Linear(512→256) → ReLU
  ├─ Linear(256→128) → ReLU
  └─ Linear(128→1)          ← glucose prediction (mg/dL)

Trainable parameters: ~7,382,337
```

Each `ResBlock` has two Conv1d(k=3) + BN + ReLU layers with a projection shortcut when stride > 1 or channels change.

---

<!-- ## Expected Results

### VitalDB test set (random split)

| Metric | Paper | 
|---|---|
| RMSE | 27.48 mg/dL |
| MAE | 18.54 mg/dL |
| MARD | 15.53 % |
| R² | 0.40 |
| CEG Zone A | 72.6 % |
| CEG Zone B | 25.9 % |

### MUST test set (cross-dataset, zero-shot)

| Metric | Paper |
|---|---|
| RMSE | 19.7 mg/dL |
| MAE | 14.8 mg/dL |
| MARD | 12.8 % |
| CEG Zone A | 76.6 % |
| CEG Zone B | 23.4 % |

> 100% clinical acceptance = Zone A + Zone B = 100% -->

---

## Evaluation Metrics

The `get_metrics()` function in `train_all.py` computes:

- **MAE** — Mean Absolute Error
- **RMSE** — Root Mean Squared Error  
- **R²** — Coefficient of Determination
- **MARD** — Mean Absolute Relative Difference (%)
- **CEG** — Clarke Error Grid zone percentages (A–E)

---

Using Paper’s Exact Algorithm (Test Dataset)

| Metric     | Random Split | Subject-wise Split |
| ---------- | ------------ | ------------------ |
| RMSE       | 22.22 mg/dL  | 32.79 mg/dL        |
| MAE        | 13.67 mg/dL  | 24.53 mg/dL        |
| MARD       | 12.00 %      | 22.02 %            |
| R²         | 0.6068       | 0.0034             |
| CEG Zone A | 82.26 %      | 55.96 %            |
| CEG Zone B | 16.52 %      | 40.98 %            |
| CEG Zone C | 0.07 %       | 0.01 %             |
| CEG Zone D | 1.15 %       | 3.06 %             |
| CEG Zone E | 0.01 %       | 0.0 %              |


---

Predictiion from just median on train data set based on subject-wise split is

| Metric     | Subject-wise Split |
| ---------- | ------------------ |
|MAE:  |24.24 mg/dL|
|RMSE: |33.68 mg/dL|
|R2:   |-0.0515|
|MARD: |20.64 %|
|CEG:  |{'A': 58.24, 'B': 38.7, 'C': 0.0, 'D': 3.06, 'E': 0.0}|

---

The paper specifies a **height threshold of 20**, which appears to be too high. As a result, many peaks are not identified during segmentation. And for most of the subject segments not even a single peak is detected. 
For example, in *Subject 0384*, several peaks remain undetected in certain regions:

![Undetected Peaks in Subject 0384](subject_384.png)


We evaluated a modified approach by removing the height threshold and instead employing `neurokit.ppg_peaks()` for peak detection, which is expected to provide more robust and reliable identification of peaks.

The results obtained over 50 epochs are:
| Metric     | Random Split | Subject-wise Split |
| ---------- | ------------ | ------------------ |
| MAE        | 14.98 mg/dL  | 26.31 mg/dL        |
| RMSE       | 24.50 mg/dL  | 35.87 mg/dL        |
| R²         | 0.5423       | -0.0464            |
| MARD       | 12.56 %      | 22.67 %            |
| CEG Zone A | 80.12 %      | 53.75 %            |
| CEG Zone B | 18.71 %      | 43.95 %            |
| CEG Zone C | 0.10 %       | 0.07 %             |
| CEG Zone D | 1.07 %       | 2.22 %             |
| CEG Zone E | 0.01 %       | 0.0 %              |


Total number of cycles detected from the original peak threshold method is 2,961,670 and total cycles generated using neurokit method is 7,796,335.   

## Notes & Tips

- **Parallelism:** `cycles_df.py` uses `ProcessPoolExecutor`. Set `max_workers` to match your CPU count; defaults to `os.cpu_count()`.
- **Memory:** The full VitalDB parquet can be several GB. Ensure sufficient RAM before training.
- **Reproducibility:** Both scripts are seeded (`seed=42`). Results may vary slightly across GPU hardware due to non-deterministic CUDA ops.

---

## Citation

```bibtex
@article{lee_vitaldb_2022,
	title = {{VitalDB}, a high-fidelity multi-parameter vital signs database in surgical patients},
	volume = {9},
	issn = {2052-4463},
	url = {https://www.nature.com/articles/s41597-022-01411-5},
	doi = {10.1038/s41597-022-01411-5},
	language = {en},
	number = {1},
	urldate = {2026-02-26},
	journal = {Scientific Data},
	author = {Lee, Hyung-Chul and Park, Yoonsang and Yoon, Soo Bin and Yang, Seong Mi and Park, Dongnyeok and Jung, Chul-Woo},
	month = jun,
	year = {2022},
	pages = {279},
	file = {Full Text:C\:\\Users\\Saurabh\\Zotero\\storage\\BC9KN5BI\\Lee et al. - 2022 - VitalDB, a high-fidelity multi-parameter vital signs database in surgical patients.pdf:application/pdf},
}

@misc{ali__kermani_dataset_2023,
	title = {The dataset of photoplethysmography signals collected from a pulse sensor to measure blood glucose level},
	copyright = {Creative Commons Attribution 4.0 International},
	url = {https://data.mendeley.com/datasets/37pm7jk7jn/1},
	doi = {10.17632/37PM7JK7JN.1},
	urldate = {2026-02-26},
	publisher = {Mendeley},
	author = {{Ali  Kermani}},
	collaborator = {{Ali  Kermani} and {Hossein Esmaeili}},
	month = jun,
	year = {2023},
}

```