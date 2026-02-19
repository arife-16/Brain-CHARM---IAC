# Brain-CHARM MVP (fMRI)

This is the Minimum Viable Product (MVP) for applying the **CHARM (Complex Harmonics on Affine Riemannian Manifolds)** embedding to fMRI data, specifically designed for a **Google Colab-first** workflow with the **Stockholm Sleepy Brain Study (ds000201)** dataset.

## 📂 Google Drive Structure

The codebase expects the following structure in your Google Drive. You must mount your Drive to `/content/drive`.

```
/content/drive/MyDrive/
├── ds000201-download/       <-- Raw BIDS Dataset
│   ├── dataset_description.json
│   ├── participants.tsv
│   ├── sub-9001/
│   │   ├── ses-1/
│   │   └── ...
│   └── ...
└── iac_mvp/                 <-- Working Directory (Created automatically)
    ├── runs/                <-- Per-run outputs (targets, metrics)
    └── artifacts/           <-- Heavy computed files (ROI time series, Embeddings)
        ├── roi_timeseries/
        └── charm/
```

**Note:** The code resides in `/content/drive/MyDrive/Brain-CHARM---IAC/mvp` (or wherever you cloned this repo), but data and artifacts are kept separate in `iac_mvp` to keep the repo clean.

## 📓 Notebook Pipeline

Run these notebooks in order. Each notebook saves artifacts that the next one needs.

| # | Notebook | Purpose | Key Outputs |
|---|---|---|---|
| **00** | `00_env_and_paths.ipynb` | **Setup**. Mounts Drive, validates dataset path, creates `paths.json`. | `runs/<id>/paths.json` |
| **01** | `01_index_bids.ipynb` | **Indexing**. Scans BIDS dataset, extracts targets (Sleep Condition, PVT Scores). | `runs/<id>/targets.parquet` |
| **02** | `02_extract_roi_timeseries.ipynb` | **Preprocessing**. Extracts ROI time series using Schaefer Atlas. | `artifacts/roi_timeseries/*.npz` |
| **03** | `03_compute_charm_embeddings.ipynb` | **Feature Extraction**. Computes CHARM embeddings (Quantum Manifold). | `artifacts/charm/*.npz` |
| **04** | `04_build_features_and_baselines.ipynb` | **Aggregation**. Flattens embeddings, computes Lag features, builds `X, y` matrices. | `runs/<id>/features_X.npy`, `y.npy` |
| **05** | `05_train_eval.ipynb` | **Modeling**. Trains Linear Models (Logistic/Ridge) with CV and Permutation Tests. | `metrics.json`, `p_values.json` |

## ⚙️ Configuration & Hyperparameters

Most parameters are defined at the top of each notebook or in `src/config.py` (if used).

### 1. Changing the Atlas
- **Where**: `02_extract_roi_timeseries.ipynb`
- **Variable**: `N_ROIS` (Default: 100)
- **Library**: Uses `nilearn.datasets.fetch_atlas_schaefer_2018`.
- **Note**: Changing this requires re-running **02**, **03**, **04**, **05**.

### 2. Changing CHARM Parameters (`k`, `t`, `sigma`)
- **Where**: `03_compute_charm_embeddings.ipynb`
- **Variables**:
  - `K_DIM`: Embedding dimension (Default: 7)
  - `T_STEPS`: Diffusion times (Default: `[1, 2, 4]`)
  - `sigma`: Bandwidth. Default is heuristic (median distance). To set manually, override `sigma = ...`.
- **Note**: Changing this requires re-running **03**, **04**, **05**.

### 3. Changing Lag Features (`L`)
- **Where**: `04_build_features_and_baselines.ipynb` (Future)
- **Concept**: Time-delay embeddings (Takens' theorem) to capture dynamics.
- **Variable**: `LAG_L` (Default: 0 or small).

## 🛠️ Common Failure Modes & Debugging

### 1. "FileNotFoundError: participants.tsv"
- **Cause**: `DATASET_DIR` in `00_env_and_paths.ipynb` is incorrect.
- **Fix**: Verify the exact path in Google Drive. It must contain `participants.tsv`.

### 2. "MemoryError" or Colab Crash
- **Cause**: Loading too many subjects or too high resolution (e.g., Voxel-wise instead of ROI).
- **Fix**:
  - Ensure `DOWNSAMPLE_TR` > 1 in `03_compute_charm_embeddings.ipynb`.
  - Use `WINDOW_CAP` to limit timepoints (e.g., first 400 TRs).
  - Do **not** try to run CHARM on raw voxels; use the ROI extractor in `02`.

### 3. "NaNs in Embedding"
- **Cause**: Disconnected graph components or numerical instability in `diffuse_and_markov`.
- **Fix**:
  - Check `sigma`. If too small, `W_hat` becomes sparse/disconnected. Increase `sigma`.
  - Check input data `X` for NaNs/Infs using `np.isnan(X).any()`.

### 4. "Permutation p-value is high (> 0.05)"
- **Cause**: The model is not finding signal (Sleep Deprivation is subtle!).
- **Debug**:
  - Check Class Balance in `01_index_bids.ipynb`.
  - Try `T_STEPS = [4, 8]` to look at longer-range dynamics.
  - Switch target from `y_label` (Classification) to `y_value` (Regression) if continuous scores are more robust.

## 📦 Artifacts

- **`runs/`**: Lightweight metadata, metrics, and final predictions. Safe to commit or share.
- **`artifacts/`**: Heavy numpy arrays (Time series, Embeddings). **Do not commit to git.**
