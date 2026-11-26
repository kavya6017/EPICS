# Project Progress Log

**Project:** CNN-Based Content-Adaptive Embedding Strength Prediction for Medical Image Watermarking

---

## Step 1: Environment Setup, Dataset Discovery, Inspection, Preprocessing & Splitting (Completed)

### 1.1 Environment & Dependencies
- Python `3.12.6` virtual environment at `medical_watermarking\.venv`.
- Verified packages: `torch 2.15.0+cpu`, `torchvision 0.29.2+cpu`, `opencv-python 5.1.0`, `numpy 2.5.5`, `scipy 1.18.1`, `PyWavelets 1.8.0`, `scikit-image 0.26.0`, `scikit-learn 1.9.1`, `xgboost 3.4.1`, `matplotlib 3.11.2`, `pandas 3.1.1`, `streamlit 1.67.0`, `PyYAML 6.0.4`, `pytest 9.2.0`.
- CUDA detection: `cuda_available = False` (`0` CUDA devices).

### 1.2 Dataset Discovery & Inspection Results
- **Source path (untouched):** `C:\Users\HP\Desktop\CNN\Data`
- **Total images:** `45` (`diabetic_retinopathy`: 15, `glaucoma`: 15, `healthy`: 15)
- **Format & color:** `45/45` JPEG, `3504 x 2336`, `3`-channel RGB (`0` pseudo-grayscale).
- **File sizes:** min `825.19 KB`, max `2392.40 KB`, mean `1533.48 KB`, median `1856.15 KB`, total `67.389 MB`.
- **Integrity & duplicates:** `0` unreadable, `0` corrupted, `0` exact file duplicates, `0` exact pixel duplicates, `0` near-duplicates (256-bit center-ROI dHash threshold `20`; closest pair Hamming distance `43/256`).
- **Patient identifiers:** Not available (`0` patient EXIF tags).

### 1.3 Preprocessing & Leakage-Free Splitting
- Preprocessed all `45` images into `data/processed/images/<class>/*.png` (`512 x 512`, lossless PNG) with `data/processed/preprocessing_manifest.csv`.
- Holdout split (`data/splits/train_val_test_split.csv`, seed `42`): `33` train (`11`/class), `6` val (`2`/class), `6` test (`2`/class).
- Cross-validation (`data/splits/cv_folds.csv`): `5`-fold `StratifiedGroupKFold` (`9` images/fold, `3`/class), `0` group overlaps.

---

## Step 2: DWT-Schur-SVD Watermarking & Optimal-Alpha Label Generation (Completed)

- Generated `64 x 64` binary research watermark (`watermark/research_watermark.png`).
- Verified decomposition accuracy (`DWT max error = 4.44e-16`, `Schur max error = 1.17e-14`, `SVD max error = 1.02e-13`).
- Executed `2,835` sweep trials (`45 images × 9 alphas × 7 attacks`), saved to `outputs/experiments/alpha_sweep_results.csv`.
- Generated constrained optimal `alpha_labels.csv`: `45 / 45` feasible images (`14` at `0.05`, `31` at `0.08`; mean `0.07067 ± 0.01405`, mean `PSNR = 45.1747 dB`, mean `SSIM = 0.99585`, mean attacked `NC = 0.96019`, mean attacked `BER = 0.02961`).

---

## Step 3: ResNet18 Regression, XGBoost Baseline, Adaptive Pipeline, Comparison, Streamlit & Verification (Completed)

### 3.1 ResNet18 Continuous Alpha Regression (`src/models/resnet18_regressor.py`, `src/training/resnet_trainer.py`)
- Adapted pretrained `ResNet18` (`ImageNet-1K` natural-image weights loaded explicitly from local cache `resnet18-f37072fd.pth` with `allow_download=False`) for `3`-channel RGB medical images (also supporting `1`-channel adaptation via averaged `conv1` weights).
- Replaced classification head with `Dropout(0.4) -> Linear(512, 128) -> ReLU -> Dropout(0.2) -> Linear(128, 1)` followed by bounded sigmoid scaling into `[0.03, 0.10]`.
- Trained via `5`-fold `StratifiedGroupKFold` (`36` train / `9` val per fold) with train-only augmentation, `8`-epoch backbone freeze warmup (`lr=1e-3`), differential unfreezing (`backbone_lr=5e-5`, `head_lr=3e-4`), `SmoothL1Loss(beta=0.01)`, `AdamW`, `ReduceLROnPlateau`, and early stopping (`patience=10`).
- **Actual 5-Fold OOF Results (`N = 45`):**
  - `MAE = 0.008105` (fold mean `0.008105 ± 0.003008`)
  - `RMSE = 0.011149` (fold mean `0.010895 ± 0.002642`)
  - `R² = 0.355613` (`mean_bias = -0.001466`, `max_abs_error = 0.027148`)
  - Best fold: Fold `1` (`best_epoch = 18`, `val_loss = 0.002129`, `MAE = 0.004966`, `RMSE = 0.007058`, `R² = 0.750919`)
  - Saved checkpoints: `models/checkpoints/resnet18_fold_{0..4}_best.pt`, `models/checkpoints/resnet18_best.pt` (`42.96 MB`).

### 3.2 Standalone XGBoost Regressor Baseline (`src/models/xgboost_regressor.py`, `src/training/xgboost_trainer.py`)
- Extracted `30` handcrafted features per image (intensity mean/std, Shannon entropy, RMS/Michelson/IQR contrast, Canny edge density, Sobel gradients, Laplacian variance, GLCM texture properties, histogram percentiles/skew/kurtosis, and RGB channel stats).
- Trained standalone `XGBRegressor` on the exact same `alpha_labels.csv` and `5`-fold `cv_folds.csv` splits (`StandardScaler` fit strictly per training fold).
- **Actual 5-Fold OOF Results (`N = 45`):**
  - `MAE = 0.009334` (fold mean `0.009334 ± 0.001637`)
  - `RMSE = 0.011665` (fold mean `0.011523 ± 0.002027`)
  - `R² = 0.294576` (`mean_bias = 0.000356`, `max_abs_error = 0.027098`)
  - Top features: `r_std` (`0.0950`), `hist_p50` (`0.0903`), `std_intensity` (`0.0756`), `g_mean` (`0.0649`), `r_mean` (`0.0611`).
  - Saved checkpoints: `models/checkpoints/xgboost_fold_{0..4}.json`, `models/checkpoints/xgboost_best.json` (`0.073 MB`).

### 3.3 Adaptive Inference, Research Comparison, Streamlit UI & Testing
- Built `AdaptiveWatermarkingPipeline` (`src/inference/pipeline.py`) and verified CLI inference (`--infer Data/healthy/01_h.jpg --model-type resnet18` -> `alpha = 0.07394`, `PSNR = 44.64 dB`, `SSIM = 0.99634`, `NC = 1.0`, `BER = 0.0`).
- Evaluated Fixed-Alpha (`0.05`, `0.08`), ResNet18 Adaptive (OOF), and XGBoost Adaptive (OOF) across all `45` images × `7` attack scenarios (`outputs/experiments/model_comparison_summary.csv` and `outputs/graphs/comparison_*.png`).
- Built 10-section Streamlit research app (`app/streamlit_app.py`) with explicit Run buttons for Alpha Prediction, Watermark Embedding, Watermark Extraction, and Attack Simulation (no auto-execution on page navigation), `st.download_button` exports (watermarked PNG, extracted watermark PNG, `.npz` extraction metadata, attacked PNG, JSON metrics, CSV reports), and graceful error handling for missing models/files/metadata.
- Added extraction context persistence (`save_extraction_context` / `load_extraction_context` in `src/watermarking/dwt_schur_svd.py`) saving `extraction_context.npz` during inference and Streamlit embedding.
- Verified all `17 / 17` tests (`tests/test_step1_pipeline.py`, `tests/test_step2_watermarking.py`, `tests/test_step3_models_and_pipeline.py`) pass via `pytest -p no:cacheprovider -v`, plus live headless Microsoft Edge browser verification of the Streamlit app.
- Documented final verification results in `FINAL_VERIFICATION_REPORT.md`.
