# CNN-Based Content-Adaptive Embedding Strength Prediction for Medical Image Watermarking

A complete, leakage-free research implementation combining **1-level 2D Haar DWT – Real Schur – SVD** medical image watermarking with **continuous embedding strength ($\alpha$) prediction** using **ResNet18 transfer-learning regression** and a **standalone XGBoost regressor baseline**, evaluated across `45` retinal fundus images (`diabetic_retinopathy`, `glaucoma`, `healthy`) and `7` attack scenarios.

> **Status:** Complete & Verified (`17/17` automated `pytest` tests passing + live Streamlit browser E2E verified). All reported numbers come strictly from actual experimental runs.

---

## Key Highlights

| Metric / Outcome | Value |
| --- | --- |
| **Dataset (`Data/`)** | `45` retinal fundus JPEGs (`3504 × 2336` RGB; `15` per class; `0` duplicates/corrupted) |
| **Alpha Sweep Trials** | `2,835` (`45` images × `9` alphas × `7` attack scenarios) |
| **Approved Adaptive Range** | $\alpha \in [0.03, 0.10]$ (`45/45` feasible optimal labels: `14` at `0.05`, `31` at `0.08`) |
| **ResNet18 (5-Fold OOF)** | `MAE = 0.008105`, `RMSE = 0.011149`, `R² = 0.3556`, `42.96 MB`, `39.05 ms/img` |
| **XGBoost (5-Fold OOF)** | `MAE = 0.009334`, `RMSE = 0.011665`, `R² = 0.2946`, `0.073 MB`, `64.18 ms/img` |
| **Adaptive Watermarking (`45/45` Feasible)** | ResNet18: `44.89 dB` PSNR, `0.9958` SSIM, `0.9631` NC \| XGBoost: `45.04 dB` PSNR, `0.9958` SSIM, `0.9626` NC |
| **Fixed `0.05` vs `0.08` Tradeoff** | Fixed `0.05` fails `NC >= 0.94` on `29/45` images (`16/45` feasible); Fixed `0.08` drops PSNR to `44.06 dB` |

---

## System Architecture

```mermaid
flowchart LR
    A["Raw Medical Image (3504x2336 RGB)"] --> B["Conservative Border Crop & 512x512 RGB Pad"]
    B --> C{"Alpha Predictor"}
    C -->|"Primary CNN"| D["ResNet18 Regressor (224x224 -> Bounded Sigmoid [0.03, 0.10])"]
    C -->|"Separate Baseline"| E["XGBoost Regressor (30 Handcrafted Features)"]
    D --> F["Alpha Range Validation [0.03, 0.10]"]
    E --> F
    F --> G["YCrCb -> 2D Haar DWT (LL) -> Real Schur -> SVD Embedding"]
    B --> G
    W["64x64 Binary Watermark"] --> G
    G --> H["Watermarked Image + extraction_context.npz"]
    H --> I["Attack Simulation (JPEG, Noise, Blur, Median)"]
    I --> J["Non-Blind DWT-Schur-SVD Extraction"]
    J --> K["PSNR, SSIM, NC, BER Evaluation"]
```

---

## 1. Dataset Inspection & Preprocessing

- **Source (`Data/`):** `45` retinal fundus photographs (`15` Diabetic Retinopathy, `15` Glaucoma, `15` Healthy), `3504 × 2336` RGB.
- **Duplicate & Integrity Audit:** `0` unreadable, `0` corrupted, `0` exact file/pixel duplicates, `0` near-duplicates (`256`-bit center-ROI dHash threshold `20`; closest pair distance `43/256`).
- **Preprocessing (`medical_watermarking/data/processed/`):** EXIF orientation normalization, conservative black-margin cropping, aspect-ratio-preserving resize (`365 × 512`), and zero-padding to `512 × 512` lossless PNG.
- **Leakage-Free Splitting (`medical_watermarking/data/splits/cv_folds.csv`):** `5`-fold `StratifiedGroupKFold` (`9` validation / `36` training images per fold, `3` per class, `0` group overlaps).

<p align="center">
  <img src="medical_watermarking/outputs/inspection/image_contact_sheet.png" alt="Dataset Contact Sheet" width="88%"/>
</p>
<p align="center">
  <img src="medical_watermarking/outputs/inspection/image_dimensions_distribution.png" alt="Image Dimensions and Class Distribution" width="82%"/>
</p>
<p align="center">
  <img src="medical_watermarking/outputs/inspection/preprocessing_before_after.png" alt="Preprocessing Before and After" width="88%"/>
</p>

<details>
<summary><strong>Per-Class Preprocessing Comparisons (Click to Expand)</strong></summary>

| Diabetic Retinopathy | Glaucoma | Healthy |
| :---: | :---: | :---: |
| ![DR 01](medical_watermarking/outputs/inspection/preprocessing_comparisons/diabetic_retinopathy__01_dr_comparison.png) | ![Glaucoma 01](medical_watermarking/outputs/inspection/preprocessing_comparisons/glaucoma__01_g_comparison.png) | ![Healthy 01](medical_watermarking/outputs/inspection/preprocessing_comparisons/healthy__01_h_comparison.png) |
| ![DR 02](medical_watermarking/outputs/inspection/preprocessing_comparisons/diabetic_retinopathy__02_dr_comparison.png) | ![Glaucoma 02](medical_watermarking/outputs/inspection/preprocessing_comparisons/glaucoma__02_g_comparison.png) | ![Healthy 02](medical_watermarking/outputs/inspection/preprocessing_comparisons/healthy__02_h_comparison.png) |

</details>

---

## 2. DWT-Schur-SVD Watermarking & Alpha-Label Sweep

1. **Reference Watermark (`64 × 64` Binary PNG):**

<p align="center">
  <img src="medical_watermarking/watermark/research_watermark.png" alt="64x64 Binary Research Watermark" width="140"/>
</p>

2. **Numerical Verification (`watermark_verification.json`):**
   - 2D Haar DWT max absolute reconstruction error: `4.44e-16`
   - Real Schur decomposition max error: `1.17e-14` (`orthogonality error: 1.24e-14`)
   - SVD reconstruction max error: `1.02e-13`
   - Non-blind extraction metadata (`S_h`, `U_w`, `V_w^T`, `alpha`) is serialized to `extraction_context.npz` for cross-session extraction.

3. **Alpha Sweep (`2,835` Trials Across `9` Alphas × `7` Attack Scenarios):**
   - Constrained optimal-alpha objective (`PSNR >= 40 dB`, `SSIM >= 0.99`, `mean attacked NC >= 0.94`, `mean attacked BER <= 0.06`) selected `0.05` (`14` images) and `0.08` (`31` images).

| Imperceptibility: Alpha vs PSNR | Imperceptibility: Alpha vs SSIM |
| :---: | :---: |
| ![Alpha vs PSNR](medical_watermarking/outputs/graphs/alpha_vs_psnr.png) | ![Alpha vs SSIM](medical_watermarking/outputs/graphs/alpha_vs_ssim.png) |

| Robustness: Alpha vs NC | Robustness: Alpha vs BER |
| :---: | :---: |
| ![Alpha vs NC](medical_watermarking/outputs/graphs/alpha_vs_nc.png) | ![Alpha vs BER](medical_watermarking/outputs/graphs/alpha_vs_ber.png) |

<p align="center">
  <img src="medical_watermarking/outputs/graphs/attack_recovery_grid.png" alt="Watermark Recovery Under Attacks" width="90%"/>
</p>

---

## 3. Model Training & Evaluation (ResNet18 vs. Standalone XGBoost)

- **ResNet18 Regression (`src/models/resnet18_regressor.py`):** ImageNet-1K initial weights loaded explicitly from local cache (`allow_download=False`), `Dropout(0.4) -> Linear(512, 128) -> ReLU -> Dropout(0.2) -> Linear(128, 1)`, bounded sigmoid output in `[0.03, 0.10]`, `SmoothL1Loss(beta=0.01)`, `AdamW`, `8`-epoch frozen warmup + differential fine-tuning, `ReduceLROnPlateau`, early stopping, and train-only augmentation.
- **XGBoost Baseline (`src/models/xgboost_regressor.py`):** Completely separate `XGBRegressor` trained on `30` handcrafted intensity, contrast, edge-density, GLCM texture, histogram, and RGB channel features using the identical `5`-fold `StratifiedGroupKFold` splits.

### 5-Fold Cross-Validation Results (`N = 45`, Out-of-Fold)

| Fold | ResNet18 Best Epoch | ResNet18 MAE | ResNet18 RMSE | ResNet18 R² | XGBoost MAE | XGBoost RMSE | XGBoost R² |
| :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0` | `20` | `0.010964` | `0.012222` | `0.327762` | `0.010279` | `0.013823` | `0.140101` |
| `1` | `18` | `0.004966` | `0.007058` | `0.750919` | `0.007487` | `0.010797` | `0.417142` |
| `2` | `5` | `0.009386` | `0.013447` | `-0.162479` | `0.011286` | `0.012632` | `-0.025776` |
| `3` | `10` | `0.010434` | `0.012444` | `0.303208` | `0.009823` | `0.011882` | `0.364670` |
| `4` | `4` | `0.004775` | `0.009306` | `0.025711` | `0.007796` | `0.008481` | `0.190746` |
| **OOF (`N=45`)** | — | **`0.008105`** | **`0.011149`** | **`0.355613`** | **`0.009334`** | **`0.011665`** | **`0.294576`** |

<p align="center">
  <img src="medical_watermarking/outputs/graphs/resnet18_loss_curves.png" alt="ResNet18 Training and Validation Loss Curves" width="90%"/>
</p>
<p align="center">
  <img src="medical_watermarking/outputs/graphs/cv_fold_performance.png" alt="5-Fold CV Performance" width="85%"/>
</p>

| ResNet18 Actual vs Predicted | ResNet18 Residuals |
| :---: | :---: |
| ![ResNet18 Actual vs Predicted](medical_watermarking/outputs/graphs/resnet18_actual_vs_predicted.png) | ![ResNet18 Residuals](medical_watermarking/outputs/graphs/resnet18_residuals.png) |

| XGBoost Actual vs Predicted | XGBoost Residuals |
| :---: | :---: |
| ![XGBoost Actual vs Predicted](medical_watermarking/outputs/graphs/xgboost_actual_vs_predicted.png) | ![XGBoost Residuals](medical_watermarking/outputs/graphs/xgboost_residuals.png) |

<p align="center">
  <img src="medical_watermarking/outputs/graphs/xgboost_feature_importance.png" alt="XGBoost Feature Importance" width="76%"/>
</p>

---

## 4. Research Comparison: Fixed-Alpha vs. ResNet18 vs. XGBoost

| Strategy (`N = 45` Images × `7` Scenarios) | Feasible (`45`) | Mean Alpha (± Std) | Alpha MAE | Alpha RMSE | Mean PSNR (dB) | Mean SSIM | Mean Attacked NC | Mean Attacked BER | Model Size (MB) | Inference Time (ms) | Embed / Extract (ms) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Fixed Alpha (`0.05`)** | `16 / 45` | `0.0500 ± 0.0000` | — | — | `47.7930` | `0.99627` | `0.93599` | `0.04717` | `0.000` | `0.00` | `83.05 / 75.05` |
| **Fixed Alpha (`0.08`)** | `45 / 45` | `0.0800 ± 0.0000` | — | — | `44.0606` | `0.99564` | `0.96759` | `0.02411` | `0.000` | `0.00` | `79.92 / 73.59` |
| **ResNet18 Adaptive (OOF)** | **`45 / 45`** | `0.0721 ± 0.0092` | **`0.008105`** | **`0.011149`** | `44.8855` | `0.99581` | `0.96314` | `0.02745` | `42.965` | `39.05` | `78.60 / 71.59` |
| **XGBoost Adaptive (OOF)** | **`45 / 45`** | `0.0703 ± 0.0074` | `0.009334` | `0.011665` | `45.0367` | `0.99584` | `0.96264` | `0.02784` | **`0.073`** | `64.18` | `82.20 / 74.60` |

<p align="center">
  <img src="medical_watermarking/outputs/graphs/comparison_imperceptibility_robustness.png" alt="Imperceptibility and Robustness Comparison" width="90%"/>
</p>
<p align="center">
  <img src="medical_watermarking/outputs/graphs/comparison_per_attack_nc.png" alt="Per-Attack NC Comparison" width="88%"/>
</p>
<p align="center">
  <img src="medical_watermarking/outputs/graphs/comparison_efficiency_and_alpha_error.png" alt="Alpha Error, Inference Time, and Model Size Comparison" width="90%"/>
</p>

---

## 5. Repository Structure

```text
CNN/
├── Data/                                          # Original 45 retinal fundus JPEGs (diabetic_retinopathy, glaucoma, healthy)
└── medical_watermarking/
    ├── app/streamlit_app.py                       # 10-section interactive Streamlit UI (explicit Run buttons + downloads)
    ├── configs/default.yaml                       # Pipeline, watermarking, and model hyperparameters
    ├── data/
    │   ├── metadata/                              # alpha_labels.csv, dataset_report.csv/.json
    │   ├── processed/                             # 45 lossless 512x512 PNGs + preprocessing_manifest.csv
    │   └── splits/                                # cv_folds.csv, train_val_test_split.csv, split_summary.json
    ├── models/checkpoints/                        # resnet18_best.pt, resnet18_fold_{0..4}_best.pt, xgboost_best.json, xgboost_fold_{0..4}.json
    ├── outputs/
    │   ├── experiments/                           # alpha_sweep_results.csv, CV histories, OOF predictions, model_comparison_*.csv
    │   ├── graphs/                                # All 15 analytical & comparison PNG plots
    │   ├── inspection/                            # Contact sheet, dimension distributions, preprocessing comparisons
    │   ├── metrics/                               # watermark_verification.json, resnet18_evaluation.json, xgboost_evaluation.json, research_comparison.json
    │   ├── PROJECT_AUDIT_REPORT.pdf               # Full 8-page technical project audit PDF
    │   └── SUPERVISOR_BRIEF.pdf                   # 2-page supervisor summary & Q&A brief PDF
    ├── src/                                       # dataset, preprocessing, watermarking, attacks, metrics, label_generation, models, training, inference, visualization, utils
    ├── tests/                                     # 17 automated pytest tests across Steps 1–3 & Streamlit UI
    ├── watermark/research_watermark.png           # 64x64 binary watermark
    ├── main.py                                    # CLI pipeline & inference entrypoint
    ├── requirements.txt
    ├── README.md
    ├── PROJECT_DOCUMENTATION.md                   # Complete academic documentation
    ├── PROJECT_PROGRESS.md                        # Step-by-step development log
    └── FINAL_VERIFICATION_REPORT.md               # Verification & live browser test report
```

---

## 6. Quick Start & Exact Reproduction Commands (Windows PowerShell)

```powershell
# 1. Navigate to project directory
cd medical_watermarking

# 2. Create virtual environment and install dependencies
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. Verify environment & CUDA availability
.\.venv\Scripts\python.exe main.py --verify-env

# 4. Run full end-to-end pipeline (Steps 1–3 + Research Comparison)
.\.venv\Scripts\python.exe main.py --step all

# 5. Run adaptive inference on a single unseen medical image
.\.venv\Scripts\python.exe main.py --infer ..\Data\healthy\01_h.jpg --model-type resnet18

# 6. Launch interactive Streamlit research interface
.\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py

# 7. Run all 17 automated unit & UI integration tests
.\.venv\Scripts\python.exe -m pytest -p no:cacheprovider -v tests
```

---

## 7. Documentation & PDF Reports

- **Full Technical Documentation:** [PROJECT_DOCUMENTATION.md](medical_watermarking/PROJECT_DOCUMENTATION.md)
- **Progress Log:** [PROJECT_PROGRESS.md](medical_watermarking/PROJECT_PROGRESS.md)
- **Final Verification Report:** [FINAL_VERIFICATION_REPORT.md](medical_watermarking/FINAL_VERIFICATION_REPORT.md)
- **8-Page Technical Audit (PDF):** [PROJECT_AUDIT_REPORT.pdf](medical_watermarking/outputs/PROJECT_AUDIT_REPORT.pdf)
- **2-Page Supervisor Brief (PDF):** [SUPERVISOR_BRIEF.pdf](medical_watermarking/outputs/SUPERVISOR_BRIEF.pdf)
