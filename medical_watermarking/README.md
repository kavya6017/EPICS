# CNN-Based Content-Adaptive Embedding Strength Prediction for Medical Image Watermarking

A complete, leakage-free research codebase combining **1-level 2D Haar DWT – Real Schur – SVD** medical image watermarking with **continuous embedding strength ($\alpha$) prediction** using **ResNet18 transfer-learning regression** and a **standalone XGBoost regressor baseline**, evaluated across `45` retinal fundus images (`diabetic_retinopathy`, `glaucoma`, `healthy`) and `7` attack scenarios.

> **Status:** Complete & Verified (`17/17` automated `pytest` tests passing + live Streamlit browser E2E verified). All reported numbers come strictly from actual experimental runs.

---

## Key Highlights

| Metric / Outcome | Value |
| --- | --- |
| **Dataset (`..\Data\`)** | `45` retinal fundus JPEGs (`3504 × 2336` RGB; `15` per class; `0` duplicates/corrupted) |
| **Alpha Sweep Trials** | `2,835` (`45` images × `9` alphas × `7` attack scenarios) |
| **Approved Adaptive Range** | $\alpha \in [0.03, 0.10]$ (`45/45` feasible optimal labels: `14` at `0.05`, `31` at `0.08`) |
| **ResNet18 (5-Fold OOF)** | `MAE = 0.008105`, `RMSE = 0.011149`, `R² = 0.3556`, `42.96 MB`, `39.05 ms/img` |
| **XGBoost (5-Fold OOF)** | `MAE = 0.009334`, `RMSE = 0.011665`, `R² = 0.2946`, `0.073 MB`, `64.18 ms/img` |
| **Adaptive Watermarking (`45/45` Feasible)** | ResNet18: `44.89 dB` PSNR, `0.9958` SSIM, `0.9631` NC \| XGBoost: `45.04 dB` PSNR, `0.9958` SSIM, `0.9626` NC |
| **Fixed `0.05` vs `0.08` Tradeoff** | Fixed `0.05` fails `NC >= 0.94` on `29/45` images (`16/45` feasible); Fixed `0.08` drops PSNR to `44.06 dB` |

---

## 1. Dataset Inspection & Preprocessing

<p align="center">
  <img src="outputs/inspection/image_contact_sheet.png" alt="Dataset Contact Sheet" width="88%"/>
</p>
<p align="center">
  <img src="outputs/inspection/image_dimensions_distribution.png" alt="Image Dimensions and Class Distribution" width="82%"/>
</p>
<p align="center">
  <img src="outputs/inspection/preprocessing_before_after.png" alt="Preprocessing Before and After" width="88%"/>
</p>

<details>
<summary><strong>Per-Class Preprocessing Comparisons (Click to Expand)</strong></summary>

| Diabetic Retinopathy | Glaucoma | Healthy |
| :---: | :---: | :---: |
| ![DR 01](outputs/inspection/preprocessing_comparisons/diabetic_retinopathy__01_dr_comparison.png) | ![Glaucoma 01](outputs/inspection/preprocessing_comparisons/glaucoma__01_g_comparison.png) | ![Healthy 01](outputs/inspection/preprocessing_comparisons/healthy__01_h_comparison.png) |
| ![DR 02](outputs/inspection/preprocessing_comparisons/diabetic_retinopathy__02_dr_comparison.png) | ![Glaucoma 02](outputs/inspection/preprocessing_comparisons/glaucoma__02_g_comparison.png) | ![Healthy 02](outputs/inspection/preprocessing_comparisons/healthy__02_h_comparison.png) |

</details>

---

## 2. Reference Watermark & Alpha-Label Sweep

<p align="center">
  <img src="watermark/research_watermark.png" alt="64x64 Binary Research Watermark" width="140"/>
</p>

| Alpha vs PSNR | Alpha vs SSIM |
| :---: | :---: |
| ![Alpha vs PSNR](outputs/graphs/alpha_vs_psnr.png) | ![Alpha vs SSIM](outputs/graphs/alpha_vs_ssim.png) |

| Alpha vs NC | Alpha vs BER |
| :---: | :---: |
| ![Alpha vs NC](outputs/graphs/alpha_vs_nc.png) | ![Alpha vs BER](outputs/graphs/alpha_vs_ber.png) |

<p align="center">
  <img src="outputs/graphs/attack_recovery_grid.png" alt="Watermark Recovery Under Attacks" width="90%"/>
</p>

---

## 3. Model Training & Evaluation (ResNet18 vs. XGBoost)

<p align="center">
  <img src="outputs/graphs/resnet18_loss_curves.png" alt="ResNet18 Training and Validation Loss Curves" width="90%"/>
</p>
<p align="center">
  <img src="outputs/graphs/cv_fold_performance.png" alt="5-Fold CV Performance" width="85%"/>
</p>

| ResNet18 Actual vs Predicted | ResNet18 Residuals |
| :---: | :---: |
| ![ResNet18 Actual vs Predicted](outputs/graphs/resnet18_actual_vs_predicted.png) | ![ResNet18 Residuals](outputs/graphs/resnet18_residuals.png) |

| XGBoost Actual vs Predicted | XGBoost Residuals |
| :---: | :---: |
| ![XGBoost Actual vs Predicted](outputs/graphs/xgboost_actual_vs_predicted.png) | ![XGBoost Residuals](outputs/graphs/xgboost_residuals.png) |

<p align="center">
  <img src="outputs/graphs/xgboost_feature_importance.png" alt="XGBoost Feature Importance" width="76%"/>
</p>

---

## 4. Research Comparison

| Strategy (`N = 45`, OOF) | Feasible | Mean Alpha (± Std) | Alpha MAE | Alpha RMSE | Mean PSNR (dB) | Mean SSIM | Mean Attacked NC | Mean Attacked BER | Model Size (MB) | Inference (ms) | Embed / Extract (ms) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Fixed Alpha (`0.05`)** | `16 / 45` | `0.0500 ± 0.0000` | — | — | `47.7930` | `0.99627` | `0.93599` | `0.04717` | `0.000` | `0.00` | `83.05 / 75.05` |
| **Fixed Alpha (`0.08`)** | `45 / 45` | `0.0800 ± 0.0000` | — | — | `44.0606` | `0.99564` | `0.96759` | `0.02411` | `0.000` | `0.00` | `79.92 / 73.59` |
| **ResNet18 Adaptive (OOF)** | **`45 / 45`** | `0.0721 ± 0.0092` | **`0.008105`** | **`0.011149`** | `44.8855` | `0.99581` | `0.96314` | `0.02745` | `42.965` | `39.05` | `78.60 / 71.59` |
| **XGBoost Adaptive (OOF)** | **`45 / 45`** | `0.0703 ± 0.0074` | `0.009334` | `0.011665` | `45.0367` | `0.99584` | `0.96264` | `0.02784` | **`0.073`** | `64.18` | `82.20 / 74.60` |

<p align="center">
  <img src="outputs/graphs/comparison_imperceptibility_robustness.png" alt="Imperceptibility and Robustness Comparison" width="90%"/>
</p>
<p align="center">
  <img src="outputs/graphs/comparison_per_attack_nc.png" alt="Per-Attack NC Comparison" width="88%"/>
</p>
<p align="center">
  <img src="outputs/graphs/comparison_efficiency_and_alpha_error.png" alt="Alpha Error, Inference Time, and Model Size Comparison" width="90%"/>
</p>

---

## 5. Exact Windows PowerShell Commands

```powershell
cd C:\Users\HP\Desktop\CNN\medical_watermarking
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py --verify-env
.\.venv\Scripts\python.exe main.py --step all
.\.venv\Scripts\python.exe main.py --infer ..\Data\healthy\01_h.jpg --model-type resnet18
.\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
.\.venv\Scripts\python.exe -m pytest -p no:cacheprovider -v tests
```

See [PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md), [PROJECT_PROGRESS.md](PROJECT_PROGRESS.md), [FINAL_VERIFICATION_REPORT.md](FINAL_VERIFICATION_REPORT.md), [PROJECT_AUDIT_REPORT.pdf](outputs/PROJECT_AUDIT_REPORT.pdf), and [SUPERVISOR_BRIEF.pdf](outputs/SUPERVISOR_BRIEF.pdf).
