# PROJECT DOCUMENTATION
## CNN-Based Content-Adaptive Embedding Strength Prediction for Medical Image Watermarking

---

## 1. Abstract

Digital watermarking protects medical image integrity, provenance, and copyright, yet fixed embedding strength ($\alpha$) watermarking forces an undesirable trade-off: weak $\alpha$ sacrifices robustness under compression or noise, while strong $\alpha$ degrades diagnostic fidelity. This project implements and evaluates a **content-adaptive watermarking framework** coupling a **1-level 2D Haar DWT – Real Schur – SVD** watermarking engine with continuous embedding-strength ($\alpha$) prediction. Optimal ground-truth $\alpha$ labels were generated experimentally across `45` high-resolution retinal fundus images (`diabetic_retinopathy`, `glaucoma`, `healthy`) via a `2,835`-trial constrained multi-objective sweep balancing clinical imperceptibility ($\text{PSNR} \ge 40\text{ dB}$, $\text{SSIM} \ge 0.99$) against robustness across six distortion attacks ($\overline{\text{NC}} \ge 0.94$, $\overline{\text{BER}} \le 0.06$). A pretrained **ResNet18** backbone adapted with a bounded continuous regression head ($\alpha \in [0.03, 0.10]$) was fine-tuned on the medical dataset using leakage-free `5`-fold `StratifiedGroupKFold` cross-validation and compared against a standalone **XGBoost Regressor** trained on `30` handcrafted intensity, contrast, edge, GLCM texture, and histogram features, as well as fixed-alpha baselines (`0.05` and `0.08`). On out-of-fold evaluation across all `45` images, ResNet18 achieved `MAE = 0.008105`, `RMSE = 0.011149`, and `R² = 0.3556`, compared to XGBoost (`MAE = 0.009334`, `RMSE = 0.011665`, `R² = 0.2946`). When integrated into DWT-Schur-SVD watermarking, ResNet18 adaptive watermarking achieved `PSNR = 44.89 dB`, `SSIM = 0.99581`, mean attacked `NC = 0.96314`, and mean attacked `BER = 0.02745`, satisfying all clinical fidelity and robustness thresholds simultaneously.

---

## 2. Introduction

Medical imaging workflows routinely transmit diagnostic images across Picture Archiving and Communication Systems (PACS), cloud diagnostics, and tele-ophthalmology platforms. Protecting patient metadata integrity and ownership without introducing visible diagnostic artifacts requires imperceptible yet attack-resilient watermarking. Hybrid transform-domain schemes such as **DWT-Schur-SVD** embed watermark energy into stable singular values of frequency-domain Schur representations. However, the scaling factor $\alpha$ controls the fundamental imperceptibility–robustness balance, and different medical images exhibit varying luminance, vascular texture, and contrast sensitivity. Predicting $\alpha$ automatically from image content as a continuous regression task bridges transform-domain signal processing and data-driven perceptual adaptation.

---

## 3. Problem Statement

Given a single medical image $I$ and a binary watermark $W$, fixed-alpha DWT-Schur-SVD watermarking applies an identical scaling factor $\alpha$ regardless of local contrast, intensity distribution, or structural complexity:
- Choosing a small fixed $\alpha$ (e.g., `0.05`) maximizes PSNR (`47.79 dB`) but fails strict attacked recovery criteria on average (`mean attacked NC = 0.93599 < 0.94`).
- Choosing a larger fixed $\alpha$ (e.g., `0.08`) improves robustness (`mean attacked NC = 0.96759`) at the expense of unnecessary fidelity loss (`44.06 dB`, `-3.73 dB` drop) even on images where `0.05` was already sufficient.

Therefore, the problem is formulated as **single-image continuous regression**: predict $\hat{\alpha} = f_\theta(I) \in [\alpha_{\min}, \alpha_{\max}]$ such that the watermarked image preserves diagnostic quality while surviving realistic transmission and signal-processing distortions.

---

## 4. Research Objectives

1. **Curate and preprocess** the retinal fundus medical dataset (`45` images) with conservative border cropping, aspect-ratio preservation, duplicate checking, and leakage-free splitting.
2. **Implement and verify** a hybrid **DWT-Schur-SVD** watermarking pipeline with realistic attack simulation (`JPEG`, Gaussian noise, salt-and-pepper noise, median filtering, Gaussian blur) and standard metrics (`PSNR`, `SSIM`, `NC`, `BER`).
3. **Generate experimental ground-truth $\alpha$ labels** (`alpha_labels.csv`) using a constrained multi-objective optimization over empirical sweep trials.
4. **Train and evaluate a pretrained ResNet18 regression model** using `5`-fold `StratifiedGroupKFold` cross-validation, train-only augmentation, two-stage freeze/unfreeze fine-tuning, and bounded continuous output.
5. **Train a separate XGBoost Regressor baseline** on `30` handcrafted statistical, edge, texture, and histogram features under identical CV folds.
6. **Integrate and benchmark** the adaptive inference pipeline against fixed-alpha and baseline models in terms of quality, robustness, prediction accuracy, model footprint, and runtime latency, delivered with a Streamlit interface and automated test suite.

---

## 5. Literature Gap Summary

1. **Heuristic or Fixed Scaling Factors:** Many classical DWT-SVD and DWT-Schur-SVD medical watermarking papers rely on empirically fixed $\alpha$ values or manual per-modality tuning, ignoring inter-image luminance and texture variance.
2. **Discrete Classification vs. Continuous Regression:** Learning-based adaptive approaches often discretize strength into coarse classes rather than predicting continuous bounded $\alpha$ values directly compatible with constrained optimization targets.
3. **Small-Dataset Leakage & Unfair Comparisons:** Medical datasets are frequently small ($N < 100$). Studies often omit group-aware cross-validation, apply data augmentation before splitting, or omit classical handcrafted-feature baselines (such as gradient-boosted trees) when evaluating CNN transfer learning.

---

## 6. Methodology & System Architecture

```mermaid
flowchart LR
    A["Raw Medical Image"] --> B["Preprocessing (Border Crop, 512x512 RGB)"]
    B --> C{"Alpha Predictor"}
    C -->|"Primary CNN"| D["ResNet18 Regressor (224x224 -> Bounded Sigmoid [0.03, 0.10])"]
    C -->|"Separate Baseline"| E["XGBoost Regressor (30 Handcrafted Features)"]
    D --> F["Alpha Range Validation [0.03, 0.10]"]
    E --> F
    F --> G["DWT-Schur-SVD Embedding (Y Channel)"]
    B --> G
    W["64x64 Binary Watermark"] --> G
    G --> H["Watermarked Image + Non-Blind Context"]
    H --> I["Attack Simulation (Optional)"]
    I --> J["Non-Blind Extraction"]
    J --> K["Metrics: PSNR, SSIM, NC, BER"]
```

---

## 7. Dataset Details

- **Source Directory (Preserved Read-Only):** `C:\Users\HP\Desktop\CNN\Data`
- **Total Valid Images:** `45` (`15` `diabetic_retinopathy`, `15` `glaucoma`, `15` `healthy`).
- **Original Format & Resolution:** `100%` JPEG, `3504 x 2336`, `3`-channel RGB (`0` grayscale, `0` pseudo-grayscale, `0` unreadable, `0` corrupted).
- **Duplicate & Leakage Audit:** `0` exact file duplicates, `0` exact pixel duplicates, `0` near-duplicates (`256`-bit center-ROI dHash threshold `<= 20`; minimum pairwise distance `43/256`). No EXIF patient IDs were present; each image forms a unique `duplicate_group_id`.
- **Preprocessing (`src/preprocessing/pipeline.py`):**
  1. EXIF-transposed RGB loading.
  2. Conservative black-margin cropping (`border_intensity_threshold=12`, `border_margin_px=4`, `min_retained_area_ratio=0.45`).
  3. Aspect-ratio-preserving resize (`INTER_AREA`, `365 x 512`) and centered zero-padding to `512 x 512` lossless PNG (`data/processed/images/`).
- **Splitting (`data/splits/cv_folds.csv`):** `5`-fold `StratifiedGroupKFold` (`9` validation images / `36` training images per fold; `3` per class per fold; `0` group overlaps). Note: Step 1 also generated a `33/6/6` holdout CSV (`data/splits/train_val_test_split.csv`), which was superseded by `5`-fold `cv_folds.csv` in Step 3 to avoid high variance on a 6-image test set.

---

## 8. DWT, Schur Decomposition, and SVD Watermarking

### 8.1 2D Discrete Wavelet Transform (DWT)
RGB images are converted to `YCrCb`, isolating normalized luminance $Y \in [0, 1]^{512 \times 512}$ while keeping $(C_r, C_b)$ intact. A 1-level 2D Haar DWT decomposes $Y$:
$$[LL, (LH, HL, HH)] = \operatorname{DWT2}_{\text{haar}}(Y), \quad LL \in \mathbb{R}^{256 \times 256}$$
Measured lossless DWT reconstruction max absolute error: `4.44e-16`.

### 8.2 Real Schur Decomposition
Real Schur decomposition (`scipy.linalg.schur`) factors the approximation sub-band $LL$:
$$LL = Q \, T \, Q^T$$
where $Q \in \mathbb{R}^{256 \times 256}$ is orthogonal ($Q^T Q = I$) and $T$ is real quasi-upper-triangular. Measured Schur reconstruction max error: `1.17e-14`; orthogonality error: `1.24e-14`.

### 8.3 Singular Value Decomposition (SVD)
SVD is applied to $T$ and to the `64 x 64` binary watermark $W \in \{0, 1\}^{64 \times 64}$:
$$T = U_h \, \Sigma_h \, V_h^T, \qquad W = U_w \, \Sigma_w \, V_w^T$$
Measured SVD reconstruction max error: `1.02e-13`.

### 8.4 Watermark Embedding
The leading $k = 64$ host singular values $S_h[:k]$ are modified linearly:
$$S_{\text{emb}}[:k] = S_h[:k] + \alpha \, S_w$$
Reconstructing $T_{\text{emb}} = U_h \operatorname{diag}(S_{\text{emb}}) V_h^T$, $LL_{\text{emb}} = Q T_{\text{emb}} Q^T$, and $Y_w = \operatorname{IDWT2}(LL_{\text{emb}}, (LH, HL, HH))$, then recombining with $(C_r, C_b)$ yields the `uint8` RGB watermarked image.

### 8.5 Non-Blind Watermark Extraction
> **Explicit Architectural Note:** Extraction is **non-blind** because it requires the stored host singular values $S_h$ and watermark singular vectors $(U_w, V_w^T)$ (`WatermarkExtractionContext`). `save_extraction_context` and `load_extraction_context` persist this metadata to compressed `.npz` (`extraction_context.npz`) for cross-session extraction.

Given a received (or attacked) image $I^*$, its luminance $Y^*$ undergoes DWT $\to$ Schur $\to$ SVD to obtain $S^*$, and the watermark is recovered by:
$$\hat{S}_w = \frac{S^*[:k] - S_h[:k]}{\alpha}, \qquad \hat{W} = \mathbb{I}\!\left(U_w \, \operatorname{diag}(\hat{S}_w) \, V_w^T \ge 0.5\right)$$

---

## 9. Alpha-Label Generation (`alpha_labels.csv`)

A full sweep evaluated `45` images $\times$ `9` alphas (`0.01, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30`) $\times$ `7` attack scenarios (`no_attack`, `jpeg_q75`, `jpeg_q50`, `gaussian_noise sigma=5`, `salt_and_pepper p=0.005`, `median_filter k=3`, `gaussian_blur k=3, sigma=0.8`) = `2,835` trials.

Optimal per-image $\alpha$ minimized fidelity loss while maximizing robustness under hard constraints ($\text{PSNR} \ge 40\text{ dB}$, $\text{SSIM} \ge 0.99$, mean attacked $\text{NC} \ge 0.94$, mean attacked $\text{BER} \le 0.06$):
$$J(i, \alpha) = 0.80 \cdot \frac{\overline{\text{NC}} + (1 - \overline{\text{BER}})}{2} + 0.10 \cdot \operatorname{clip}\!\left(\frac{\text{PSNR} - 40}{45 - 40}, 0, 1\right) + 0.10 \cdot \operatorname{clip}\!\left(\frac{\text{SSIM} - 0.96}{1 - 0.96}, 0, 1\right)$$

- **Feasibility:** `45 / 45` images satisfied all constraints (`0` fallbacks).
- **Selected Distribution:** `alpha = 0.05` (`14` images: `4` DR, `4` Glaucoma, `6` Healthy) and `alpha = 0.08` (`31` images: `11` DR, `11` Glaucoma, `9` Healthy); mean $\alpha = 0.07067 \pm 0.01405$.
- **Approved Inference Range `[0.03, 0.10]`:** Below `0.03` (`0.01`), 8-bit quantization collapses extraction (`no_attack NC = 0.0025`); above `0.10` (`0.15+`), mean PSNR drops below `40.0 dB` (`39.02 dB`).

---

## 10. ResNet18 Regression Architecture (`src/models/resnet18_regressor.py`)

- **Pretrained Initialization (Explicit):** Initial weights (`resnet18-f37072fd.pth`) were trained on **ImageNet-1K natural images** and loaded explicitly from local cache with `allow_download=False` (no silent network downloads).
- **Channel Adaptation:** Matches dataset `3`-channel RGB natively (`in_channels=3`); also implements `1`-channel adaptation (averaging RGB `conv1` kernels) if grayscale datasets are configured.
- **Regression Head:** Original `1000`-class `fc` layer replaced by:
  `Dropout(0.40) -> Linear(512, 128) -> ReLU -> Dropout(0.20) -> Linear(128, 1)`
- **Bounded Continuous Output:**
  $$\hat{\alpha} = \alpha_{\min} + (\alpha_{\max} - \alpha_{\min}) \cdot \sigma(z), \qquad \alpha_{\min} = 0.03,\; \alpha_{\max} = 0.10$$
- **Small-Dataset Training Strategy (`src/training/resnet_trainer.py`):**
  - `5`-fold `StratifiedGroupKFold` (`36` train / `9` val per fold, `0` overlap).
  - **Train-only augmentation:** random horizontal/vertical flips (`p=0.5`), random rotation (`±15°`), mild brightness/contrast jitter (`0.05`); strictly prohibited on validation/test transforms.
  - **Stage 1 (Epochs 1–8):** Backbone frozen, `AdamW(lr=1e-3, weight_decay=0.01)` on regression head.
  - **Stage 2 (Epochs 9–40):** Unfrozen backbone with differential `AdamW` (`backbone_lr=5e-5`, `head_lr=3e-4`), `SmoothL1Loss(beta=0.01)`, gradient clipping (`max_norm=2.0`), `ReduceLROnPlateau(factor=0.5, patience=4)`, early stopping (`patience=10`), and best-validation checkpointing per fold.

---

## 11. XGBoost Baseline Methodology (`src/models/xgboost_regressor.py`)

Trained completely separately from ResNet18 (no feature concatenation or stacking) on the identical `alpha_labels.csv` and `5`-fold CV splits. For each preprocessed `512 x 512` image, `30` handcrafted features are extracted:
- **Intensity & Entropy:** `mean_intensity`, `std_intensity`, `shannon_entropy`
- **Contrast:** `rms_contrast`, `michelson_contrast`, `iqr_intensity`
- **Edge & Sharpness:** `canny_edge_density`, `sobel_grad_mean`, `sobel_grad_std`, `laplacian_var`
- **GLCM Texture (32 levels, distances `[1, 3]`, 4 angles):** `glcm_contrast`, `glcm_dissimilarity`, `glcm_homogeneity`, `glcm_energy`, `glcm_correlation`
- **Histogram Statistics:** `hist_p10`, `hist_p25`, `hist_p50`, `hist_p75`, `hist_p90`, `hist_skewness`, `hist_kurtosis`, `dark_pixel_ratio`, `bright_pixel_ratio`
- **RGB Channel Stats:** `r_mean`, `r_std`, `g_mean`, `g_std`, `b_mean`, `b_std`

Inside each CV fold, `StandardScaler` is fit strictly on the `36` training images, and `XGBRegressor(n_estimators=120, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=2, reg_alpha=0.05, reg_lambda=1.0)` is fit and evaluated on the `9` held-out fold images with predictions clipped to `[0.03, 0.10]`.

---

## 12. Experimental Setup & Evaluation Metrics

- **Alpha Prediction Metrics:** $\text{MAE}$, $\text{RMSE}$, $R^2$ (reported with variance diagnostic note because narrow binary-clustered targets `{0.05, 0.08}` increase $R^2$ sensitivity on `N=9` validation folds).
- **Imperceptibility Metrics:** $\text{PSNR}$ (dB) and $\text{SSIM}$ between preprocessed `uint8` host and watermarked image.
- **Robustness Metrics:** Normalized Correlation ($\text{NC}$) and Bit Error Rate ($\text{BER}$) between original `64 x 64` watermark and extracted binary watermark across `no_attack` and `6` distortion attacks.
- **Efficiency Metrics:** Model artifact size (`MB`), single-image alpha inference latency (`ms`), embedding time (`ms`), and extraction time (`ms`) measured on CPU (`Intel/Windows`, `torch 2.15.0+cpu`).

---

## 13. Actual Experimental Results

### 13.1 Fold-Wise Regression Performance (`5`-Fold `StratifiedGroupKFold`)

| Fold | ResNet18 Best Epoch | ResNet18 MAE | ResNet18 RMSE | ResNet18 R² | XGBoost MAE | XGBoost RMSE | XGBoost R² |
| :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0` | `20` | `0.010964` | `0.012222` | `0.327762` | `0.010279` | `0.013823` | `0.140101` |
| `1` | `18` | `0.004966` | `0.007058` | `0.750919` | `0.007487` | `0.010797` | `0.417142` |
| `2` | `5` | `0.009386` | `0.013447` | `-0.162479` | `0.011286` | `0.012632` | `-0.025776` |
| `3` | `10` | `0.010434` | `0.012444` | `0.303208` | `0.009823` | `0.011882` | `0.364670` |
| `4` | `4` | `0.004775` | `0.009306` | `0.025711` | `0.007796` | `0.008481` | `0.190746` |
| **Overall OOF (`N=45`)** | — | **`0.008105`** | **`0.011149`** | **`0.355613`** | **`0.009334`** | **`0.011665`** | **`0.294576`** |

- **XGBoost Top-5 Features by Mean CV Importance:** `r_std` (`0.0950`), `hist_p50` (`0.0903`), `std_intensity` (`0.0756`), `g_mean` (`0.0649`), `r_mean` (`0.0611`).

### 13.2 End-to-End Watermarking Strategy Comparison (`N = 45` Images × `7` Scenarios)

| Method | Mean Alpha | Alpha MAE | Alpha RMSE | Mean PSNR (dB) | Mean SSIM | No-Attack NC / BER | Mean Attacked NC / BER | Model Size (MB) | Inference (ms) | Embed (ms) | Extract (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Fixed Alpha (`0.05`)** | `0.0500` | — | — | `47.7930` | `0.99627` | `0.99996 / 0.00003` | `0.93599 / 0.04717` | `0.000` | `0.00` | `83.05` | `75.05` |
| **Fixed Alpha (`0.08`)** | `0.0800` | — | — | `44.0606` | `0.99564` | `0.99999 / 0.00001` | `0.96759 / 0.02411` | `0.000` | `0.00` | `79.92` | `73.59` |
| **ResNet18 Adaptive (OOF)** | `0.0721` | `0.008105` | `0.011149` | `44.8855` | `0.99581` | `0.99999 / 0.00001` | `0.96314 / 0.02745` | `42.965` | `39.05` | `78.60` | `71.59` |
| **XGBoost Adaptive (OOF)** | `0.0703` | `0.009334` | `0.011665` | `45.0367` | `0.99584` | `0.99999 / 0.00001` | `0.96264 / 0.02784` | `0.073` | `64.18` | `82.20` | `74.60` |

### 13.3 Per-Attack Robustness Breakdown (Mean NC)

| Attack | Fixed `0.05` | Fixed `0.08` | ResNet18 Adaptive | XGBoost Adaptive |
| --- | ---: | ---: | ---: | ---: |
| `no_attack (none)` | `0.99996` | `0.99999` | `0.99999` | `0.99999` |
| `jpeg_compression (q75)` | `0.98850` | `0.99930` | `0.99895` | `0.99894` |
| `jpeg_compression (q50)` | `0.98298` | `0.99777` | `0.99711` | `0.99680` |
| `gaussian_noise (sigma5)` | `0.94142` | `0.99391` | `0.98899` | `0.98927` |
| `salt_and_pepper (p0.005)` | `0.78018` | `0.83806` | `0.82607` | `0.82377` |
| `median_filter (k3)` | `0.99464` | `0.99950` | `0.99873` | `0.99887` |
| `gaussian_blur (k3_s0.8)` | `0.92822` | `0.97697` | `0.96898` | `0.96815` |

### 13.4 Key Empirical Findings
1. **Prediction Accuracy:** ResNet18 achieved lower OOF alpha prediction error (`MAE = 0.008105`, `RMSE = 0.011149`, `R² = 0.3556`) than standalone XGBoost (`MAE = 0.009334`, `RMSE = 0.011665`, `R² = 0.2946`).
2. **Adaptive Quality–Robustness Balance:** Fixed `0.05` violated the `NC >= 0.94` robustness threshold (`0.93599`), while Fixed `0.08` sacrificed `3.73 dB` PSNR (`44.06 dB`). Both ResNet18 Adaptive (`44.89 dB`, `NC = 0.96314`) and XGBoost Adaptive (`45.04 dB`, `NC = 0.96264`) satisfied all clinical fidelity (`PSNR >= 40 dB`, `SSIM >= 0.99`) and robustness (`NC >= 0.94`, `BER <= 0.06`) requirements simultaneously.
3. **Efficiency Tradeoff:** XGBoost has a `~588x` smaller disk footprint (`0.073 MB` vs `42.965 MB`), whereas ResNet18's forward pass (`39.05 ms`) was faster on CPU than XGBoost's end-to-end handcrafted feature extraction + prediction (`64.18 ms`, where GLCM/Canny/Sobel extraction accounts for `~63.9 ms` and tree inference itself takes `0.24 ms`).

---

## 14. Completed Implementation vs. Limitations

### Completed Implementation
- Dataset discovery, inspection, duplicate auditing, conservative preprocessing, and `5`-fold `StratifiedGroupKFold` splitting.
- Mathematical verification and full implementation of `DWT-Schur-SVD` watermarking and 6 attack simulations.
- `2,835`-trial alpha sweep and `alpha_labels.csv` generation.
- Pretrained ResNet18 continuous regression training, checkpointing, and CV evaluation.
- Standalone XGBoost regression baseline with `30` handcrafted features under identical CV folds.
- Complete single-image adaptive inference pipeline (`AdaptiveWatermarkingPipeline` and CLI `--infer`).
- Automated `17`-test `pytest` suite (`17 passed`) including saved-metadata extraction and interactive Streamlit UI checks, plus live browser E2E verification of the 10-section Streamlit research app (`app/streamlit_app.py`) with explicit Run controls and file downloads.

### Limitations
1. **Small Dataset Size (`N = 45`):** High fold-to-fold variance (e.g., Fold 2 `R² = -0.162` vs Fold 1 `R² = 0.751`) limits generalization certainty across unseen imaging devices or modalities (CT, MRI, X-ray).
2. **Binary-Clustered Ground-Truth Targets (`0.05` vs `0.08`):** Because the Step 2 sweep evaluated discrete candidate steps, optimal labels concentrated on two values (`0.05` and `0.08`), limiting continuous target granularity.
3. **Non-Blind Extraction:** Watermark recovery requires the original host singular values $S_h$ and watermark singular vectors $(U_w, V_w^T)$, rather than blind extraction.
4. **Geometric Attack Scope:** Current attacks cover compression, noise, and spatial filtering; geometric desynchronization attacks (rotation, cropping, scaling) are not yet included.

---

## 15. Future Scope

1. **Multi-Modality & Larger Cohorts:** Validate on larger, multi-center ophthalmic, MRI, and CT cohorts with verified patient-level grouping.
2. **Finer Continuous Alpha Label Generation:** Use denser intermediate candidate grids (e.g., `0.005` step size in `[0.03, 0.10]`) or gradient-free continuous per-image optimization (e.g., Brent/Nelder-Mead) for smoother regression targets.
3. **Blind / Semi-Blind Watermarking:** Explore quantization index modulation (QIM) or block-DCT/Schur parity embedding to eliminate host singular value storage at extraction time.
4. **Geometric Synchronization:** Add moment-based or Radon/SIFT registration for rotation/scaling resilience.

---

## 16. Conclusion

This project successfully designed, implemented, and experimentally validated a complete **CNN-based content-adaptive medical image watermarking pipeline**. Using leakage-free `5`-fold cross-validation on `45` retinal fundus images, pretrained **ResNet18** (`MAE = 0.008105`, `R² = 0.3556`) and a standalone **XGBoost** baseline (`MAE = 0.009334`, `R² = 0.2946`) both predicted valid embedding strengths inside `[0.03, 0.10]` that kept DWT-Schur-SVD watermarking simultaneously above clinical imperceptibility (`PSNR >= 44.8 dB`, `SSIM >= 0.9958`) and attack robustness (`NC >= 0.962`, `BER <= 0.028`) targets.
