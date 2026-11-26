# CNN-Based Content-Adaptive Embedding Strength Prediction for Medical Image Watermarking

Complete research codebase implementing medical image curation, conservative preprocessing, leakage-free `5`-fold `StratifiedGroupKFold` splitting, **DWT-Schur-SVD** watermarking, distortion attack evaluation, constrained optimal-alpha label generation, **ResNet18** continuous regression, a standalone **XGBoost** comparison baseline, an adaptive inference pipeline, a **Streamlit** research demonstration app, and automated tests.

> **Project Status:** Steps 1, 2, and 3 completed and verified. All reported metrics come directly from experimental runs on the `45`-image retinal fundus dataset (`C:\Users\HP\Desktop\CNN\Data`).

---

## 1. Environment Setup & Exact Reproduction Commands (Windows PowerShell)

- **Python Version:** `3.12.6`
- **Virtual Environment:** `medical_watermarking\.venv`
- **Hardware:** CPU execution (`torch 2.15.0+cpu`, `cuda_available = False`)
- **Pretrained Weights Notice:** ResNet18 uses `ImageNet-1K` initial weights (trained on natural images), loaded **explicitly** from local cache (`%USERPROFILE%\.cache\torch\hub\checkpoints\resnet18-f37072fd.pth`) with `allow_download=False` so weights are never silently downloaded.

### Exact Windows PowerShell Commands

```powershell
# 1. Navigate to the project root
cd C:\Users\HP\Desktop\CNN\medical_watermarking

# 2. (If recreating from scratch) Create venv and install dependencies
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. Verify environment and CUDA availability
.\.venv\Scripts\python.exe main.py --verify-env

# 4. Run Step 1 (dataset discovery, inspection, preprocessing, splitting)
.\.venv\Scripts\python.exe main.py --step step1

# 5. Run Step 2 (DWT-Schur-SVD verification, alpha sweep, alpha_labels.csv)
.\.venv\Scripts\python.exe main.py --step step2

# 6. Run Step 3 (5-fold CV training for ResNet18 & XGBoost + evaluation plots)
.\.venv\Scripts\python.exe main.py --step step3

# 7. Run Research Comparison (Fixed-Alpha vs ResNet18 vs XGBoost + comparison graphs)
.\.venv\Scripts\python.exe main.py --step compare

# 8. Run the complete pipeline end-to-end (Steps 1-3 + comparison)
.\.venv\Scripts\python.exe main.py --step all

# 9. Run adaptive inference on a single unseen medical image
.\.venv\Scripts\python.exe main.py --infer C:\Users\HP\Desktop\CNN\Data\healthy\01_h.jpg --model-type resnet18

# 10. Launch the Streamlit interactive research interface
.\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py

# 11. Run all automated unit & integration tests (17 tests)
.\.venv\Scripts\python.exe -m pytest -p no:cacheprovider -v tests
```

---

## 2. Project Structure

```text
medical_watermarking/
├── app/
│   └── streamlit_app.py               # 10-section interactive Streamlit research interface
├── configs/
│   └── default.yaml                   # All dataset, preprocessing, watermarking, and model configs
├── data/
│   ├── metadata/                      # dataset_report.csv/.json, alpha_labels.csv
│   ├── processed/                     # images/<class>/*.png (512x512 lossless), preprocessing_manifest.csv
│   ├── raw/                           # unused; original dataset preserved read-only at ..\Data
│   └── splits/                        # train_val_test_split.csv, cv_folds.csv, split_summary.json
├── models/
│   └── checkpoints/                   # resnet18_fold_{0..4}_best.pt, resnet18_best.pt, xgboost_fold_{0..4}.json, xgboost_best.json
├── outputs/
│   ├── experiments/                   # alpha_sweep_results.csv, training histories, fold metrics, OOF predictions, comparison CSVs
│   ├── graphs/                        # Sweep curves, loss curves, residual plots, feature importance, comparison charts
│   ├── inference/                     # Saved single-image inference outputs
│   ├── inspection/                    # Contact sheet, dimension distributions, preprocessing comparisons
│   └── metrics/                       # watermark_verification.json, resnet18_evaluation.json, xgboost_evaluation.json, research_comparison.json
├── src/
│   ├── attacks/                       # JPEG, Gaussian noise, salt-and-pepper, median, Gaussian blur
│   ├── dataset/                       # discovery.py, inspector.py, splitter.py
│   ├── inference/                     # pipeline.py (AdaptiveWatermarkingPipeline)
│   ├── label_generation/              # alpha_sweep.py
│   ├── metrics/                       # quality.py (PSNR, SSIM, NC, BER)
│   ├── models/                        # resnet18_regressor.py, xgboost_regressor.py
│   ├── preprocessing/                 # pipeline.py
│   ├── training/                      # resnet_trainer.py, xgboost_trainer.py, comparison.py
│   ├── utils/                         # config.py, reproducibility.py
│   ├── visualization/                 # plots.py, watermark_plots.py, model_plots.py
│   └── watermarking/                  # watermark.py, dwt_schur_svd.py
├── tests/                             # test_step1_pipeline.py, test_step2_watermarking.py, test_step3_models_and_pipeline.py
├── watermark/                         # research_watermark.png (64x64 binary PNG)
├── main.py
├── requirements.txt
├── README.md
├── PROJECT_PROGRESS.md
├── PROJECT_DOCUMENTATION.md
└── FINAL_VERIFICATION_REPORT.md
```

---

## 3. Experimental Results Summary (`N = 45` Images, `5`-Fold Leakage-Free OOF)

| Strategy | Mean Alpha (± Std) | Alpha MAE | Alpha RMSE | Alpha R² | Mean PSNR (dB) | Mean SSIM | Mean Attacked NC | Mean Attacked BER | Model Size (MB) | Inference Time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Fixed Alpha (`0.05`)** | `0.0500 ± 0.0000` | — | — | — | `47.7930` | `0.99627` | `0.93599` | `0.04717` | `0.000` | `0.00` |
| **Fixed Alpha (`0.08`)** | `0.0800 ± 0.0000` | — | — | — | `44.0606` | `0.99564` | `0.96759` | `0.02411` | `0.000` | `0.00` |
| **ResNet18 Adaptive (OOF)** | `0.0721 ± 0.0092` | `0.008105` | `0.011149` | `0.355613` | `44.8855` | `0.99581` | `0.96314` | `0.02745` | `42.965` | `39.05` |
| **XGBoost Adaptive (OOF)** | `0.0703 ± 0.0074` | `0.009334` | `0.011665` | `0.294576` | `45.0367` | `0.99584` | `0.96264` | `0.02784` | `0.073` | `64.18` |

See [PROJECT_DOCUMENTATION.md](file:///C:/Users/HP/Desktop/CNN/medical_watermarking/PROJECT_DOCUMENTATION.md) for full methodology, mathematical formulation, fold-wise tables, limitations, and conclusions, and [FINAL_VERIFICATION_REPORT.md](file:///C:/Users/HP/Desktop/CNN/medical_watermarking/FINAL_VERIFICATION_REPORT.md) for the final verification report.
