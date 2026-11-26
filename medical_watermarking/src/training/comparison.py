"""Research comparison pipeline: Fixed-Alpha vs ResNet18 Adaptive vs XGBoost Adaptive."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd
import torch

from src.attacks.simulator import AttackSpec, apply_attack
from src.metrics.quality import compute_ber, compute_nc, compute_psnr, compute_ssim
from src.models.resnet18_regressor import load_resnet18_checkpoint
from src.models.xgboost_regressor import load_xgboost_bundle
from src.preprocessing.pipeline import load_medical_image
from src.training.resnet_trainer import preprocess_for_resnet_tensor
from src.utils.reproducibility import compute_regression_metrics
from src.watermarking.dwt_schur_svd import embed_watermark, extract_watermark
from src.watermarking.watermark import load_or_create_watermark


def _evaluate_strategy_across_dataset(
    method_name: str,
    alpha_per_image: Dict[str, float],
    manifest_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    watermark_bin: np.ndarray,
    attack_specs: Sequence[AttackSpec],
    wavelet: str,
    dwt_mode: str,
    extraction_threshold: float,
    inference_ms_per_image: float,
    model_size_mb: float,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Run full embed -> attack -> extract across all 45 images for one alpha strategy."""
    label_lookup = labels_df.set_index("image_id")
    per_image_rows: List[Dict[str, Any]] = []
    per_attack_rows: List[Dict[str, Any]] = []

    y_true: List[float] = []
    y_pred: List[float] = []

    for row in manifest_df.itertuples():
        img_id = str(row.image_id)
        alpha = float(alpha_per_image[img_id])
        target_alpha = float(label_lookup.loc[img_id, "alpha"])
        y_true.append(target_alpha)
        y_pred.append(alpha)

        host_u8 = load_medical_image(row.processed_path)
        emb = embed_watermark(
            host_uint8=host_u8,
            watermark_binary=watermark_bin,
            alpha=alpha,
            wavelet=wavelet,
            dwt_mode=dwt_mode,
        )
        psnr_val = float(compute_psnr(host_u8, emb.watermarked_uint8))
        ssim_val = float(compute_ssim(host_u8, emb.watermarked_uint8))

        attacked_ncs: List[float] = []
        attacked_bers: List[float] = []
        ext_times: List[float] = []
        no_atk_nc = 0.0
        no_atk_ber = 0.0

        for atk in attack_specs:
            attacked_u8 = apply_attack(emb.watermarked_uint8, atk)
            ext = extract_watermark(
                attacked_u8,
                emb.context,
                threshold=extraction_threshold,
            )
            nc = float(compute_nc(watermark_bin, ext.extracted_binary))
            ber = float(compute_ber(watermark_bin, ext.extracted_binary))
            ext_times.append(float(ext.extraction_time_sec))

            per_attack_rows.append(
                {
                    "method": method_name,
                    "image_id": img_id,
                    "class_label": str(row.class_label),
                    "alpha": round(alpha, 6),
                    "attack_type": atk.attack_type,
                    "attack_severity": atk.severity_label,
                    "PSNR": round(psnr_val, 6),
                    "SSIM": round(ssim_val, 6),
                    "NC": round(nc, 6),
                    "BER": round(ber, 6),
                    "embedding_time_ms": round(emb.embedding_time_sec * 1000.0, 4),
                    "extraction_time_ms": round(ext.extraction_time_sec * 1000.0, 4),
                }
            )

            if atk.attack_type == "no_attack":
                no_atk_nc = nc
                no_atk_ber = ber
            else:
                attacked_ncs.append(nc)
                attacked_bers.append(ber)

        per_image_rows.append(
            {
                "method": method_name,
                "image_id": img_id,
                "class_label": str(row.class_label),
                "target_optimal_alpha": round(target_alpha, 6),
                "used_alpha": round(alpha, 6),
                "alpha_abs_error": round(abs(target_alpha - alpha), 6),
                "PSNR": round(psnr_val, 6),
                "SSIM": round(ssim_val, 6),
                "no_attack_NC": round(no_atk_nc, 6),
                "no_attack_BER": round(no_atk_ber, 6),
                "mean_attacked_NC": round(float(np.mean(attacked_ncs)), 6),
                "mean_attacked_BER": round(float(np.mean(attacked_bers)), 6),
                "embedding_time_ms": round(emb.embedding_time_sec * 1000.0, 4),
                "mean_extraction_time_ms": round(float(np.mean(ext_times)) * 1000.0, 4),
            }
        )

    img_df = pd.DataFrame(per_image_rows)
    reg_stats = compute_regression_metrics(y_true, y_pred)
    is_fixed = method_name.startswith("Fixed")

    summary_row = {
        "method": method_name,
        "mean_alpha": round(float(img_df["used_alpha"].mean()), 6),
        "std_alpha": round(float(img_df["used_alpha"].std()), 6),
        "alpha_mae": None if is_fixed else reg_stats["mae"],
        "alpha_rmse": None if is_fixed else reg_stats["rmse"],
        "alpha_r2": None if is_fixed else reg_stats["r2"],
        "mean_PSNR": round(float(img_df["PSNR"].mean()), 4),
        "std_PSNR": round(float(img_df["PSNR"].std()), 4),
        "mean_SSIM": round(float(img_df["SSIM"].mean()), 5),
        "std_SSIM": round(float(img_df["SSIM"].std()), 5),
        "mean_no_attack_NC": round(float(img_df["no_attack_NC"].mean()), 5),
        "mean_no_attack_BER": round(float(img_df["no_attack_BER"].mean()), 5),
        "mean_attacked_NC": round(float(img_df["mean_attacked_NC"].mean()), 5),
        "std_attacked_NC": round(float(img_df["mean_attacked_NC"].std()), 5),
        "mean_attacked_BER": round(float(img_df["mean_attacked_BER"].mean()), 5),
        "std_attacked_BER": round(float(img_df["mean_attacked_BER"].std()), 5),
        "model_size_mb": round(float(model_size_mb), 6),
        "mean_inference_ms": round(float(inference_ms_per_image), 4),
        "mean_embedding_ms": round(float(img_df["embedding_time_ms"].mean()), 4),
        "mean_extraction_ms": round(float(img_df["mean_extraction_time_ms"].mean()), 4),
    }

    return per_image_rows, per_attack_rows, summary_row


def run_research_comparison(
    manifest_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    resnet_oof_df: pd.DataFrame,
    xgb_oof_df: pd.DataFrame,
    checkpoints_dir: Path,
    experiments_dir: Path,
    metrics_dir: Path,
    watermark_path: Path,
    watermark_size: tuple[int, int],
    attack_specs: Sequence[AttackSpec],
    fixed_alphas: Sequence[float] = (0.05, 0.08),
    wavelet: str = "haar",
    dwt_mode: str = "symmetric",
    extraction_threshold: float = 0.5,
) -> Dict[str, Any]:
    """Compare Fixed-Alpha, ResNet18 Adaptive (OOF), and XGBoost Adaptive (OOF)."""
    experiments_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    wm_bin = load_or_create_watermark(watermark_path, target_size=watermark_size)
    image_ids = manifest_df["image_id"].astype(str).tolist()

    # Measure true single-image ResNet18 inference time and checkpoint size
    resnet_ckpt = checkpoints_dir / "resnet18_best.pt"
    resnet_model, payload = load_resnet18_checkpoint(resnet_ckpt, device="cpu")
    meta_size = payload.get("metadata", {}).get("input_size", [224, 224])
    in_channels = int(payload["model_config"]["in_channels"])
    sample_u8 = load_medical_image(manifest_df.iloc[0]["processed_path"])

    t0 = time.perf_counter()
    for _ in range(10):
        tensor = preprocess_for_resnet_tensor(
            sample_u8,
            input_size=(int(meta_size[0]), int(meta_size[1])),
            in_channels=in_channels,
        )
        with torch.no_grad():
            _ = float(resnet_model(tensor).item())
    resnet_infer_ms = ((time.perf_counter() - t0) / 10.0) * 1000.0
    resnet_size_mb = resnet_ckpt.stat().st_size / (1024.0 * 1024.0)

    # Measure true single-image end-to-end XGBoost inference time and artifact size
    xgb_model_path = checkpoints_dir / "xgboost_best.json"
    xgb_meta_path = checkpoints_dir / "xgboost_best_meta.json"
    xgb_bundle = load_xgboost_bundle(xgb_model_path, xgb_meta_path)
    t1 = time.perf_counter()
    for _ in range(10):
        _ = xgb_bundle.predict_image(sample_u8)
    xgb_infer_ms = ((time.perf_counter() - t1) / 10.0) * 1000.0
    xgb_size_mb = (
        xgb_model_path.stat().st_size + xgb_meta_path.stat().st_size
    ) / (1024.0 * 1024.0)

    strategies: List[Dict[str, Any]] = []
    for fa in fixed_alphas:
        fa_val = float(fa)
        strategies.append(
            {
                "name": f"Fixed Alpha ({fa_val:.2f})",
                "alphas": {img_id: fa_val for img_id in image_ids},
                "infer_ms": 0.0,
                "size_mb": 0.0,
            }
        )

    resnet_map = dict(
        zip(resnet_oof_df["image_id"].astype(str), resnet_oof_df["predicted_alpha"].astype(float))
    )
    xgb_map = dict(
        zip(xgb_oof_df["image_id"].astype(str), xgb_oof_df["predicted_alpha"].astype(float))
    )

    strategies.append(
        {
            "name": "ResNet18 Adaptive (OOF)",
            "alphas": resnet_map,
            "infer_ms": resnet_infer_ms,
            "size_mb": resnet_size_mb,
        }
    )
    strategies.append(
        {
            "name": "XGBoost Adaptive (OOF)",
            "alphas": xgb_map,
            "infer_ms": xgb_infer_ms,
            "size_mb": xgb_size_mb,
        }
    )

    all_per_image: List[Dict[str, Any]] = []
    all_per_attack: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    for strat in strategies:
        pi_rows, pa_rows, s_row = _evaluate_strategy_across_dataset(
            method_name=strat["name"],
            alpha_per_image=strat["alphas"],
            manifest_df=manifest_df,
            labels_df=labels_df,
            watermark_bin=wm_bin,
            attack_specs=attack_specs,
            wavelet=wavelet,
            dwt_mode=dwt_mode,
            extraction_threshold=extraction_threshold,
            inference_ms_per_image=strat["infer_ms"],
            model_size_mb=strat["size_mb"],
        )
        all_per_image.extend(pi_rows)
        all_per_attack.extend(pa_rows)
        summary_rows.append(s_row)

    summary_df = pd.DataFrame(summary_rows)
    per_image_df = pd.DataFrame(all_per_image)
    per_attack_raw_df = pd.DataFrame(all_per_attack)
    per_attack_agg_df = (
        per_attack_raw_df.groupby(
            ["method", "attack_type", "attack_severity"], sort=False
        )
        .agg(
            mean_NC=("NC", "mean"),
            std_NC=("NC", "std"),
            mean_BER=("BER", "mean"),
            std_BER=("BER", "std"),
        )
        .reset_index()
    )

    summary_df.to_csv(experiments_dir / "model_comparison_summary.csv", index=False)
    per_image_df.to_csv(experiments_dir / "model_comparison_per_image.csv", index=False)
    per_attack_agg_df.to_csv(experiments_dir / "model_comparison_per_attack.csv", index=False)

    report = {
        "total_images": len(manifest_df),
        "n_attack_scenarios": len(attack_specs),
        "evaluation_protocol": "Leakage-free 5-fold StratifiedGroupKFold Out-of-Fold (OOF) predictions for ResNet18 and XGBoost; direct evaluation for Fixed-Alpha baselines.",
        "summary": summary_rows,
    }
    with (metrics_dir / "research_comparison.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    return {
        "summary_df": summary_df,
        "per_image_df": per_image_df,
        "per_attack_df": per_attack_agg_df,
        "report": report,
    }
