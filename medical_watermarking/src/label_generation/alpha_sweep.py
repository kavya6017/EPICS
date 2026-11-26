"""Alpha sweep experimentation and constrained optimal-alpha label generation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from src.attacks.simulator import AttackSpec, apply_attack
from src.metrics.quality import compute_ber, compute_nc, compute_psnr, compute_ssim
from src.preprocessing.pipeline import load_medical_image
from src.watermarking.dwt_schur_svd import embed_watermark, extract_watermark


@dataclass(frozen=True)
class OptimizationConfig:
    """Configurable thresholds and weights for optimal-alpha selection."""

    psnr_min_db: float = 40.0
    psnr_ref_db: float = 45.0
    ssim_min: float = 0.99
    ssim_floor: float = 0.96
    nc_min: float = 0.94
    ber_max: float = 0.06
    weight_robustness: float = 0.80
    weight_psnr: float = 0.10
    weight_ssim: float = 0.10


def run_alpha_sweep(
    manifest_df: pd.DataFrame,
    watermark_binary: np.ndarray,
    alphas: Sequence[float],
    attack_specs: Sequence[AttackSpec],
    output_dir: Path,
    wavelet: str = "haar",
    dwt_mode: str = "symmetric",
    experiment_id: str | None = None,
) -> Tuple[pd.DataFrame, str]:
    """Run full DWT-Schur-SVD alpha sweep across all preprocessed images and attacks."""
    output_dir.mkdir(parents=True, exist_ok=True)
    exp_id = experiment_id or f"exp_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"

    records: List[Dict[str, Any]] = []
    for row in manifest_df.itertuples():
        host_u8 = load_medical_image(row.processed_path)

        for alpha in alphas:
            alpha_val = float(alpha)
            emb = embed_watermark(
                host_uint8=host_u8,
                watermark_binary=watermark_binary,
                alpha=alpha_val,
                wavelet=wavelet,
                dwt_mode=dwt_mode,
            )
            psnr_val = compute_psnr(host_u8, emb.watermarked_uint8)
            ssim_val = compute_ssim(host_u8, emb.watermarked_uint8)

            for atk in attack_specs:
                attacked_u8 = apply_attack(emb.watermarked_uint8, atk)
                ext = extract_watermark(attacked_u8, emb.context)
                nc_val = compute_nc(watermark_binary, ext.extracted_binary)
                ber_val = compute_ber(watermark_binary, ext.extracted_binary)

                records.append(
                    {
                        "experiment_id": exp_id,
                        "image_id": row.image_id,
                        "class_label": row.class_label,
                        "processed_path": row.processed_path,
                        "alpha": alpha_val,
                        "attack_type": atk.attack_type,
                        "attack_severity": atk.severity_label,
                        "PSNR": round(float(psnr_val), 6),
                        "SSIM": round(float(ssim_val), 6),
                        "NC": round(float(nc_val), 6),
                        "BER": round(float(ber_val), 6),
                        "embedding_time_sec": round(float(emb.embedding_time_sec), 6),
                        "extraction_time_sec": round(float(ext.extraction_time_sec), 6),
                    }
                )

    sweep_df = pd.DataFrame(records)
    sweep_df.to_csv(
        output_dir / "alpha_sweep_results.csv",
        index=False,
        encoding="utf-8",
    )
    return sweep_df, exp_id


def _score_candidate(
    psnr: float,
    ssim: float,
    mean_nc: float,
    mean_ber: float,
    opt_cfg: OptimizationConfig,
) -> Tuple[float, bool]:
    """Compute constrained multi-objective score balancing imperceptibility and robustness."""
    psnr_denom = max(opt_cfg.psnr_ref_db - opt_cfg.psnr_min_db, 1e-6)
    psnr_norm = float(
        np.clip((psnr - opt_cfg.psnr_min_db) / psnr_denom, 0.0, 1.0)
    )
    ssim_denom = max(1.0 - opt_cfg.ssim_floor, 1e-6)
    ssim_norm = float(
        np.clip((ssim - opt_cfg.ssim_floor) / ssim_denom, 0.0, 1.0)
    )
    robustness_score = 0.5 * float(mean_nc) + 0.5 * (1.0 - float(mean_ber))

    base_score = (
        opt_cfg.weight_robustness * robustness_score
        + opt_cfg.weight_psnr * psnr_norm
        + opt_cfg.weight_ssim * ssim_norm
    )

    feasible = (
        psnr >= opt_cfg.psnr_min_db
        and ssim >= opt_cfg.ssim_min
        and mean_nc >= opt_cfg.nc_min
        and mean_ber <= opt_cfg.ber_max
    )
    if feasible:
        return round(float(base_score), 6), True

    # Smooth penalty for constraint violations if no candidate satisfies all bounds
    penalty = 0.0
    if psnr < opt_cfg.psnr_min_db:
        penalty += (opt_cfg.psnr_min_db - psnr) / 10.0
    if ssim < opt_cfg.ssim_min:
        penalty += (opt_cfg.ssim_min - ssim) * 5.0
    if mean_nc < opt_cfg.nc_min:
        penalty += (opt_cfg.nc_min - mean_nc) * 2.0
    if mean_ber > opt_cfg.ber_max:
        penalty += (mean_ber - opt_cfg.ber_max) * 2.0

    return round(float(base_score - penalty), 6), False


def generate_optimal_alpha_labels(
    sweep_df: pd.DataFrame,
    opt_cfg: OptimizationConfig,
    experiment_id: str,
    metadata_dir: Path,
    experiments_dir: Path,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Select one optimal alpha per image from actual sweep metrics and save alpha_labels.csv."""
    metadata_dir.mkdir(parents=True, exist_ok=True)
    experiments_dir.mkdir(parents=True, exist_ok=True)

    label_rows: List[Dict[str, Any]] = []

    for image_id, img_df in sweep_df.groupby("image_id", sort=True):
        class_label = str(img_df["class_label"].iloc[0])
        candidates: List[Dict[str, Any]] = []

        for alpha_val, a_df in img_df.groupby("alpha", sort=True):
            psnr_val = float(a_df["PSNR"].iloc[0])
            ssim_val = float(a_df["SSIM"].iloc[0])

            # Compute robustness summary over distortion attacks (fallback to all if only no_attack)
            attacked_df = a_df[a_df["attack_type"] != "no_attack"]
            eval_df = attacked_df if len(attacked_df) > 0 else a_df

            mean_nc = float(eval_df["NC"].mean())
            mean_ber = float(eval_df["BER"].mean())

            no_atk_df = a_df[a_df["attack_type"] == "no_attack"]
            nc_no_atk = float(no_atk_df["NC"].mean()) if len(no_atk_df) else mean_nc
            ber_no_atk = float(no_atk_df["BER"].mean()) if len(no_atk_df) else mean_ber

            obj_score, feasible = _score_candidate(
                psnr=psnr_val,
                ssim=ssim_val,
                mean_nc=mean_nc,
                mean_ber=mean_ber,
                opt_cfg=opt_cfg,
            )
            candidates.append(
                {
                    "image_id": image_id,
                    "class_label": class_label,
                    "alpha": float(alpha_val),
                    "PSNR": round(psnr_val, 6),
                    "SSIM": round(ssim_val, 6),
                    "NC": round(mean_nc, 6),
                    "BER": round(mean_ber, 6),
                    "NC_no_attack": round(nc_no_atk, 6),
                    "BER_no_attack": round(ber_no_atk, 6),
                    "objective_score": obj_score,
                    "constraint_satisfied": feasible,
                    "experiment_id": experiment_id,
                }
            )

        # Prefer feasible candidates first, then highest objective_score, then lower alpha tie-breaker
        candidates.sort(
            key=lambda c: (
                int(c["constraint_satisfied"]),
                c["objective_score"],
                -c["alpha"],
            ),
            reverse=True,
        )
        label_rows.append(candidates[0])

    labels_df = pd.DataFrame(label_rows)

    # Ensure required columns appear cleanly first
    ordered_cols = [
        "image_id",
        "alpha",
        "PSNR",
        "SSIM",
        "NC",
        "BER",
        "objective_score",
        "experiment_id",
        "class_label",
        "NC_no_attack",
        "BER_no_attack",
        "constraint_satisfied",
    ]
    labels_df = labels_df[ordered_cols]

    labels_df.to_csv(metadata_dir / "alpha_labels.csv", index=False, encoding="utf-8")
    labels_df.to_csv(experiments_dir / "alpha_labels.csv", index=False, encoding="utf-8")

    alpha_counts = {
        str(k): int(v)
        for k, v in labels_df["alpha"].value_counts().sort_index().items()
    }
    summary = {
        "experiment_id": experiment_id,
        "total_images_labeled": int(len(labels_df)),
        "feasible_count": int(labels_df["constraint_satisfied"].sum()),
        "infeasible_fallback_count": int((~labels_df["constraint_satisfied"]).sum()),
        "unique_optimal_alphas": sorted([float(x) for x in labels_df["alpha"].unique()]),
        "optimal_alpha_distribution": alpha_counts,
        "mean_optimal_alpha": round(float(labels_df["alpha"].mean()), 5),
        "std_optimal_alpha": round(float(labels_df["alpha"].std()), 5),
        "mean_PSNR": round(float(labels_df["PSNR"].mean()), 4),
        "mean_SSIM": round(float(labels_df["SSIM"].mean()), 5),
        "mean_NC": round(float(labels_df["NC"].mean()), 5),
        "mean_BER": round(float(labels_df["BER"].mean()), 5),
        "mean_objective_score": round(float(labels_df["objective_score"].mean()), 5),
    }

    with (experiments_dir / "alpha_labels_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    return labels_df, summary
