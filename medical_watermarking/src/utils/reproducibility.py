"""Reproducibility, alpha-range validation, and regression evaluation helpers."""

from __future__ import annotations

import math
import random
from typing import Dict, Iterable, Sequence

import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def set_global_seed(seed: int = 42) -> None:
    """Set deterministic random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def validate_alpha_value(
    alpha: float,
    alpha_min: float = 0.03,
    alpha_max: float = 0.10,
) -> float:
    """Validate that predicted alpha is finite and within the approved range."""
    val = float(alpha)
    if not math.isfinite(val):
        raise ValueError(f"Predicted alpha is non-finite: {alpha}")
    if val < alpha_min or val > alpha_max:
        raise ValueError(
            f"Predicted alpha {val:.6f} outside experimentally approved range "
            f"[{alpha_min:.4f}, {alpha_max:.4f}]."
        )
    return val


def clamp_alpha_value(
    alpha: float,
    alpha_min: float = 0.03,
    alpha_max: float = 0.10,
) -> float:
    """Clamp finite alpha into the approved range [alpha_min, alpha_max]."""
    val = float(alpha)
    if not math.isfinite(val):
        raise ValueError(f"Alpha value must be finite, got {alpha}")
    return float(min(max(val, alpha_min), alpha_max))


def compute_regression_metrics(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
) -> Dict[str, float | bool | str]:
    """Compute MAE, RMSE, bias, max error, and R2 (with variance diagnostic)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError(f"Invalid target/prediction shapes: {yt.shape} vs {yp.shape}")

    mae = float(mean_absolute_error(yt, yp))
    rmse = float(math.sqrt(mean_squared_error(yt, yp)))
    residuals = yt - yp
    mean_bias = float(np.mean(residuals))
    max_abs_error = float(np.max(np.abs(residuals)))

    target_var = float(np.var(yt))
    r2_meaningful = bool(yt.size >= 3 and target_var > 1e-10)
    if r2_meaningful:
        r2_val = float(r2_score(yt, yp))
        r2_note = (
            "Computed on finite-variance targets; note that narrow binary-clustered "
            "alpha labels (e.g., 0.05 vs 0.08) amplify R2 sensitivity on small folds."
        )
    else:
        r2_val = float("nan")
        r2_note = "R2 is undefined or uninformative because target variance is near zero."

    return {
        "mae": round(mae, 6),
        "rmse": round(rmse, 6),
        "r2": round(r2_val, 6) if math.isfinite(r2_val) else None,
        "r2_meaningful": r2_meaningful,
        "r2_note": r2_note,
        "mean_bias": round(mean_bias, 6),
        "max_abs_error": round(max_abs_error, 6),
        "n_samples": int(yt.size),
    }


def merge_labels_and_folds(
    labels_df,
    folds_df,
):
    """Merge alpha_labels.csv with cv_folds.csv and enforce zero-overlap sanity checks."""
    merged = folds_df.merge(
        labels_df[["image_id", "alpha", "PSNR", "SSIM", "NC", "BER", "objective_score"]],
        on="image_id",
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(labels_df):
        raise ValueError(
            f"Label/fold alignment mismatch: merged={len(merged)} vs labels={len(labels_df)}"
        )
    return merged.sort_values("image_id").reset_index(drop=True)
