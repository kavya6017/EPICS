"""Imperceptibility (PSNR, SSIM) and watermark robustness (NC, BER) evaluation metrics."""

from __future__ import annotations

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def compute_psnr(original_uint8: np.ndarray, watermarked_uint8: np.ndarray) -> float:
    """Compute Peak Signal-to-Noise Ratio (dB) between original and watermarked uint8 images."""
    if original_uint8.shape != watermarked_uint8.shape:
        raise ValueError(
            f"Shape mismatch for PSNR: {original_uint8.shape} vs {watermarked_uint8.shape}"
        )
    if np.array_equal(original_uint8, watermarked_uint8):
        return float("inf")
    return float(
        peak_signal_noise_ratio(
            original_uint8, watermarked_uint8, data_range=255
        )
    )


def compute_ssim(original_uint8: np.ndarray, watermarked_uint8: np.ndarray) -> float:
    """Compute Structural Similarity Index (SSIM) in [-1, 1] on uint8 images."""
    if original_uint8.shape != watermarked_uint8.shape:
        raise ValueError(
            f"Shape mismatch for SSIM: {original_uint8.shape} vs {watermarked_uint8.shape}"
        )
    channel_axis = -1 if original_uint8.ndim == 3 else None
    return float(
        structural_similarity(
            original_uint8,
            watermarked_uint8,
            data_range=255,
            channel_axis=channel_axis,
        )
    )


def compute_nc(
    original_watermark: np.ndarray,
    extracted_watermark: np.ndarray,
) -> float:
    """Compute Normalized Correlation (NC) between reference and extracted binary watermarks."""
    w_ref = (original_watermark > 0.5).astype(np.float64)
    w_ext = (extracted_watermark > 0.5).astype(np.float64)
    if w_ref.shape != w_ext.shape:
        raise ValueError(
            f"Watermark shape mismatch for NC: {w_ref.shape} vs {w_ext.shape}"
        )
    denom = float(np.sqrt(np.sum(w_ref * w_ref)) * np.sqrt(np.sum(w_ext * w_ext)))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(w_ref * w_ext) / denom)


def compute_ber(
    original_watermark: np.ndarray,
    extracted_watermark: np.ndarray,
) -> float:
    """Compute Bit Error Rate (BER) in [0, 1] between binary watermarks."""
    w_ref = original_watermark > 0.5
    w_ext = extracted_watermark > 0.5
    if w_ref.shape != w_ext.shape:
        raise ValueError(
            f"Watermark shape mismatch for BER: {w_ref.shape} vs {w_ext.shape}"
        )
    return float(np.mean(w_ref != w_ext))
