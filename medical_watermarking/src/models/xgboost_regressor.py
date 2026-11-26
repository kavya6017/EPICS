"""Handcrafted medical image feature extraction and standalone XGBoost alpha regressor."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import xgboost as xgb
from scipy.stats import kurtosis, skew
from skimage.feature import graycomatrix, graycoprops
from sklearn.preprocessing import StandardScaler


def _to_grayscale_uint8(image_uint8: np.ndarray) -> np.ndarray:
    if image_uint8.ndim == 2:
        return image_uint8.astype(np.uint8)
    if image_uint8.ndim == 3 and image_uint8.shape[2] == 3:
        return cv2.cvtColor(image_uint8.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    raise ValueError(f"Unsupported image shape for feature extraction: {image_uint8.shape}")


def extract_handcrafted_features(image_uint8: np.ndarray) -> Dict[str, float]:
    """Extract statistical, contrast, edge, texture (GLCM), and histogram features.

    Features are strictly handcrafted from image content and do NOT combine
    with CNN features, preserving XGBoost as an independent baseline.
    """
    gray = _to_grayscale_uint8(image_uint8)
    gray_f = gray.astype(np.float64)

    # 1. Intensity and entropy
    mean_intensity = float(np.mean(gray_f))
    std_intensity = float(np.std(gray_f))

    hist, _ = np.histogram(gray, bins=256, range=(0, 256))
    hist_prob = hist.astype(np.float64) / max(float(hist.sum()), 1.0)
    nz_prob = hist_prob[hist_prob > 0]
    shannon_entropy = float(-np.sum(nz_prob * np.log2(nz_prob)))

    # 2. Contrast metrics
    rms_contrast = std_intensity / 255.0
    g_min = float(np.min(gray_f))
    g_max = float(np.max(gray_f))
    michelson_contrast = (g_max - g_min) / max(g_max + g_min, 1e-6)
    p10, p25, p50, p75, p90 = [
        float(x) for x in np.percentile(gray_f, [10, 25, 50, 75, 90])
    ]
    iqr_intensity = p75 - p25

    # 3. Edge density & gradient sharpness
    edges = cv2.Canny(gray, threshold1=50, threshold2=150)
    canny_edge_density = float(np.mean(edges > 0))
    sobel_x = cv2.Sobel(gray_f, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray_f, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.hypot(sobel_x, sobel_y)
    sobel_grad_mean = float(np.mean(grad_mag))
    sobel_grad_std = float(np.std(grad_mag))
    laplacian_var = float(cv2.Laplacian(gray_f, cv2.CV_64F).var())

    # 4. Texture features via quantized GLCM (32 gray levels)
    levels = 32
    quantized = np.clip((gray.astype(np.int32) * levels) // 256, 0, levels - 1).astype(
        np.uint8
    )
    glcm = graycomatrix(
        quantized,
        distances=[1, 3],
        angles=[0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0],
        levels=levels,
        symmetric=True,
        normed=True,
    )
    glcm_contrast = float(np.mean(graycoprops(glcm, "contrast")))
    glcm_dissimilarity = float(np.mean(graycoprops(glcm, "dissimilarity")))
    glcm_homogeneity = float(np.mean(graycoprops(glcm, "homogeneity")))
    glcm_energy = float(np.mean(graycoprops(glcm, "energy")))
    glcm_correlation = float(np.mean(graycoprops(glcm, "correlation")))

    # 5. Histogram distribution statistics
    flat = gray_f.ravel()
    hist_skewness = float(skew(flat)) if std_intensity > 1e-6 else 0.0
    hist_kurtosis = float(kurtosis(flat)) if std_intensity > 1e-6 else 0.0
    dark_pixel_ratio = float(np.mean(gray <= 15))
    bright_pixel_ratio = float(np.mean(gray >= 220))

    features: Dict[str, float] = {
        "mean_intensity": mean_intensity,
        "std_intensity": std_intensity,
        "shannon_entropy": shannon_entropy,
        "rms_contrast": rms_contrast,
        "michelson_contrast": michelson_contrast,
        "iqr_intensity": iqr_intensity,
        "canny_edge_density": canny_edge_density,
        "sobel_grad_mean": sobel_grad_mean,
        "sobel_grad_std": sobel_grad_std,
        "laplacian_var": laplacian_var,
        "glcm_contrast": glcm_contrast,
        "glcm_dissimilarity": glcm_dissimilarity,
        "glcm_homogeneity": glcm_homogeneity,
        "glcm_energy": glcm_energy,
        "glcm_correlation": glcm_correlation,
        "hist_p10": p10,
        "hist_p25": p25,
        "hist_p50": p50,
        "hist_p75": p75,
        "hist_p90": p90,
        "hist_skewness": hist_skewness,
        "hist_kurtosis": hist_kurtosis,
        "dark_pixel_ratio": dark_pixel_ratio,
        "bright_pixel_ratio": bright_pixel_ratio,
    }

    # 6. Channel statistics (RGB or replicated grayscale)
    if image_uint8.ndim == 3 and image_uint8.shape[2] == 3:
        for idx, name in enumerate(("r", "g", "b")):
            ch = image_uint8[:, :, idx].astype(np.float64)
            features[f"{name}_mean"] = float(np.mean(ch))
            features[f"{name}_std"] = float(np.std(ch))
    else:
        for name in ("r", "g", "b"):
            features[f"{name}_mean"] = mean_intensity
            features[f"{name}_std"] = std_intensity

    return features


class XGBoostAlphaBundle:
    """Wrapper bundling trained XGBRegressor, training-fold StandardScaler, and alpha bounds."""

    def __init__(
        self,
        model: xgb.XGBRegressor,
        feature_names: List[str],
        scaler_mean: np.ndarray,
        scaler_scale: np.ndarray,
        alpha_min: float = 0.03,
        alpha_max: float = 0.10,
        metadata: Dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.feature_names = list(feature_names)
        self.scaler_mean = np.asarray(scaler_mean, dtype=np.float64)
        self.scaler_scale = np.asarray(scaler_scale, dtype=np.float64)
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        self.metadata = metadata or {}

    def predict_from_features(self, feat_dict: Dict[str, float]) -> float:
        """Predict bounded continuous alpha from an extracted feature dictionary."""
        vec = np.array([feat_dict[k] for k in self.feature_names], dtype=np.float64).reshape(
            1, -1
        )
        safe_scale = np.where(self.scaler_scale > 1e-12, self.scaler_scale, 1.0)
        vec_scaled = (vec - self.scaler_mean) / safe_scale
        raw_pred = float(self.model.predict(vec_scaled)[0])
        return float(min(max(raw_pred, self.alpha_min), self.alpha_max))

    def predict_image(self, image_uint8: np.ndarray) -> Tuple[float, Dict[str, float]]:
        """Extract handcrafted features from image and predict alpha."""
        feats = extract_handcrafted_features(image_uint8)
        alpha = self.predict_from_features(feats)
        return alpha, feats


def save_xgboost_bundle(
    model: xgb.XGBRegressor,
    scaler: StandardScaler,
    feature_names: List[str],
    model_path: Path | str,
    meta_path: Path | str,
    alpha_min: float = 0.03,
    alpha_max: float = 0.10,
    metadata: Dict[str, Any] | None = None,
) -> Tuple[Path, Path]:
    """Persist XGBoost model (.json) and scaler/feature metadata (.json)."""
    m_path = Path(model_path)
    j_path = Path(meta_path)
    m_path.parent.mkdir(parents=True, exist_ok=True)
    j_path.parent.mkdir(parents=True, exist_ok=True)

    model.save_model(str(m_path))
    payload = {
        "feature_names": list(feature_names),
        "scaler_mean": [float(x) for x in scaler.mean_],
        "scaler_scale": [float(x) for x in scaler.scale_],
        "alpha_min": float(alpha_min),
        "alpha_max": float(alpha_max),
        "model_path": str(m_path),
        "metadata": metadata or {},
    }
    with j_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return m_path, j_path


def load_xgboost_bundle(
    model_path: Path | str,
    meta_path: Path | str,
) -> XGBoostAlphaBundle:
    """Load saved XGBoost regressor and its scaler metadata."""
    m_path = Path(model_path)
    j_path = Path(meta_path)
    if not m_path.exists():
        raise FileNotFoundError(f"XGBoost model file not found: {m_path}")
    if not j_path.exists():
        raise FileNotFoundError(f"XGBoost metadata file not found: {j_path}")

    regressor = xgb.XGBRegressor()
    regressor.load_model(str(m_path))

    with j_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    return XGBoostAlphaBundle(
        model=regressor,
        feature_names=payload["feature_names"],
        scaler_mean=np.asarray(payload["scaler_mean"], dtype=np.float64),
        scaler_scale=np.asarray(payload["scaler_scale"], dtype=np.float64),
        alpha_min=float(payload["alpha_min"]),
        alpha_max=float(payload["alpha_max"]),
        metadata=payload.get("metadata", {}),
    )
