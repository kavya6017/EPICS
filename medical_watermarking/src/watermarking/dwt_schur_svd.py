"""DWT-Schur-SVD medical image watermarking embedding and non-blind extraction."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
import pywt
from scipy.linalg import schur


@dataclass
class WatermarkExtractionContext:
    """Host and watermark singular-value metadata required for non-blind extraction.

    Note: Because extraction uses `host_singular_values` from the original host
    image's Schur-decomposed LL sub-band, this method is explicitly **non-blind**.
    """

    alpha: float
    wavelet: str
    dwt_mode: str
    watermark_shape: Tuple[int, int]
    host_singular_values: np.ndarray  # S_host
    watermark_u: np.ndarray  # U_w
    watermark_vt: np.ndarray  # Vt_w
    is_color: bool
    is_non_blind: bool = True


@dataclass
class EmbeddingResult:
    """Output of DWT-Schur-SVD watermark embedding."""

    watermarked_uint8: np.ndarray
    watermarked_y_float: np.ndarray
    host_y_float: np.ndarray
    context: WatermarkExtractionContext
    embedding_time_sec: float


@dataclass
class ExtractionResult:
    """Output of DWT-Schur-SVD non-blind watermark extraction."""

    extracted_continuous: np.ndarray
    extracted_binary: np.ndarray
    extraction_time_sec: float


def dwt2_decompose(
    channel: np.ndarray,
    wavelet: str = "haar",
    mode: str = "symmetric",
) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Apply 1-level 2D DWT decomposing host channel into LL, (LH, HL, HH)."""
    ll, (lh, hl, hh) = pywt.dwt2(channel.astype(np.float64), wavelet, mode=mode)
    return ll, (lh, hl, hh)


def idwt2_reconstruct(
    ll: np.ndarray,
    details: Tuple[np.ndarray, np.ndarray, np.ndarray],
    wavelet: str = "haar",
    mode: str = "symmetric",
) -> np.ndarray:
    """Reconstruct 2D channel via inverse 2D DWT from LL and preserved detail bands."""
    return pywt.idwt2((ll, details), wavelet, mode=mode)


def schur_decompose_real(matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute real Schur decomposition: A = Q @ T @ Q.T.

    Returns (T, Q) matching SciPy's `scipy.linalg.schur(A, output='real')` convention.
    """
    t_mat, q_mat = schur(matrix.astype(np.float64), output="real")
    return t_mat, q_mat


def schur_reconstruct(t_mat: np.ndarray, q_mat: np.ndarray) -> np.ndarray:
    """Reconstruct matrix A = Q @ T @ Q.T from its real Schur form."""
    return q_mat @ t_mat @ q_mat.T


def svd_decompose(matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Singular Value Decomposition: A = U @ diag(S) @ Vt."""
    u_mat, s_vec, vt_mat = np.linalg.svd(matrix.astype(np.float64), full_matrices=False)
    return u_mat, s_vec, vt_mat


def svd_reconstruct(
    u_mat: np.ndarray,
    s_vec: np.ndarray,
    vt_mat: np.ndarray,
) -> np.ndarray:
    """Reconstruct matrix A = U @ diag(S) @ Vt from SVD factors."""
    return (u_mat * s_vec) @ vt_mat


def verify_decompositions(
    channel: np.ndarray,
    wavelet: str = "haar",
    mode: str = "symmetric",
) -> Dict[str, float]:
    """Verify numerical reconstruction accuracy of DWT, Schur, and SVD on a host channel."""
    ll, details = dwt2_decompose(channel, wavelet=wavelet, mode=mode)
    recon_dwt = idwt2_reconstruct(ll, details, wavelet=wavelet, mode=mode)
    dwt_max_err = float(np.max(np.abs(channel.astype(np.float64) - recon_dwt)))

    t_mat, q_mat = schur_decompose_real(ll)
    recon_schur = schur_reconstruct(t_mat, q_mat)
    schur_max_err = float(np.max(np.abs(ll - recon_schur)))
    orth_err = float(np.max(np.abs(q_mat.T @ q_mat - np.eye(q_mat.shape[0]))))

    u_mat, s_vec, vt_mat = svd_decompose(t_mat)
    recon_svd = svd_reconstruct(u_mat, s_vec, vt_mat)
    svd_max_err = float(np.max(np.abs(t_mat - recon_svd)))

    return {
        "dwt_max_abs_error": dwt_max_err,
        "schur_max_abs_error": schur_max_err,
        "schur_orthogonality_error": orth_err,
        "svd_max_abs_error": svd_max_err,
    }


def _extract_luminance_and_chroma(
    image_uint8: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray | None, bool]:
    """Extract normalized [0, 1] luminance channel and optional CrCb channels."""
    if image_uint8.ndim == 2:
        y_float = image_uint8.astype(np.float64) / 255.0
        return y_float, None, False
    if image_uint8.ndim == 3 and image_uint8.shape[2] == 3:
        ycrcb = cv2.cvtColor(image_uint8, cv2.COLOR_RGB2YCrCb)
        y_float = ycrcb[:, :, 0].astype(np.float64) / 255.0
        crcb = ycrcb[:, :, 1:].copy()
        return y_float, crcb, True
    raise ValueError(f"Unsupported image shape for watermarking: {image_uint8.shape}")


def _recombine_luminance_and_chroma(
    y_float: np.ndarray,
    crcb: np.ndarray | None,
) -> np.ndarray:
    """Convert modified [0, 1] luminance and original chroma back to uint8 image."""
    y_u8 = np.clip(np.rint(y_float * 255.0), 0, 255).astype(np.uint8)
    if crcb is None:
        return y_u8
    ycrcb = np.dstack([y_u8, crcb])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)


def embed_watermark(
    host_uint8: np.ndarray,
    watermark_binary: np.ndarray,
    alpha: float,
    wavelet: str = "haar",
    dwt_mode: str = "symmetric",
) -> EmbeddingResult:
    """Embed a binary watermark into the host image via DWT -> Schur -> SVD.

    Embedding rule:
        S_embedded[:k] = S_host[:k] + alpha * S_watermark
    where k = min(len(S_host), len(S_watermark)).
    """
    if alpha <= 0.0:
        raise ValueError(f"Embedding strength alpha must be positive, got {alpha}")

    t_start = time.perf_counter()

    host_y, crcb, is_color = _extract_luminance_and_chroma(host_uint8)

    # 1. 2D Haar DWT
    ll, details = dwt2_decompose(host_y, wavelet=wavelet, mode=dwt_mode)

    # 2. Real Schur decomposition on LL sub-band: LL = Q @ T @ Q.T
    t_host, q_host = schur_decompose_real(ll)

    # 3. SVD on T_host and binary watermark W
    u_host, s_host, vt_host = svd_decompose(t_host)
    u_wm, s_wm, vt_wm = svd_decompose(watermark_binary)

    k = len(s_wm)
    if k > len(s_host):
        raise ValueError(
            f"Watermark singular value count ({k}) exceeds host LL rank ({len(s_host)})."
        )

    # 4. Singular-value modification: S_embedded = S_host + alpha * S_watermark
    s_embedded = s_host.copy()
    s_embedded[:k] = s_host[:k] + float(alpha) * s_wm

    # 5. Inverse SVD
    t_embedded = svd_reconstruct(u_host, s_embedded, vt_host)

    # 6. Inverse Schur
    ll_embedded = schur_reconstruct(t_embedded, q_host)

    # 7. Inverse DWT (with preserved LH, HL, HH)
    y_watermarked = idwt2_reconstruct(
        ll_embedded, details, wavelet=wavelet, mode=dwt_mode
    )
    # Match original host spatial shape if odd-dimension padding occurred
    y_watermarked = y_watermarked[: host_y.shape[0], : host_y.shape[1]]

    watermarked_uint8 = _recombine_luminance_and_chroma(y_watermarked, crcb)

    elapsed = time.perf_counter() - t_start

    context = WatermarkExtractionContext(
        alpha=float(alpha),
        wavelet=wavelet,
        dwt_mode=dwt_mode,
        watermark_shape=(int(watermark_binary.shape[0]), int(watermark_binary.shape[1])),
        host_singular_values=s_host.copy(),
        watermark_u=u_wm.copy(),
        watermark_vt=vt_wm.copy(),
        is_color=is_color,
        is_non_blind=True,
    )

    return EmbeddingResult(
        watermarked_uint8=watermarked_uint8,
        watermarked_y_float=y_watermarked,
        host_y_float=host_y,
        context=context,
        embedding_time_sec=elapsed,
    )


def extract_watermark(
    received_image: np.ndarray,
    context: WatermarkExtractionContext,
    threshold: float = 0.5,
) -> ExtractionResult:
    """Non-blind watermark extraction from a watermarked (possibly attacked) image.

    Accepts either uint8 [0, 255] image or float64 luminance channel [0, 1].
    """
    t_start = time.perf_counter()

    if received_image.dtype == np.uint8:
        y_rec, _, _ = _extract_luminance_and_chroma(received_image)
    else:
        y_rec = received_image.astype(np.float64)

    ll_rec, _ = dwt2_decompose(
        y_rec, wavelet=context.wavelet, mode=context.dwt_mode
    )
    t_rec, _ = schur_decompose_real(ll_rec)
    _, s_rec, _ = svd_decompose(t_rec)

    k = len(context.watermark_u)
    s_wm_est = (s_rec[:k] - context.host_singular_values[:k]) / context.alpha

    extracted_cont = svd_reconstruct(
        context.watermark_u, s_wm_est, context.watermark_vt
    )
    extracted_bin = (extracted_cont >= threshold).astype(np.float64)

    elapsed = time.perf_counter() - t_start
    return ExtractionResult(
        extracted_continuous=extracted_cont,
        extracted_binary=extracted_bin,
        extraction_time_sec=elapsed,
    )


def save_extraction_context(
    context: WatermarkExtractionContext,
    output_path: Path | str,
) -> Path:
    """Serialize non-blind WatermarkExtractionContext metadata to a compressed NPZ file."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        alpha=np.array([context.alpha], dtype=np.float64),
        wavelet=np.array([context.wavelet]),
        dwt_mode=np.array([context.dwt_mode]),
        watermark_shape=np.array(context.watermark_shape, dtype=np.int64),
        host_singular_values=context.host_singular_values.astype(np.float64),
        watermark_u=context.watermark_u.astype(np.float64),
        watermark_vt=context.watermark_vt.astype(np.float64),
        is_color=np.array([int(context.is_color)], dtype=np.int8),
        is_non_blind=np.array([int(context.is_non_blind)], dtype=np.int8),
    )
    return out


def load_extraction_context(
    context_path: Path | str,
) -> WatermarkExtractionContext:
    """Load non-blind WatermarkExtractionContext metadata from an NPZ file."""
    path = Path(context_path)
    if not path.exists():
        raise FileNotFoundError(f"Extraction context file not found: {path}")

    required_keys = {
        "alpha",
        "wavelet",
        "dwt_mode",
        "watermark_shape",
        "host_singular_values",
        "watermark_u",
        "watermark_vt",
        "is_color",
    }
    with np.load(path, allow_pickle=False) as data:
        missing = required_keys - set(data.files)
        if missing:
            raise ValueError(f"Invalid extraction context metadata; missing keys: {sorted(missing)}")
        return WatermarkExtractionContext(
            alpha=float(data["alpha"][0]),
            wavelet=str(data["wavelet"][0]),
            dwt_mode=str(data["dwt_mode"][0]),
            watermark_shape=(int(data["watermark_shape"][0]), int(data["watermark_shape"][1])),
            host_singular_values=np.asarray(data["host_singular_values"], dtype=np.float64),
            watermark_u=np.asarray(data["watermark_u"], dtype=np.float64),
            watermark_vt=np.asarray(data["watermark_vt"], dtype=np.float64),
            is_color=bool(int(data["is_color"][0])),
            is_non_blind=bool(int(data["is_non_blind"][0])) if "is_non_blind" in data.files else True,
        )
