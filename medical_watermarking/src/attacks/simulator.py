"""Configurable image distortion and attack simulations for watermark robustness testing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict

import cv2
import numpy as np


@dataclass(frozen=True)
class AttackSpec:
    """Definition of a single attack configuration."""

    attack_type: str
    severity_label: str
    params: Dict[str, Any]


def apply_no_attack(image_uint8: np.ndarray, **_: Any) -> np.ndarray:
    """Return an unmodified copy of the uint8 image (ideal baseline)."""
    return image_uint8.copy()


def apply_jpeg_compression(image_uint8: np.ndarray, quality: int = 70) -> np.ndarray:
    """Simulate lossy JPEG compression at the specified quality factor (1-100)."""
    q = int(np.clip(quality, 1, 100))
    if image_uint8.ndim == 3 and image_uint8.shape[2] == 3:
        bgr = cv2.cvtColor(image_uint8, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if not ok:
            raise RuntimeError("JPEG encoding failed.")
        decoded_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return cv2.cvtColor(decoded_bgr, cv2.COLOR_BGR2RGB)
    ok, buf = cv2.imencode(".jpg", image_uint8, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if not ok:
        raise RuntimeError("JPEG encoding failed.")
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)


def apply_gaussian_noise(
    image_uint8: np.ndarray,
    sigma: float = 10.0,
    seed: int = 42,
) -> np.ndarray:
    """Add zero-mean additive Gaussian noise with standard deviation `sigma` (0-255 scale)."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=float(sigma), size=image_uint8.shape)
    noisy = image_uint8.astype(np.float64) + noise
    return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)


def apply_salt_and_pepper(
    image_uint8: np.ndarray,
    amount: float = 0.01,
    seed: int = 42,
) -> np.ndarray:
    """Apply salt-and-pepper impulse noise affecting `amount` fraction of pixels."""
    amt = float(np.clip(amount, 0.0, 1.0))
    rng = np.random.default_rng(seed)
    out = image_uint8.copy()
    h, w = out.shape[:2]
    rand_mask = rng.random((h, w))
    salt_mask = rand_mask < (amt / 2.0)
    pepper_mask = (rand_mask >= (amt / 2.0)) & (rand_mask < amt)

    if out.ndim == 3:
        out[salt_mask] = [255, 255, 255]
        out[pepper_mask] = [0, 0, 0]
    else:
        out[salt_mask] = 255
        out[pepper_mask] = 0
    return out


def apply_median_filter(image_uint8: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Apply spatial median filter with odd kernel size `ksize`."""
    k = int(ksize)
    if k < 3 or k % 2 == 0:
        raise ValueError(f"Median filter kernel size must be odd >= 3, got {ksize}")
    return cv2.medianBlur(image_uint8, k)


def apply_gaussian_blur(
    image_uint8: np.ndarray,
    ksize: int = 5,
    sigma: float = 1.0,
) -> np.ndarray:
    """Apply Gaussian smoothing filter."""
    k = int(ksize)
    if k < 3 or k % 2 == 0:
        raise ValueError(f"Gaussian blur kernel size must be odd >= 3, got {ksize}")
    return cv2.GaussianBlur(image_uint8, (k, k), sigmaX=float(sigma))


ATTACK_REGISTRY: Dict[str, Callable[..., np.ndarray]] = {
    "no_attack": apply_no_attack,
    "jpeg_compression": apply_jpeg_compression,
    "gaussian_noise": apply_gaussian_noise,
    "salt_and_pepper": apply_salt_and_pepper,
    "median_filter": apply_median_filter,
    "gaussian_blur": apply_gaussian_blur,
}


def apply_attack(
    image_uint8: np.ndarray,
    attack_spec: AttackSpec,
) -> np.ndarray:
    """Dispatch and apply an attack safely without mutating the input array."""
    fn = ATTACK_REGISTRY.get(attack_spec.attack_type)
    if fn is None:
        raise ValueError(f"Unknown attack type: {attack_spec.attack_type}")
    return fn(image_uint8.copy(), **attack_spec.params)
