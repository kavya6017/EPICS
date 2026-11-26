"""Reusable medical image preprocessing pipeline preserving original images and anatomical structures."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps


@dataclass(frozen=True)
class PreprocessingConfig:
    """Configuration parameters for medical image preprocessing."""

    target_size: Tuple[int, int] = (512, 512)
    preserve_aspect_ratio: bool = True
    pad_value: int = 0
    border_crop_enabled: bool = True
    border_intensity_threshold: int = 12
    border_margin_px: int = 4
    min_retained_area_ratio: float = 0.45
    normalization: str = "zero_one"
    output_format: str = "png"


@dataclass
class PreprocessResult:
    """Processed image outputs and full audit metadata."""

    image_uint8: np.ndarray
    image_normalized: np.ndarray
    original_shape: Tuple[int, int, int]
    crop_box: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    border_cropped: bool
    resized_shape: Tuple[int, int]
    padding: Tuple[int, int, int, int]  # (top, bottom, left, right)
    scale_factor: float


def load_medical_image(path: Path | str) -> np.ndarray:
    """Load an image safely in RGB/grayscale uint8 format without modifying the source file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Image file not found: {file_path}")

    with Image.open(file_path) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode in ("RGBA", "LA", "P"):
            img = img.convert("RGB")
        elif img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        arr = np.asarray(img)

    validate_image_array(arr, source_name=str(file_path))
    return arr


def validate_image_array(arr: np.ndarray, source_name: str = "image") -> None:
    """Validate that an image array is non-empty, finite, and has valid dimensions."""
    if not isinstance(arr, np.ndarray) or arr.size == 0:
        raise ValueError(f"Empty or invalid image array for {source_name}")
    if arr.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D array for {source_name}, got shape {arr.shape}")
    if arr.shape[0] < 8 or arr.shape[1] < 8:
        raise ValueError(f"Image spatial dimensions too small ({arr.shape}) for {source_name}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite pixel values detected in {source_name}")


def detect_black_border_box(
    image: np.ndarray,
    intensity_threshold: int = 12,
    margin_px: int = 4,
    min_retained_area_ratio: float = 0.45,
) -> Tuple[Tuple[int, int, int, int], bool]:
    """Conservatively detect outer black borders while protecting anatomical structures.

    Returns ((x1, y1, x2, y2), border_cropped).
    """
    h, w = image.shape[:2]
    full_box = (0, 0, w, h)

    if image.ndim == 3:
        intensity = np.max(image[:, :, :3], axis=2)
    else:
        intensity = image

    # Smooth slight JPEG compression artifacts in dark margins before thresholding
    blurred = cv2.medianBlur(intensity.astype(np.uint8), 5)
    mask = (blurred > intensity_threshold).astype(np.uint8)

    # Morphological closing keeps faint peripheral retinal rims connected
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return full_box, False

    x1 = max(0, int(xs.min()) - margin_px)
    y1 = max(0, int(ys.min()) - margin_px)
    x2 = min(w, int(xs.max()) + 1 + margin_px)
    y2 = min(h, int(ys.max()) + 1 + margin_px)

    crop_w = x2 - x1
    crop_h = y2 - y1
    if crop_w <= 0 or crop_h <= 0:
        return full_box, False

    retained_ratio = (crop_w * crop_h) / float(w * h)
    if retained_ratio < min_retained_area_ratio:
        # Safety guard: avoid cropping if it would remove more than allowed area
        return full_box, False

    # Only report cropped if at least 1% margin was removed on any side
    trimmed_fraction = 1.0 - retained_ratio
    if trimmed_fraction < 0.01:
        return full_box, False

    return (x1, y1, x2, y2), True


def resize_with_aspect_ratio(
    image: np.ndarray,
    target_size: Tuple[int, int],
    preserve_aspect_ratio: bool = True,
    pad_value: int = 0,
) -> Tuple[np.ndarray, Tuple[int, int], Tuple[int, int, int, int], float]:
    """Resize image cleanly using INTER_AREA for shrinking and INTER_LANCZOS4 for enlarging."""
    target_h, target_w = int(target_size[0]), int(target_size[1])
    src_h, src_w = image.shape[:2]

    if not preserve_aspect_ratio:
        interp = (
            cv2.INTER_AREA
            if (target_w < src_w or target_h < src_h)
            else cv2.INTER_LANCZOS4
        )
        resized = cv2.resize(image, (target_w, target_h), interpolation=interp)
        return resized, (target_h, target_w), (0, 0, 0, 0), float(target_w / src_w)

    scale = min(target_w / float(src_w), target_h / float(src_h))
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4
    resized = cv2.resize(image, (new_w, new_h), interpolation=interp)

    pad_w = target_w - new_w
    pad_h = target_h - new_h
    top = pad_h // 2
    bottom = pad_h - top
    left = pad_w // 2
    right = pad_w - left

    if image.ndim == 3:
        pad_color: Any = [pad_value] * image.shape[2]
    else:
        pad_color = pad_value

    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        borderType=cv2.BORDER_CONSTANT,
        value=pad_color,
    )
    return padded, (new_h, new_w), (top, bottom, left, right), float(scale)


def normalize_image(image: np.ndarray, mode: str = "zero_one") -> np.ndarray:
    """Normalize pixel values into float32."""
    arr = image.astype(np.float32)
    if mode == "zero_one":
        return np.clip(arr / 255.0, 0.0, 1.0)
    if mode == "minus_one_one":
        return np.clip((arr / 127.5) - 1.0, -1.0, 1.0)
    if mode == "zscore":
        std = float(np.std(arr))
        mean = float(np.mean(arr))
        return (arr - mean) / (std if std > 1e-6 else 1.0)
    raise ValueError(f"Unsupported normalization mode: {mode}")


def preprocess_image(
    image: np.ndarray,
    config: PreprocessingConfig,
) -> PreprocessResult:
    """Apply validation, conservative border removal, resizing, and normalization."""
    validate_image_array(image)
    orig_h, orig_w = image.shape[:2]
    orig_c = 1 if image.ndim == 2 else image.shape[2]

    if config.border_crop_enabled:
        crop_box, border_cropped = detect_black_border_box(
            image,
            intensity_threshold=config.border_intensity_threshold,
            margin_px=config.border_margin_px,
            min_retained_area_ratio=config.min_retained_area_ratio,
        )
    else:
        crop_box, border_cropped = (0, 0, orig_w, orig_h), False

    x1, y1, x2, y2 = crop_box
    cropped = image[y1:y2, x1:x2]

    processed_u8, resized_shape, padding, scale_factor = resize_with_aspect_ratio(
        cropped,
        target_size=config.target_size,
        preserve_aspect_ratio=config.preserve_aspect_ratio,
        pad_value=config.pad_value,
    )
    normalized = normalize_image(processed_u8, mode=config.normalization)

    return PreprocessResult(
        image_uint8=processed_u8,
        image_normalized=normalized,
        original_shape=(orig_h, orig_w, orig_c),
        crop_box=crop_box,
        border_cropped=border_cropped,
        resized_shape=resized_shape,
        padding=padding,
        scale_factor=scale_factor,
    )


def get_split_transform(
    config: PreprocessingConfig,
    split: str,
    augment: bool = False,
) -> Callable[[np.ndarray], np.ndarray]:
    """Return a split-safe preprocessing callable.

    Raises ValueError if augmentation is requested on validation or test splits.
    """
    normalized_split = split.strip().lower()
    if normalized_split not in {"train", "val", "test"}:
        raise ValueError(f"Invalid split '{split}'. Expected 'train', 'val', or 'test'.")
    if augment and normalized_split in {"val", "test"}:
        raise ValueError(
            f"Augmentation is strictly forbidden for '{normalized_split}' split."
        )

    def _transform(image: np.ndarray) -> np.ndarray:
        return preprocess_image(image, config).image_normalized

    return _transform


def run_preprocessing_pipeline(
    inspection_df: pd.DataFrame,
    processed_dir: Path,
    config: PreprocessingConfig,
) -> pd.DataFrame:
    """Preprocess all valid images, saving outputs separately without modifying originals."""
    images_out_dir = processed_dir / "images"
    images_out_dir.mkdir(parents=True, exist_ok=True)

    valid_df = inspection_df[
        inspection_df["readable"] & ~inspection_df["corrupted"]
    ].copy()

    manifest_rows: List[Dict[str, Any]] = []
    for row in valid_df.itertuples():
        src_path = Path(row.absolute_path)
        raw_img = load_medical_image(src_path)
        res = preprocess_image(raw_img, config)

        class_dir = images_out_dir / str(row.class_label)
        class_dir.mkdir(parents=True, exist_ok=True)
        out_name = f"{Path(str(row.filename)).stem}.{config.output_format}"
        out_path = class_dir / out_name

        # Save lossless processed image without touching original source file
        pil_out = Image.fromarray(res.image_uint8)
        pil_out.save(out_path, format=config.output_format.upper())

        manifest_rows.append(
            {
                "image_id": row.image_id,
                "class_label": row.class_label,
                "duplicate_group_id": row.duplicate_group_id,
                "original_path": str(src_path),
                "processed_path": str(out_path.resolve()),
                "orig_width": res.original_shape[1],
                "orig_height": res.original_shape[0],
                "orig_channels": res.original_shape[2],
                "border_cropped": res.border_cropped,
                "crop_x1": res.crop_box[0],
                "crop_y1": res.crop_box[1],
                "crop_x2": res.crop_box[2],
                "crop_y2": res.crop_box[3],
                "resized_height": res.resized_shape[0],
                "resized_width": res.resized_shape[1],
                "pad_top": res.padding[0],
                "pad_bottom": res.padding[1],
                "pad_left": res.padding[2],
                "pad_right": res.padding[3],
                "scale_factor": round(res.scale_factor, 6),
                "final_height": int(res.image_uint8.shape[0]),
                "final_width": int(res.image_uint8.shape[1]),
                "norm_mode": config.normalization,
                "norm_min": round(float(np.min(res.image_normalized)), 6),
                "norm_max": round(float(np.max(res.image_normalized)), 6),
                "norm_mean": round(float(np.mean(res.image_normalized)), 6),
                "norm_std": round(float(np.std(res.image_normalized)), 6),
            }
        )

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(
        processed_dir / "preprocessing_manifest.csv",
        index=False,
        encoding="utf-8",
    )
    return manifest_df
