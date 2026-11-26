"""Binary watermark preparation, generation, and loading utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from PIL import Image


def create_default_binary_watermark(size: Tuple[int, int] = (64, 64)) -> np.ndarray:
    """Create a deterministic black-and-white research watermark pattern in {0, 1}.

    Includes asymmetric registration markers and structured high/low-frequency blocks
    so geometric orientation and bit-level corruption are visually obvious.
    """
    h, w = int(size[0]), int(size[1])
    if h < 16 or w < 16:
        raise ValueError(f"Watermark dimensions must be >= 16x16, got {size}")

    canvas = np.zeros((h, w), dtype=np.uint8)

    # Outer border frame
    border = max(2, min(h, w) // 16)
    canvas[border : h - border, border : border * 2] = 255
    canvas[border : h - border, w - border * 2 : w - border] = 255
    canvas[border : border * 2, border : w - border] = 255
    canvas[h - border * 2 : h - border, border : w - border] = 255

    # Inner medical cross symbol (asymmetric accent in top-left for orientation check)
    cy, cx = h // 2, w // 2
    arm_len = max(6, min(h, w) // 4)
    arm_half_w = max(2, min(h, w) // 12)
    canvas[cy - arm_len : cy + arm_len, cx - arm_half_w : cx + arm_half_w] = 255
    canvas[cy - arm_half_w : cy + arm_half_w, cx - arm_len : cx + arm_len] = 255

    # Corner calibration squares (top-left solid, bottom-right hollow)
    box = max(4, min(h, w) // 8)
    pad = border * 3
    canvas[pad : pad + box, pad : pad + box] = 255
    canvas[h - pad - box : h - pad, w - pad - box : w - pad] = 255
    inner_pad = max(1, box // 4)
    canvas[
        h - pad - box + inner_pad : h - pad - inner_pad,
        w - pad - box + inner_pad : w - pad - inner_pad,
    ] = 0

    # Checkerboard micro-pattern in top-right quadrant for spatial resolution probe
    for y in range(pad, pad + box):
        for x in range(w - pad - box, w - pad):
            if ((x + y) // 2) % 2 == 0:
                canvas[y, x] = 255

    return (canvas >= 128).astype(np.float64)


def save_watermark_png(watermark: np.ndarray, output_path: Path | str) -> Path:
    """Save binary watermark array ({0, 1} or {0, 255}) as an 8-bit grayscale PNG."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    binary_u8 = np.where(watermark > 0.5, 255, 0).astype(np.uint8)
    Image.fromarray(binary_u8, mode="L").save(out, format="PNG")
    return out


def load_or_create_watermark(
    watermark_path: Path | str,
    target_size: Tuple[int, int] = (64, 64),
    overwrite_default: bool = False,
) -> np.ndarray:
    """Load an existing binary watermark PNG or generate the default research watermark.

    If a user replaces the PNG file at `watermark_path`, it is loaded, resized
    nearest-neighbor if needed to `target_size`, and binarized cleanly into {0.0, 1.0}.
    """
    path = Path(watermark_path)
    if not path.exists() or overwrite_default:
        wm = create_default_binary_watermark(size=target_size)
        save_watermark_png(wm, path)
        return wm

    with Image.open(path) as img:
        gray = img.convert("L")
        arr = np.asarray(gray, dtype=np.uint8)

    if arr.shape != tuple(target_size):
        arr = cv2.resize(
            arr,
            (int(target_size[1]), int(target_size[0])),
            interpolation=cv2.INTER_NEAREST,
        )

    return (arr >= 128).astype(np.float64)
