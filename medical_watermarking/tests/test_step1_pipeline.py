"""Unit tests for dataset discovery, inspection, preprocessing, and leakage-free splitting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.dataset.discovery import discover_dataset
from src.dataset.inspector import inspect_dataset
from src.dataset.splitter import create_data_splits
from src.preprocessing.pipeline import (
    PreprocessingConfig,
    detect_black_border_box,
    get_split_transform,
    normalize_image,
    preprocess_image,
)


def _save_synthetic_rgb(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8)).save(path)


def test_discovery_supports_formats_and_detects_multiple_candidates(tmp_path: Path) -> None:
    proj = tmp_path / "medical_watermarking"
    proj.mkdir()

    ds1 = tmp_path / "DatasetOne"
    ds2 = tmp_path / "DatasetTwo"
    arr = np.random.default_rng(0).integers(20, 200, size=(32, 32, 3), dtype=np.uint8)
    _save_synthetic_rgb(ds1 / "cls_a" / "img1.jpg", arr)
    _save_synthetic_rgb(ds1 / "cls_a" / "img2.tiff", arr)
    _save_synthetic_rgb(ds2 / "cls_b" / "img3.bmp", arr)

    multi = discover_dataset(
        project_root=proj,
        search_roots=[".."],
        excluded_dirs=[".venv"],
    )
    assert multi.requires_user_confirmation is True
    assert len(multi.candidates) == 2

    explicit = discover_dataset(
        project_root=proj,
        search_roots=[".."],
        excluded_dirs=[".venv"],
        explicit_dataset_dir=ds1,
    )
    assert explicit.requires_user_confirmation is False
    assert len(explicit.images) == 2


def test_inspector_detects_corrupted_and_exact_duplicates(tmp_path: Path) -> None:
    proj = tmp_path / "medical_watermarking"
    proj.mkdir()
    ds = tmp_path / "Data"

    rng = np.random.default_rng(7)
    img_a = rng.integers(30, 220, size=(48, 48, 3), dtype=np.uint8)
    img_b = rng.integers(30, 220, size=(48, 48, 3), dtype=np.uint8)

    _save_synthetic_rgb(ds / "healthy" / "a.png", img_a)
    _save_synthetic_rgb(ds / "healthy" / "a_dup.png", img_a)
    _save_synthetic_rgb(ds / "glaucoma" / "b.png", img_b)

    bad_path = ds / "glaucoma" / "corrupt.jpg"
    bad_path.parent.mkdir(parents=True, exist_ok=True)
    bad_path.write_bytes(b"not-a-valid-jpeg")

    disc = discover_dataset(proj, search_roots=[".."], excluded_dirs=[])
    df, report = inspect_dataset(
        images=disc.images,
        dataset_root=disc.selected_root,
        output_dir=proj / "outputs" / "inspection",
        metadata_dir=proj / "data" / "metadata",
    )

    assert report["total_images"] == 4
    assert report["unreadable_images"]["count"] == 1
    assert report["duplicates"]["exact_file_duplicate_count"] == 1
    assert len(df) == 4


def test_preprocessing_border_crop_resize_norm_and_aug_guard() -> None:
    img = np.zeros((100, 120, 3), dtype=np.uint8)
    # Bright central anatomical region with thick black outer margins
    img[20:80, 25:95] = 180

    crop_box, cropped = detect_black_border_box(
        img, intensity_threshold=12, margin_px=4, min_retained_area_ratio=0.35
    )
    assert cropped is True
    x1, y1, x2, y2 = crop_box
    assert x1 <= 25 and y1 <= 20 and x2 >= 95 and y2 >= 80

    cfg = PreprocessingConfig(target_size=(64, 64), min_retained_area_ratio=0.35)
    res = preprocess_image(img, cfg)
    assert res.image_uint8.shape == (64, 64, 3)
    assert res.image_normalized.dtype == np.float32
    assert 0.0 <= float(res.image_normalized.min()) <= float(res.image_normalized.max()) <= 1.0

    norm_check = normalize_image(np.array([0, 255], dtype=np.uint8), mode="zero_one")
    assert np.allclose(norm_check, [0.0, 1.0])

    # Augmentation strictly disallowed on val/test
    with pytest.raises(ValueError):
        get_split_transform(cfg, split="val", augment=True)
    with pytest.raises(ValueError):
        get_split_transform(cfg, split="test", augment=True)
    train_fn = get_split_transform(cfg, split="train", augment=True)
    assert callable(train_fn)


def test_splitter_prevents_group_leakage(tmp_path: Path) -> None:
    rows = []
    # 9 distinct groups across 3 classes, with duplicate images inside grp_0000
    for idx in range(9):
        cls = ["healthy", "glaucoma", "dr"][idx % 3]
        gid = "grp_0000" if idx in (0, 3) else f"grp_{idx:04d}"
        rows.append(
            {
                "image_id": f"img_{idx}",
                "class_label": cls,
                "duplicate_group_id": gid,
                "original_path": f"/orig/img_{idx}.png",
                "processed_path": f"/proc/img_{idx}.png",
            }
        )
    manifest = pd.DataFrame(rows)
    split_df, summary = create_data_splits(
        manifest_df=manifest,
        splits_dir=tmp_path / "splits",
        n_folds=3,
        seed=42,
    )
    assert summary["leakage_audit"]["leakage_checks_passed"] is True
    grp0_splits = set(split_df[split_df["duplicate_group_id"] == "grp_0000"]["split"])
    assert len(grp0_splits) == 1
