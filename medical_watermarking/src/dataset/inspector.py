"""Comprehensive medical image dataset inspection and duplicate/metadata analysis."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import ExifTags, Image, ImageOps

from src.dataset.discovery import DiscoveredImage


PATIENT_EXIF_TAGS = {
    "PatientID",
    "PatientName",
    "ImageDescription",
    "DocumentName",
    "Artist",
    "Copyright",
    "UserComment",
}


def _sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of raw file bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _compute_dhash(gray_image: np.ndarray, hash_size: int = 16) -> int:
    """Compute 256-bit difference hash (dHash) on the central 60% ROI of a grayscale image.

    Using the central ROI avoids false near-duplicate collisions caused by the
    shared circular black border present in all retinal fundus photographs.
    """
    h, w = gray_image.shape[:2]
    y1, y2 = int(h * 0.20), int(h * 0.80)
    x1, x2 = int(w * 0.20), int(w * 0.80)
    roi = gray_image[y1:y2, x1:x2] if (y2 > y1 + 4 and x2 > x1 + 4) else gray_image
    resized = cv2.resize(
        roi,
        (hash_size + 1, hash_size),
        interpolation=cv2.INTER_AREA,
    )
    diff = resized[:, 1:] > resized[:, :-1]
    value = 0
    for bit in diff.flatten():
        value = (value << 1) | int(bool(bit))
    return value


def _hamming_distance(a: int, b: int) -> int:
    """Return Hamming distance between two integer hashes."""
    return (a ^ b).bit_count()


def _extract_exif_metadata(pil_img: Image.Image) -> Dict[str, str]:
    """Extract readable EXIF tags if present."""
    exif_dict: Dict[str, str] = {}
    try:
        raw_exif = pil_img.getexif()
        if not raw_exif:
            return exif_dict
        for tag_id, value in raw_exif.items():
            tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
            exif_dict[str(tag_name)] = str(value)[:120]
    except Exception:
        return {}
    return exif_dict


def _to_uint8_gray(arr: np.ndarray) -> np.ndarray:
    """Convert an image array to 2D uint8 grayscale for hashing/statistics."""
    if arr.ndim == 2:
        gray = arr
    elif arr.ndim == 3 and arr.shape[2] == 1:
        gray = arr[:, :, 0]
    elif arr.ndim == 3 and arr.shape[2] >= 3:
        gray = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2GRAY)
    else:
        raise ValueError(f"Unsupported image shape: {arr.shape}")

    if gray.dtype == np.uint8:
        return gray
    max_val = float(np.max(gray)) if gray.size else 1.0
    if max_val <= 0:
        return np.zeros_like(gray, dtype=np.uint8)
    scaled = np.clip((gray.astype(np.float32) / max_val) * 255.0, 0, 255)
    return scaled.astype(np.uint8)


def _inspect_single_image(record: DiscoveredImage) -> Dict[str, Any]:
    """Inspect one image file without altering it."""
    path = Path(record.absolute_path)
    file_size = path.stat().st_size if path.exists() else 0

    base_info: Dict[str, Any] = {
        "image_id": record.image_id,
        "class_label": record.class_label,
        "filename": record.filename,
        "relative_path": record.relative_path,
        "absolute_path": record.absolute_path,
        "extension": record.extension,
        "file_size_bytes": int(file_size),
        "file_size_kb": round(file_size / 1024.0, 2),
        "readable": False,
        "corrupted": True,
        "corruption_reason": "",
        "pil_format": None,
        "pil_mode": None,
        "color_category": "unknown",
        "is_pseudo_grayscale": False,
        "width": None,
        "height": None,
        "aspect_ratio": None,
        "channels": None,
        "dtype": None,
        "mean_intensity": None,
        "std_intensity": None,
        "min_intensity": None,
        "max_intensity": None,
        "has_exif": False,
        "patient_tag_present": False,
        "patient_tag_value": None,
        "file_sha256": None,
        "pixel_sha256": None,
        "dhash_int": None,
        "dhash_hex": None,
    }

    if file_size == 0:
        base_info["corruption_reason"] = "zero_byte_file"
        return base_info

    base_info["file_sha256"] = _sha256_file(path)

    # 1. Verify integrity via Pillow (verify() must be called directly after open)
    pil_format: Optional[str] = None
    pil_mode: Optional[str] = None
    exif_data: Dict[str, str] = {}
    try:
        with Image.open(path) as img:
            pil_format = img.format
            pil_mode = img.mode
            img.verify()

        with Image.open(path) as img:
            exif_data = _extract_exif_metadata(img)
            img = ImageOps.exif_transpose(img)
            img.load()
            arr = np.asarray(img)
    except Exception as exc:
        base_info["pil_format"] = pil_format
        base_info["pil_mode"] = pil_mode
        base_info["corruption_reason"] = f"pil_error: {type(exc).__name__}: {exc}"
        return base_info

    # 2. Cross-verify readability via OpenCV (handles Unicode paths via np.fromfile)
    try:
        raw_bytes = np.fromfile(str(path), dtype=np.uint8)
        cv_img = cv2.imdecode(raw_bytes, cv2.IMREAD_UNCHANGED)
        if cv_img is None or cv_img.size == 0:
            base_info["pil_format"] = pil_format
            base_info["pil_mode"] = pil_mode
            base_info["corruption_reason"] = "opencv_decode_failed"
            return base_info
    except Exception as exc:
        base_info["corruption_reason"] = f"opencv_error: {type(exc).__name__}: {exc}"
        return base_info

    if arr.size == 0 or arr.ndim not in (2, 3):
        base_info["corruption_reason"] = f"invalid_array_shape_{arr.shape}"
        return base_info

    if not np.all(np.isfinite(arr)):
        base_info["corruption_reason"] = "non_finite_pixels"
        return base_info

    height, width = int(arr.shape[0]), int(arr.shape[1])
    channels = 1 if arr.ndim == 2 else int(arr.shape[2])

    is_pseudo_grayscale = False
    if channels == 1:
        color_category = "grayscale"
    elif channels >= 3:
        is_pseudo_grayscale = bool(
            np.array_equal(arr[:, :, 0], arr[:, :, 1])
            and np.array_equal(arr[:, :, 1], arr[:, :, 2])
        )
        color_category = "rgb" if channels == 3 else f"multichannel_{channels}"
    else:
        color_category = f"multichannel_{channels}"

    std_val = float(np.std(arr))
    corrupted = std_val == 0.0
    corruption_reason = "constant_blank_image" if corrupted else ""

    gray_u8 = _to_uint8_gray(arr)
    dhash_int = _compute_dhash(gray_u8)
    pixel_sha256 = hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()

    patient_hits = {
        k: v for k, v in exif_data.items() if k in PATIENT_EXIF_TAGS and v.strip()
    }

    base_info.update(
        {
            "readable": True,
            "corrupted": corrupted,
            "corruption_reason": corruption_reason,
            "pil_format": pil_format,
            "pil_mode": pil_mode,
            "color_category": color_category,
            "is_pseudo_grayscale": is_pseudo_grayscale,
            "width": width,
            "height": height,
            "aspect_ratio": round(width / height, 4) if height > 0 else None,
            "channels": channels,
            "dtype": str(arr.dtype),
            "mean_intensity": round(float(np.mean(arr)), 4),
            "std_intensity": round(std_val, 4),
            "min_intensity": float(np.min(arr)),
            "max_intensity": float(np.max(arr)),
            "has_exif": len(exif_data) > 0,
            "patient_tag_present": len(patient_hits) > 0,
            "patient_tag_value": json.dumps(patient_hits) if patient_hits else None,
            "pixel_sha256": pixel_sha256,
            "dhash_int": dhash_int,
            "dhash_hex": f"{dhash_int:016x}",
        }
    )
    return base_info


class _UnionFind:
    """Disjoint-set structure for clustering duplicate/near-duplicate images."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _analyze_duplicates(
    df: pd.DataFrame,
    near_dup_threshold: int,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Detect exact file duplicates, exact pixel duplicates, and dHash near-duplicates."""
    n = len(df)
    uf = _UnionFind(n)

    exact_file_groups: Dict[str, List[int]] = defaultdict(list)
    exact_pixel_groups: Dict[str, List[int]] = defaultdict(list)

    for idx, row in df.iterrows():
        if pd.notna(row["file_sha256"]):
            exact_file_groups[str(row["file_sha256"])].append(int(idx))
        if pd.notna(row["pixel_sha256"]):
            exact_pixel_groups[str(row["pixel_sha256"])].append(int(idx))

    exact_file_clusters = [g for g in exact_file_groups.values() if len(g) > 1]
    exact_pixel_clusters = [g for g in exact_pixel_groups.values() if len(g) > 1]

    for cluster in exact_file_clusters + exact_pixel_clusters:
        for other in cluster[1:]:
            uf.union(cluster[0], other)

    near_dup_pairs: List[Dict[str, Any]] = []
    valid_indices = [
        int(idx) for idx, val in enumerate(df["dhash_int"]) if pd.notna(val)
    ]
    for i_pos in range(len(valid_indices)):
        idx_a = valid_indices[i_pos]
        hash_a = int(df.loc[idx_a, "dhash_int"])
        for j_pos in range(i_pos + 1, len(valid_indices)):
            idx_b = valid_indices[j_pos]
            hash_b = int(df.loc[idx_b, "dhash_int"])
            dist = _hamming_distance(hash_a, hash_b)
            if dist <= near_dup_threshold:
                uf.union(idx_a, idx_b)
                # Record as near-duplicate pair if not already identical file bytes
                if df.loc[idx_a, "file_sha256"] != df.loc[idx_b, "file_sha256"]:
                    near_dup_pairs.append(
                        {
                            "image_a": df.loc[idx_a, "relative_path"],
                            "image_b": df.loc[idx_b, "relative_path"],
                            "dhash_hamming_distance": dist,
                            "exact_pixel_match": (
                                df.loc[idx_a, "pixel_sha256"]
                                == df.loc[idx_b, "pixel_sha256"]
                            ),
                        }
                    )

    # Assign deterministic group IDs
    root_to_gid: Dict[int, str] = {}
    group_ids: List[str] = []
    cluster_sizes: Counter[int] = Counter(uf.find(i) for i in range(n))
    for i in range(n):
        root = uf.find(i)
        if root not in root_to_gid:
            root_to_gid[root] = f"grp_{len(root_to_gid):04d}"
        group_ids.append(root_to_gid[root])

    df = df.copy()
    df["duplicate_group_id"] = group_ids
    df["duplicate_group_size"] = [cluster_sizes[uf.find(i)] for i in range(n)]

    exact_file_summary = [
        [str(df.loc[i, "relative_path"]) for i in cluster]
        for cluster in exact_file_clusters
    ]
    exact_pixel_summary = [
        [str(df.loc[i, "relative_path"]) for i in cluster]
        for cluster in exact_pixel_clusters
    ]

    summary = {
        "exact_file_duplicate_groups": exact_file_summary,
        "exact_file_duplicate_count": sum(len(c) - 1 for c in exact_file_clusters),
        "exact_pixel_duplicate_groups": exact_pixel_summary,
        "exact_pixel_duplicate_count": sum(len(c) - 1 for c in exact_pixel_clusters),
        "near_duplicate_threshold_hamming": near_dup_threshold,
        "near_duplicate_pairs": near_dup_pairs,
        "near_duplicate_pair_count": len(near_dup_pairs),
        "unique_group_count": len(root_to_gid),
    }
    return df, summary


def _assess_patient_identifiers(df: pd.DataFrame) -> Dict[str, Any]:
    """Assess whether authentic patient identifiers or grouping metadata exist."""
    exif_count = int(df["has_exif"].sum()) if len(df) else 0
    patient_tag_count = int(df["patient_tag_present"].sum()) if len(df) else 0

    # Inspect filename pattern (e.g., 01_dr.JPG, 01_g.jpg, 01_h.jpg)
    numeric_prefix_matches = sum(
        bool(re.match(r"^\d+_[A-Za-z]+", str(name))) for name in df["filename"]
    )
    return {
        "patient_identifiers_available": patient_tag_count > 0,
        "exif_metadata_present_count": exif_count,
        "exif_patient_tag_count": patient_tag_count,
        "filename_numeric_prefix_count": numeric_prefix_matches,
        "grouping_notes": (
            "No patient ID tags were found in EXIF/image headers. "
            "Filenames follow a per-class sequential numbering pattern "
            "(e.g., 01_dr.JPG, 01_g.jpg, 01_h.jpg), which represents per-class "
            "image indices rather than verified cross-class patient identifiers. "
            "Duplicate/near-duplicate clustering is therefore used for leakage-safe grouping."
            if patient_tag_count == 0
            else f"Found patient-related EXIF tags in {patient_tag_count} images."
        ),
    }


def _assess_dataset_sufficiency(
    total_images: int,
    valid_images: int,
    unique_groups: int,
    class_counts: Dict[str, int],
    min_recommended: int,
) -> Dict[str, Any]:
    """Provide an honest scientific sufficiency assessment without fabricating results."""
    min_class_count = min(class_counts.values()) if class_counts else 0
    if valid_images == 0:
        verdict = "insufficient_no_valid_images"
        explanation = "No valid readable images were found."
    elif valid_images < min_recommended:
        verdict = "limited_small_sample_size"
        explanation = (
            f"The dataset contains {valid_images} valid images "
            f"({unique_groups} unique non-duplicate groups; smallest class has "
            f"{min_class_count} images), which is below the recommended minimum of "
            f"{min_recommended} images for training a CNN from scratch. "
            "A single train/val/test split leaves very small validation and test sets "
            "(high variance). Recommended mitigations for Step 2+: "
            "(1) use stratified group k-fold cross-validation, "
            "(2) evaluate lightweight pretrained backbones or patch-level/feature-based "
            "baselines (e.g., XGBoost + handcrafted/CNN features), and "
            "(3) apply conservative train-only augmentation if needed."
        )
    else:
        verdict = "sufficient_with_validation_controls"
        explanation = (
            f"The dataset contains {valid_images} valid images across "
            f"{len(class_counts)} classes ({unique_groups} unique groups), "
            "supporting train/validation/test evaluation alongside k-fold CV."
        )

    return {
        "verdict": verdict,
        "sufficient_for_cnn_from_scratch": valid_images >= min_recommended,
        "valid_images": valid_images,
        "total_images": total_images,
        "unique_groups": unique_groups,
        "min_recommended_images": min_recommended,
        "explanation": explanation,
    }


def inspect_dataset(
    images: List[DiscoveredImage],
    dataset_root: Path,
    output_dir: Path,
    metadata_dir: Path,
    near_dup_threshold: int = 6,
    min_recommended_images: int = 100,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run full dataset inspection and save CSV, JSON, and log artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    rows = [_inspect_single_image(rec) for rec in images]
    df = pd.DataFrame(rows)

    df, dup_summary = _analyze_duplicates(df, near_dup_threshold=near_dup_threshold)

    valid_df = df[df["readable"] & ~df["corrupted"]].copy()
    unreadable_df = df[~df["readable"]]
    corrupted_df = df[df["readable"] & df["corrupted"]]

    class_counts = {
        str(k): int(v) for k, v in df["class_label"].value_counts().sort_index().items()
    }
    ext_counts = {
        str(k): int(v) for k, v in df["extension"].value_counts().sort_index().items()
    }
    pil_format_counts = {
        str(k): int(v)
        for k, v in df["pil_format"].fillna("unreadable").value_counts().items()
    }
    color_counts = {
        str(k): int(v) for k, v in df["color_category"].value_counts().items()
    }
    pseudo_gray_count = int(df["is_pseudo_grayscale"].sum()) if len(df) else 0

    dim_strings = [
        f"{int(r.width)}x{int(r.height)}"
        for r in valid_df.itertuples()
        if pd.notna(r.width) and pd.notna(r.height)
    ]
    unique_dimensions = dict(Counter(dim_strings).most_common())

    dim_stats = {}
    size_stats = {}
    if len(valid_df) > 0:
        dim_stats = {
            "width_min": int(valid_df["width"].min()),
            "width_max": int(valid_df["width"].max()),
            "width_mean": round(float(valid_df["width"].mean()), 2),
            "height_min": int(valid_df["height"].min()),
            "height_max": int(valid_df["height"].max()),
            "height_mean": round(float(valid_df["height"].mean()), 2),
            "unique_dimensions": unique_dimensions,
        }
    if len(df) > 0:
        size_stats = {
            "total_bytes": int(df["file_size_bytes"].sum()),
            "total_mb": round(float(df["file_size_bytes"].sum()) / (1024.0 * 1024.0), 3),
            "min_kb": round(float(df["file_size_kb"].min()), 2),
            "max_kb": round(float(df["file_size_kb"].max()), 2),
            "mean_kb": round(float(df["file_size_kb"].mean()), 2),
            "median_kb": round(float(df["file_size_kb"].median()), 2),
        }

    patient_info = _assess_patient_identifiers(df)
    sufficiency = _assess_dataset_sufficiency(
        total_images=len(df),
        valid_images=len(valid_df),
        unique_groups=dup_summary["unique_group_count"],
        class_counts=class_counts,
        min_recommended=min_recommended_images,
    )

    report: Dict[str, Any] = {
        "dataset_root": str(dataset_root),
        "total_images": int(len(df)),
        "valid_images": int(len(valid_df)),
        "class_distribution": class_counts,
        "image_formats": {
            "by_extension": ext_counts,
            "by_pil_format": pil_format_counts,
        },
        "image_dimensions": dim_stats,
        "color_distribution": {
            "by_category": color_counts,
            "pseudo_grayscale_rgb_count": pseudo_gray_count,
        },
        "file_sizes": size_stats,
        "unreadable_images": {
            "count": int(len(unreadable_df)),
            "files": unreadable_df["relative_path"].tolist(),
            "reasons": unreadable_df["corruption_reason"].tolist(),
        },
        "corrupted_images": {
            "count": int(len(corrupted_df)),
            "files": corrupted_df["relative_path"].tolist(),
            "reasons": corrupted_df["corruption_reason"].tolist(),
        },
        "duplicates": dup_summary,
        "patient_and_grouping_info": patient_info,
        "sufficiency_assessment": sufficiency,
    }

    # Drop integer dhash column from CSV to avoid scientific-notation/precision loss (keep dhash_hex)
    csv_df = df.drop(columns=["dhash_int"], errors="ignore")
    report_csv_path = output_dir / "dataset_report.csv"
    report_json_path = output_dir / "dataset_report.json"
    log_path = output_dir / "dataset_inspection_log.txt"

    csv_df.to_csv(report_csv_path, index=False, encoding="utf-8")
    csv_df.to_csv(metadata_dir / "dataset_report.csv", index=False, encoding="utf-8")

    with report_json_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    with (metadata_dir / "dataset_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    log_lines = [
        "=== MEDICAL IMAGE DATASET INSPECTION LOG ===",
        f"Dataset root: {dataset_root}",
        f"Total images discovered: {report['total_images']}",
        f"Valid readable images: {report['valid_images']}",
        f"Class distribution: {json.dumps(class_counts)}",
        f"Image extensions: {json.dumps(ext_counts)}",
        f"PIL formats: {json.dumps(pil_format_counts)}",
        f"Dimensions summary: {json.dumps(dim_stats)}",
        f"Color distribution: {json.dumps(report['color_distribution'])}",
        f"File sizes: {json.dumps(size_stats)}",
        f"Unreadable images ({report['unreadable_images']['count']}): {report['unreadable_images']['files']}",
        f"Corrupted images ({report['corrupted_images']['count']}): {report['corrupted_images']['files']}",
        f"Exact file duplicates: {dup_summary['exact_file_duplicate_count']}",
        f"Exact pixel duplicates: {dup_summary['exact_pixel_duplicate_count']}",
        f"Near-duplicate pairs (dHash <= {near_dup_threshold}): {dup_summary['near_duplicate_pair_count']}",
        f"Near-duplicate details: {json.dumps(dup_summary['near_duplicate_pairs'])}",
        f"Unique leakage-safe groups: {dup_summary['unique_group_count']}",
        f"Patient/grouping info: {patient_info['grouping_notes']}",
        f"Sufficiency verdict: {sufficiency['verdict']}",
        f"Sufficiency explanation: {sufficiency['explanation']}",
    ]
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    return df, report
