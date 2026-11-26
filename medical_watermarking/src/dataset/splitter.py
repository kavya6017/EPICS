"""Leakage-free train/validation/test splitting and cross-validation fold generation."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold


def _assign_group_stratified_splits(
    df: pd.DataFrame,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> pd.DataFrame:
    """Assign leakage-free train/val/test splits keeping duplicate/patient groups intact."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-4):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    rng = np.random.default_rng(seed)
    df = df.copy()

    # Build group-level table (each group gets its majority class label for stratification)
    group_records: List[Dict[str, Any]] = []
    for gid, grp_df in df.groupby("duplicate_group_id", sort=True):
        majority_label = str(grp_df["class_label"].mode().iloc[0])
        group_records.append(
            {
                "group_id": gid,
                "class_label": majority_label,
                "size": len(grp_df),
            }
        )
    groups_df = pd.DataFrame(group_records)

    group_to_split: Dict[str, str] = {}
    for _, cls_df in groups_df.groupby("class_label", sort=True):
        gids = cls_df["group_id"].tolist()
        perm = rng.permutation(len(gids))
        shuffled = [gids[i] for i in perm]
        n = len(shuffled)

        n_test = max(1, int(round(n * test_ratio))) if n >= 3 else 0
        n_val = max(1, int(round(n * val_ratio))) if n - n_test >= 2 else 0
        n_train = n - n_test - n_val

        for g in shuffled[:n_train]:
            group_to_split[g] = "train"
        for g in shuffled[n_train : n_train + n_val]:
            group_to_split[g] = "val"
        for g in shuffled[n_train + n_val :]:
            group_to_split[g] = "test"

    df["split"] = df["duplicate_group_id"].map(group_to_split)
    df["augmentation_allowed"] = df["split"] == "train"
    return df


def _assign_cv_folds(
    df: pd.DataFrame,
    n_folds: int,
    seed: int,
) -> pd.DataFrame:
    """Assign StratifiedGroupKFold (or fallback StratifiedKFold) folds."""
    df = df.copy()
    groups = df["duplicate_group_id"].astype(str).to_numpy()
    labels = df["class_label"].astype(str).to_numpy()

    unique_groups = len(set(groups))
    effective_folds = min(n_folds, unique_groups)
    if effective_folds < 2:
        df["cv_fold"] = 0
        return df

    if len(set(labels)) > 1:
        splitter = StratifiedGroupKFold(
            n_splits=effective_folds,
            shuffle=True,
            random_state=seed,
        )
        fold_assignments = np.zeros(len(df), dtype=int)
        for fold_idx, (_, val_idx) in enumerate(splitter.split(df, labels, groups)):
            fold_assignments[val_idx] = fold_idx
        df["cv_fold"] = fold_assignments
    else:
        splitter = StratifiedKFold(
            n_splits=effective_folds,
            shuffle=True,
            random_state=seed,
        )
        fold_assignments = np.zeros(len(df), dtype=int)
        for fold_idx, (_, val_idx) in enumerate(splitter.split(df, labels)):
            fold_assignments[val_idx] = fold_idx
        df["cv_fold"] = fold_assignments

    return df


def _verify_no_group_leakage(split_df: pd.DataFrame) -> Dict[str, Any]:
    """Assert zero group overlap across train/val/test and across CV folds."""
    split_groups: Dict[str, set] = {}
    for split_name, grp in split_df.groupby("split"):
        split_groups[str(split_name)] = set(grp["duplicate_group_id"].astype(str))

    splits = list(split_groups.keys())
    overlaps: List[str] = []
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            inter = split_groups[splits[i]] & split_groups[splits[j]]
            if inter:
                overlaps.append(f"{splits[i]}<->{splits[j]}: {sorted(inter)}")

    if overlaps:
        raise AssertionError(f"Group leakage detected across splits: {overlaps}")

    # Verify each group appears in exactly one CV fold
    fold_per_group = split_df.groupby("duplicate_group_id")["cv_fold"].nunique()
    leaking_cv_groups = fold_per_group[fold_per_group > 1].index.tolist()
    if leaking_cv_groups:
        raise AssertionError(f"Group leakage across CV folds: {leaking_cv_groups}")

    # Verify augmentation flag is strictly False for val and test
    non_train = split_df[split_df["split"] != "train"]
    if bool(non_train["augmentation_allowed"].any()):
        raise AssertionError("Augmentation flag leaked onto validation/test images.")

    return {
        "holdout_group_overlaps": 0,
        "cv_group_overlaps": 0,
        "non_train_augmentation_allowed": False,
        "leakage_checks_passed": True,
    }


def create_data_splits(
    manifest_df: pd.DataFrame,
    splits_dir: Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    n_folds: int = 5,
    seed: int = 42,
    patient_identifiers_available: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Create reproducible holdout splits and CV folds with strict leakage prevention."""
    splits_dir.mkdir(parents=True, exist_ok=True)

    split_df = _assign_group_stratified_splits(
        manifest_df,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )
    split_df = _assign_cv_folds(split_df, n_folds=n_folds, seed=seed)
    leakage_audit = _verify_no_group_leakage(split_df)

    holdout_path = splits_dir / "train_val_test_split.csv"
    cv_path = splits_dir / "cv_folds.csv"
    summary_path = splits_dir / "split_summary.json"

    holdout_cols = [
        "image_id",
        "class_label",
        "duplicate_group_id",
        "split",
        "augmentation_allowed",
        "original_path",
        "processed_path",
    ]
    cv_cols = [
        "image_id",
        "class_label",
        "duplicate_group_id",
        "cv_fold",
        "original_path",
        "processed_path",
    ]

    split_df[holdout_cols].to_csv(holdout_path, index=False, encoding="utf-8")
    split_df[cv_cols].to_csv(cv_path, index=False, encoding="utf-8")

    split_counts = {
        str(k): int(v) for k, v in split_df["split"].value_counts().items()
    }
    split_class_matrix = {
        str(split_name): {
            str(cls): int(cnt)
            for cls, cnt in grp["class_label"].value_counts().sort_index().items()
        }
        for split_name, grp in split_df.groupby("split")
    }
    fold_counts = {
        int(k): int(v)
        for k, v in split_df["cv_fold"].value_counts().sort_index().items()
    }

    n_total = len(split_df)
    small_dataset_warning = n_total < 100
    cv_recommendation = (
        f"Because the dataset has {n_total} images, a conventional single holdout split "
        f"produces tiny validation ({split_counts.get('val', 0)} images) and test "
        f"({split_counts.get('test', 0)} images) sets, leading to high metric variance "
        "and unstable early stopping. Recommended strategy: use "
        f"{len(fold_counts)}-fold StratifiedGroupKFold cross-validation for model "
        "selection and hyperparameter tuning, keeping the held-out test set untouched "
        "for final reporting (or nested/repeated StratifiedGroupKFold for overall evaluation)."
    )

    summary: Dict[str, Any] = {
        "total_images": n_total,
        "unique_groups": int(split_df["duplicate_group_id"].nunique()),
        "random_seed": seed,
        "patient_identifiers_available": patient_identifiers_available,
        "holdout_ratios_requested": {
            "train": train_ratio,
            "val": val_ratio,
            "test": test_ratio,
        },
        "holdout_counts": split_counts,
        "holdout_class_distribution": split_class_matrix,
        "cv_n_folds": len(fold_counts),
        "cv_fold_counts": fold_counts,
        "leakage_audit": leakage_audit,
        "small_dataset_limitations": small_dataset_warning,
        "cross_validation_recommendation": cv_recommendation,
    }

    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    return split_df, summary
