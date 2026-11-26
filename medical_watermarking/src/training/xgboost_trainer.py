"""Cross-validated training and evaluation for the standalone XGBoost baseline."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import StandardScaler

from src.models.xgboost_regressor import (
    extract_handcrafted_features,
    save_xgboost_bundle,
)
from src.preprocessing.pipeline import load_medical_image
from src.utils.reproducibility import (
    compute_regression_metrics,
    merge_labels_and_folds,
    set_global_seed,
)


@dataclass(frozen=True)
class XGBoostTrainingConfig:
    """Hyperparameters for regularized small-dataset XGBoost regression."""

    alpha_min: float = 0.03
    alpha_max: float = 0.10
    n_estimators: int = 120
    max_depth: int = 3
    learning_rate: float = 0.05
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    min_child_weight: int = 2
    reg_alpha: float = 0.05
    reg_lambda: float = 1.0
    random_state: int = 42


def extract_dataset_features(merged_df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Extract handcrafted image features once for all rows in merged_df."""
    rows: List[Dict[str, Any]] = []
    feature_names: List[str] = []

    for row in merged_df.itertuples():
        img = load_medical_image(row.processed_path)
        feats = extract_handcrafted_features(img)
        if not feature_names:
            feature_names = list(feats.keys())
        entry: Dict[str, Any] = {
            "image_id": row.image_id,
            "class_label": row.class_label,
            "cv_fold": int(row.cv_fold),
            "alpha": float(row.alpha),
        }
        entry.update(feats)
        rows.append(entry)

    return pd.DataFrame(rows), feature_names


def train_xgboost_cv(
    labels_df: pd.DataFrame,
    folds_df: pd.DataFrame,
    checkpoints_dir: Path,
    experiments_dir: Path,
    metrics_dir: Path,
    config: XGBoostTrainingConfig,
) -> Dict[str, Any]:
    """Train and evaluate XGBoostRegressor using identical 5-fold CV splits."""
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    experiments_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    set_global_seed(config.random_state)
    merged_df = merge_labels_and_folds(labels_df, folds_df)
    features_df, feature_names = extract_dataset_features(merged_df)
    features_df.to_csv(experiments_dir / "xgboost_features.csv", index=False)

    folds = sorted(int(f) for f in merged_df["cv_fold"].unique())
    fold_summary_rows: List[Dict[str, Any]] = []
    oof_rows: List[Dict[str, Any]] = []
    importances_matrix: List[np.ndarray] = []

    best_fold = -1
    best_fold_mae = float("inf")
    best_fold_model_path: Path | None = None
    best_fold_meta_path: Path | None = None

    for fold in folds:
        train_mask = merged_df["cv_fold"] != fold
        val_mask = merged_df["cv_fold"] == fold

        train_meta = merged_df[train_mask].reset_index(drop=True)
        val_meta = merged_df[val_mask].reset_index(drop=True)

        # Strict group leakage check
        if not set(train_meta["duplicate_group_id"]).isdisjoint(
            set(val_meta["duplicate_group_id"])
        ):
            raise RuntimeError(f"Group leakage detected in XGBoost fold {fold}!")

        X_train = features_df.loc[train_mask, feature_names].to_numpy(dtype=np.float64)
        y_train = features_df.loc[train_mask, "alpha"].to_numpy(dtype=np.float64)
        X_val = features_df.loc[val_mask, feature_names].to_numpy(dtype=np.float64)
        y_val = features_df.loc[val_mask, "alpha"].to_numpy(dtype=np.float64)

        # Fit scaler strictly on training fold to prevent leakage
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)

        model = xgb.XGBRegressor(
            n_estimators=config.n_estimators,
            max_depth=config.max_depth,
            learning_rate=config.learning_rate,
            subsample=config.subsample,
            colsample_bytree=config.colsample_bytree,
            min_child_weight=config.min_child_weight,
            reg_alpha=config.reg_alpha,
            reg_lambda=config.reg_lambda,
            random_state=config.random_state + fold,
            objective="reg:squarederror",
            n_jobs=1,
        )
        model.fit(X_train_scaled, y_train)

        t0 = time.perf_counter()
        raw_preds = model.predict(X_val_scaled)
        pred_sec = time.perf_counter() - t0
        preds = np.clip(raw_preds, config.alpha_min, config.alpha_max)

        fold_metrics = compute_regression_metrics(y_val, preds)
        importances_matrix.append(model.feature_importances_)

        m_path = checkpoints_dir / f"xgboost_fold_{fold}.json"
        j_path = checkpoints_dir / f"xgboost_fold_{fold}_meta.json"
        save_xgboost_bundle(
            model=model,
            scaler=scaler,
            feature_names=feature_names,
            model_path=m_path,
            meta_path=j_path,
            alpha_min=config.alpha_min,
            alpha_max=config.alpha_max,
            metadata={"fold": fold, "training_config": asdict(config)},
        )

        fold_summary_rows.append(
            {
                "fold": fold,
                "n_train": int(len(train_meta)),
                "n_val": int(len(val_meta)),
                "mae": fold_metrics["mae"],
                "rmse": fold_metrics["rmse"],
                "r2": fold_metrics["r2"],
                "r2_meaningful": fold_metrics["r2_meaningful"],
                "mean_bias": fold_metrics["mean_bias"],
                "inference_time_ms_per_image": round(
                    (pred_sec / max(len(val_meta), 1)) * 1000.0, 4
                ),
                "model_path": str(m_path),
            }
        )

        for row, yt, yp in zip(val_meta.itertuples(), y_val, preds):
            oof_rows.append(
                {
                    "image_id": row.image_id,
                    "class_label": str(row.class_label),
                    "cv_fold": fold,
                    "processed_path": str(row.processed_path),
                    "actual_alpha": round(float(yt), 6),
                    "predicted_alpha": round(float(yp), 6),
                    "residual": round(float(yt - yp), 6),
                    "abs_error": round(float(abs(yt - yp)), 6),
                }
            )

        if float(fold_metrics["mae"]) < best_fold_mae:
            best_fold_mae = float(fold_metrics["mae"])
            best_fold = fold
            best_fold_model_path = m_path
            best_fold_meta_path = j_path

    # Save canonical deployment checkpoint from best CV fold
    canonical_model_path = checkpoints_dir / "xgboost_best.json"
    canonical_meta_path = checkpoints_dir / "xgboost_best_meta.json"
    if best_fold_model_path is not None and best_fold_meta_path is not None:
        from src.models.xgboost_regressor import load_xgboost_bundle

        bundle = load_xgboost_bundle(best_fold_model_path, best_fold_meta_path)
        # Reconstruct StandardScaler params cleanly
        scaler_best = StandardScaler()
        scaler_best.mean_ = bundle.scaler_mean
        scaler_best.scale_ = bundle.scaler_scale
        save_xgboost_bundle(
            model=bundle.model,
            scaler=scaler_best,
            feature_names=bundle.feature_names,
            model_path=canonical_model_path,
            meta_path=canonical_meta_path,
            alpha_min=config.alpha_min,
            alpha_max=config.alpha_max,
            metadata={
                "selected_from_fold": best_fold,
                "selection_criterion": "lowest_cv_fold_mae",
                "training_config": asdict(config),
            },
        )

    fold_df = pd.DataFrame(fold_summary_rows)
    oof_df = pd.DataFrame(oof_rows).sort_values("image_id").reset_index(drop=True)

    mean_imp = np.mean(np.vstack(importances_matrix), axis=0)
    std_imp = np.std(np.vstack(importances_matrix), axis=0)
    imp_df = (
        pd.DataFrame(
            {
                "feature": feature_names,
                "mean_importance": np.round(mean_imp, 6),
                "std_importance": np.round(std_imp, 6),
            }
        )
        .sort_values("mean_importance", ascending=False)
        .reset_index(drop=True)
    )

    fold_df.to_csv(experiments_dir / "xgboost_fold_metrics.csv", index=False)
    oof_df.to_csv(experiments_dir / "xgboost_oof_predictions.csv", index=False)
    imp_df.to_csv(experiments_dir / "xgboost_feature_importance.csv", index=False)

    oof_metrics = compute_regression_metrics(
        oof_df["actual_alpha"].to_numpy(),
        oof_df["predicted_alpha"].to_numpy(),
    )

    # Measure total end-to-end single-image prediction time (feature extraction + tree predict)
    from src.models.xgboost_regressor import load_xgboost_bundle

    deploy_bundle = load_xgboost_bundle(canonical_model_path, canonical_meta_path)
    sample_img = load_medical_image(merged_df.iloc[0]["processed_path"])
    t_e2e_start = time.perf_counter()
    for _ in range(10):
        deploy_bundle.predict_image(sample_img)
    e2e_ms = ((time.perf_counter() - t_e2e_start) / 10.0) * 1000.0

    model_size_bytes = 0
    if canonical_model_path.exists():
        model_size_bytes += canonical_model_path.stat().st_size
    if canonical_meta_path.exists():
        model_size_bytes += canonical_meta_path.stat().st_size
    model_size_mb = model_size_bytes / (1024.0 * 1024.0)

    eval_summary = {
        "model": "XGBoost Regressor (5-fold StratifiedGroupKFold OOF)",
        "n_features": len(feature_names),
        "oof_metrics": oof_metrics,
        "fold_mae_mean": round(float(fold_df["mae"].mean()), 6),
        "fold_mae_std": round(float(fold_df["mae"].std()), 6),
        "fold_rmse_mean": round(float(fold_df["rmse"].mean()), 6),
        "fold_rmse_std": round(float(fold_df["rmse"].std()), 6),
        "predict_only_time_ms": round(
            float(fold_df["inference_time_ms_per_image"].mean()), 4
        ),
        "end_to_end_inference_time_ms": round(float(e2e_ms), 4),
        "model_size_mb": round(float(model_size_mb), 6),
        "best_fold": best_fold,
        "canonical_model_path": str(canonical_model_path),
        "top_5_features": imp_df.head(5).to_dict(orient="records"),
    }
    with (metrics_dir / "xgboost_evaluation.json").open("w", encoding="utf-8") as handle:
        json.dump(eval_summary, handle, indent=2)

    return eval_summary
