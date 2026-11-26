"""Cross-validated training pipeline for ResNet18 continuous alpha regression."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.models.resnet18_regressor import (
    ResNet18AlphaRegressor,
    save_resnet18_checkpoint,
)
from src.utils.reproducibility import (
    compute_regression_metrics,
    merge_labels_and_folds,
    set_global_seed,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class ResNetTrainingConfig:
    """Hyperparameters for small-dataset 5-fold CV ResNet18 regression training."""

    alpha_min: float = 0.03
    alpha_max: float = 0.10
    in_channels: int = 3
    input_size: Tuple[int, int] = (224, 224)
    pretrained: bool = True
    allow_download: bool = False
    dropout: float = 0.40
    hidden_dim: int = 128
    freeze_epochs: int = 8
    total_epochs: int = 40
    batch_size: int = 8
    head_lr: float = 1e-3
    finetune_backbone_lr: float = 5e-5
    finetune_head_lr: float = 3e-4
    weight_decay: float = 1e-2
    loss: str = "smooth_l1"
    smooth_l1_beta: float = 0.01
    early_stopping_patience: int = 10
    lr_scheduler_patience: int = 4
    lr_scheduler_factor: float = 0.5
    seed: int = 42


def build_resnet_transforms(
    input_size: Tuple[int, int] = (224, 224),
    in_channels: int = 3,
    split: str = "val",
    augment: bool = False,
) -> transforms.Compose:
    """Build deterministic evaluation or train-only augmented transforms.

    Raises ValueError if augmentation is requested for validation or test splits.
    """
    norm_split = split.strip().lower()
    if norm_split not in {"train", "val", "test"}:
        raise ValueError(f"Invalid split '{split}'. Expected 'train', 'val', or 'test'.")
    if augment and norm_split in {"val", "test"}:
        raise ValueError(
            f"Data augmentation is strictly prohibited on '{norm_split}' data."
        )

    ops: List[Any] = [transforms.Resize(tuple(input_size))]
    if augment:
        ops.extend(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(brightness=0.05, contrast=0.05),
            ]
        )

    ops.append(transforms.ToTensor())
    if in_channels == 3:
        ops.append(transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
    else:
        ops.append(transforms.Normalize(mean=(0.5,), std=(0.25,)))

    return transforms.Compose(ops)


class MedicalAlphaDataset(Dataset):
    """PyTorch dataset mapping preprocessed medical images to continuous alpha labels."""

    def __init__(
        self,
        df: pd.DataFrame,
        transform: transforms.Compose,
        in_channels: int = 3,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.in_channels = int(in_channels)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        row = self.df.iloc[idx]
        mode = "RGB" if self.in_channels == 3 else "L"
        with Image.open(row["processed_path"]) as img:
            img_conv = img.convert(mode)
            tensor = self.transform(img_conv)
        target = torch.tensor(float(row["alpha"]), dtype=torch.float32)
        return tensor, target, str(row["image_id"])


def preprocess_for_resnet_tensor(
    image_uint8: np.ndarray,
    input_size: Tuple[int, int] = (224, 224),
    in_channels: int = 3,
) -> torch.Tensor:
    """Convert an in-memory uint8 preprocessed image into a (1, C, H, W) tensor."""
    pil_img = Image.fromarray(image_uint8.astype(np.uint8))
    mode = "RGB" if in_channels == 3 else "L"
    pil_img = pil_img.convert(mode)
    tfm = build_resnet_transforms(
        input_size=input_size,
        in_channels=in_channels,
        split="test",
        augment=False,
    )
    return tfm(pil_img).unsqueeze(0)


def _create_loss_fn(cfg: ResNetTrainingConfig) -> nn.Module:
    if cfg.loss == "smooth_l1":
        return nn.SmoothL1Loss(beta=float(cfg.smooth_l1_beta))
    if cfg.loss == "mse":
        return nn.MSELoss()
    raise ValueError(f"Unsupported loss '{cfg.loss}'. Expected 'smooth_l1' or 'mse'.")


def _evaluate_loader(
    model: ResNet18AlphaRegressor,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
) -> Tuple[float, List[str], np.ndarray, np.ndarray]:
    """Run deterministic inference on a DataLoader without gradient tracking."""
    model.eval()
    total_loss = 0.0
    total_count = 0
    image_ids: List[str] = []
    y_true_all: List[float] = []
    y_pred_all: List[float] = []

    with torch.no_grad():
        for inputs, targets, ids in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            preds = model(inputs)
            loss = loss_fn(preds, targets)
            bs = targets.size(0)
            total_loss += float(loss.item()) * bs
            total_count += bs
            image_ids.extend(ids)
            y_true_all.extend(targets.cpu().numpy().tolist())
            y_pred_all.extend(preds.cpu().numpy().tolist())

    avg_loss = total_loss / max(total_count, 1)
    return (
        avg_loss,
        image_ids,
        np.asarray(y_true_all, dtype=np.float64),
        np.asarray(y_pred_all, dtype=np.float64),
    )


def train_resnet18_cv(
    labels_df: pd.DataFrame,
    folds_df: pd.DataFrame,
    checkpoints_dir: Path,
    experiments_dir: Path,
    metrics_dir: Path,
    config: ResNetTrainingConfig,
) -> Dict[str, Any]:
    """Train and evaluate ResNet18 regression using 5-fold StratifiedGroupKFold CV."""
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    experiments_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    merged_df = merge_labels_and_folds(labels_df, folds_df)
    folds = sorted(int(f) for f in merged_df["cv_fold"].unique())

    loss_fn = _create_loss_fn(config)
    history_rows: List[Dict[str, Any]] = []
    fold_summary_rows: List[Dict[str, Any]] = []
    oof_rows: List[Dict[str, Any]] = []

    best_overall_val_loss = float("inf")
    best_overall_fold = -1
    best_overall_ckpt_path: Optional[Path] = None
    model_init_note = ""

    for fold in folds:
        set_global_seed(config.seed + fold)

        train_df = merged_df[merged_df["cv_fold"] != fold].reset_index(drop=True)
        val_df = merged_df[merged_df["cv_fold"] == fold].reset_index(drop=True)

        # Strict group leakage assertion
        train_groups = set(train_df["duplicate_group_id"].astype(str))
        val_groups = set(val_df["duplicate_group_id"].astype(str))
        if not train_groups.isdisjoint(val_groups):
            raise RuntimeError(f"Group leakage detected in fold {fold}!")

        train_tfm = build_resnet_transforms(
            input_size=config.input_size,
            in_channels=config.in_channels,
            split="train",
            augment=True,
        )
        val_tfm = build_resnet_transforms(
            input_size=config.input_size,
            in_channels=config.in_channels,
            split="val",
            augment=False,
        )

        train_ds = MedicalAlphaDataset(train_df, train_tfm, in_channels=config.in_channels)
        val_ds = MedicalAlphaDataset(val_df, val_tfm, in_channels=config.in_channels)

        generator = torch.Generator()
        generator.manual_seed(config.seed + fold)
        train_loader = DataLoader(
            train_ds,
            batch_size=config.batch_size,
            shuffle=True,
            generator=generator,
            num_workers=0,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=0,
        )

        model = ResNet18AlphaRegressor(
            in_channels=config.in_channels,
            alpha_min=config.alpha_min,
            alpha_max=config.alpha_max,
            hidden_dim=config.hidden_dim,
            dropout=config.dropout,
            pretrained=config.pretrained,
            allow_download=config.allow_download,
        ).to(device)
        model_init_note = model.initialization_note

        # Stage 1: freeze pretrained backbone, warm up regression head
        model.freeze_backbone()
        optimizer = torch.optim.AdamW(
            model.regression_head.parameters(),
            lr=config.head_lr,
            weight_decay=config.weight_decay,
        )
        scheduler = None

        best_fold_val_loss = float("inf")
        best_fold_epoch = 0
        epochs_without_improve = 0
        fold_ckpt_path = checkpoints_dir / f"resnet18_fold_{fold}_best.pt"

        for epoch in range(1, config.total_epochs + 1):
            # Transition from frozen warmup to differential fine-tuning
            if epoch == config.freeze_epochs + 1:
                model.unfreeze_backbone(unfreeze_all=True)
                optimizer = torch.optim.AdamW(
                    [
                        {
                            "params": model.backbone.parameters(),
                            "lr": config.finetune_backbone_lr,
                        },
                        {
                            "params": model.regression_head.parameters(),
                            "lr": config.finetune_head_lr,
                        },
                    ],
                    weight_decay=config.weight_decay,
                )
                scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer,
                    mode="min",
                    factor=config.lr_scheduler_factor,
                    patience=config.lr_scheduler_patience,
                )

            phase = "warmup_frozen" if epoch <= config.freeze_epochs else "finetune_unfrozen"
            model.train()
            train_loss_sum = 0.0
            train_count = 0

            for inputs, targets, _ in train_loader:
                inputs = inputs.to(device)
                targets = targets.to(device)
                optimizer.zero_grad()
                preds = model(inputs)
                loss = loss_fn(preds, targets)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()

                bs = targets.size(0)
                train_loss_sum += float(loss.item()) * bs
                train_count += bs

            train_loss = train_loss_sum / max(train_count, 1)
            val_loss, _, val_true, val_pred = _evaluate_loader(
                model, val_loader, loss_fn, device
            )
            val_stats = compute_regression_metrics(val_true, val_pred)

            if scheduler is not None:
                scheduler.step(val_loss)

            current_lr = float(optimizer.param_groups[-1]["lr"])
            history_rows.append(
                {
                    "fold": fold,
                    "epoch": epoch,
                    "phase": phase,
                    "train_loss": round(train_loss, 8),
                    "val_loss": round(val_loss, 8),
                    "val_mae": val_stats["mae"],
                    "val_rmse": val_stats["rmse"],
                    "learning_rate": current_lr,
                }
            )

            # Checkpoint best model for this fold
            if val_loss < best_fold_val_loss - 1e-7:
                best_fold_val_loss = val_loss
                best_fold_epoch = epoch
                epochs_without_improve = 0
                save_resnet18_checkpoint(
                    model,
                    fold_ckpt_path,
                    metadata={
                        "fold": fold,
                        "best_epoch": epoch,
                        "best_val_loss": round(val_loss, 8),
                        "val_mae": val_stats["mae"],
                        "val_rmse": val_stats["rmse"],
                        "input_size": list(config.input_size),
                        "training_config": asdict(config),
                    },
                )
            elif epoch > config.freeze_epochs:
                epochs_without_improve += 1

            if (
                epoch > config.freeze_epochs
                and epochs_without_improve >= config.early_stopping_patience
            ):
                break

        # Reload best fold checkpoint for out-of-fold evaluation & latency measurement
        from src.models.resnet18_regressor import load_resnet18_checkpoint

        best_model, _ = load_resnet18_checkpoint(fold_ckpt_path, device=device)
        t0 = time.perf_counter()
        best_val_loss, val_ids, oof_true, oof_pred = _evaluate_loader(
            best_model, val_loader, loss_fn, device
        )
        fold_infer_sec = time.perf_counter() - t0
        fold_metrics = compute_regression_metrics(oof_true, oof_pred)

        fold_summary_rows.append(
            {
                "fold": fold,
                "n_train": len(train_df),
                "n_val": len(val_df),
                "best_epoch": best_fold_epoch,
                "best_val_loss": round(best_val_loss, 8),
                "mae": fold_metrics["mae"],
                "rmse": fold_metrics["rmse"],
                "r2": fold_metrics["r2"],
                "r2_meaningful": fold_metrics["r2_meaningful"],
                "mean_bias": fold_metrics["mean_bias"],
                "inference_time_ms_per_image": round(
                    (fold_infer_sec / max(len(val_df), 1)) * 1000.0, 4
                ),
                "checkpoint_path": str(fold_ckpt_path),
            }
        )

        val_lookup = val_df.set_index("image_id")
        for img_id, yt, yp in zip(val_ids, oof_true, oof_pred):
            meta_row = val_lookup.loc[img_id]
            oof_rows.append(
                {
                    "image_id": img_id,
                    "class_label": str(meta_row["class_label"]),
                    "cv_fold": fold,
                    "processed_path": str(meta_row["processed_path"]),
                    "actual_alpha": round(float(yt), 6),
                    "predicted_alpha": round(float(yp), 6),
                    "residual": round(float(yt - yp), 6),
                    "abs_error": round(float(abs(yt - yp)), 6),
                }
            )

        if best_val_loss < best_overall_val_loss:
            best_overall_val_loss = best_val_loss
            best_overall_fold = fold
            best_overall_ckpt_path = fold_ckpt_path

    # Copy best overall fold checkpoint to canonical resnet18_best.pt
    canonical_best_path = checkpoints_dir / "resnet18_best.pt"
    if best_overall_ckpt_path is not None:
        from src.models.resnet18_regressor import load_resnet18_checkpoint

        best_model, payload = load_resnet18_checkpoint(best_overall_ckpt_path, device="cpu")
        meta = dict(payload.get("metadata", {}))
        meta["selected_from_fold"] = best_overall_fold
        meta["selection_criterion"] = "lowest_cv_fold_val_loss"
        save_resnet18_checkpoint(best_model, canonical_best_path, metadata=meta)

    history_df = pd.DataFrame(history_rows)
    fold_df = pd.DataFrame(fold_summary_rows)
    oof_df = pd.DataFrame(oof_rows).sort_values("image_id").reset_index(drop=True)

    history_df.to_csv(experiments_dir / "resnet18_training_history.csv", index=False)
    fold_df.to_csv(experiments_dir / "resnet18_fold_metrics.csv", index=False)
    oof_df.to_csv(experiments_dir / "resnet18_oof_predictions.csv", index=False)

    oof_metrics = compute_regression_metrics(
        oof_df["actual_alpha"].to_numpy(),
        oof_df["predicted_alpha"].to_numpy(),
    )

    model_size_mb = (
        canonical_best_path.stat().st_size / (1024.0 * 1024.0)
        if canonical_best_path.exists()
        else 0.0
    )

    model_config_report = {
        "model_name": "ResNet18AlphaRegressor",
        "device": str(device),
        "pretrained_source": "ImageNet-1K (natural images)",
        "initialization_note": model_init_note,
        "training_config": asdict(config),
        "best_fold": best_overall_fold,
        "best_fold_val_loss": round(best_overall_val_loss, 8),
        "canonical_checkpoint": str(canonical_best_path),
        "model_size_mb": round(model_size_mb, 4),
    }
    with (experiments_dir / "resnet18_model_config.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(model_config_report, handle, indent=2)

    eval_summary = {
        "model": "ResNet18 (5-fold StratifiedGroupKFold OOF)",
        "oof_metrics": oof_metrics,
        "fold_mae_mean": round(float(fold_df["mae"].mean()), 6),
        "fold_mae_std": round(float(fold_df["mae"].std()), 6),
        "fold_rmse_mean": round(float(fold_df["rmse"].mean()), 6),
        "fold_rmse_std": round(float(fold_df["rmse"].std()), 6),
        "mean_inference_time_ms": round(
            float(fold_df["inference_time_ms_per_image"].mean()), 4
        ),
        "model_size_mb": round(model_size_mb, 4),
        "best_fold": best_overall_fold,
        "canonical_checkpoint": str(canonical_best_path),
    }
    with (metrics_dir / "resnet18_evaluation.json").open("w", encoding="utf-8") as handle:
        json.dump(eval_summary, handle, indent=2)

    return eval_summary
