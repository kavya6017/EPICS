"""Publication-quality visualization utilities for ResNet18, XGBoost, and method comparison."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_resnet_loss_curves(
    history_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot per-fold and mean training/validation loss curves for ResNet18."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: individual folds
    ax1 = axes[0]
    for fold, grp in history_df.groupby("fold", sort=True):
        ax1.plot(grp["epoch"], grp["train_loss"], linestyle="--", alpha=0.55, label=f"Fold {fold} Train")
        ax1.plot(grp["epoch"], grp["val_loss"], linewidth=1.8, label=f"Fold {fold} Val")
    ax1.set_title("ResNet18 Per-Fold Train & Validation Loss", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Smooth L1 Loss")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=7, ncol=2)

    # Right: mean +/- std across folds
    ax2 = axes[1]
    stats = history_df.groupby("epoch").agg(
        train_mean=("train_loss", "mean"),
        train_std=("train_loss", "std"),
        val_mean=("val_loss", "mean"),
        val_std=("val_loss", "std"),
    ).reset_index()

    ax2.plot(stats["epoch"], stats["train_mean"], color="#1f77b4", linewidth=2, label="Train Mean")
    ax2.fill_between(
        stats["epoch"],
        stats["train_mean"] - stats["train_std"].fillna(0.0),
        stats["train_mean"] + stats["train_std"].fillna(0.0),
        color="#1f77b4",
        alpha=0.18,
    )
    ax2.plot(stats["epoch"], stats["val_mean"], color="#d62728", linewidth=2, label="Val Mean")
    ax2.fill_between(
        stats["epoch"],
        stats["val_mean"] - stats["val_std"].fillna(0.0),
        stats["val_mean"] + stats["val_std"].fillna(0.0),
        color="#d62728",
        alpha=0.18,
    )
    ax2.set_title("Mean ± Std Loss Across 5 CV Folds", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Smooth L1 Loss")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=9)

    plt.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_actual_vs_predicted_and_residuals(
    oof_df: pd.DataFrame,
    model_label: str,
    actual_vs_pred_path: Path,
    residual_path: Path,
) -> None:
    """Generate actual-vs-predicted scatter and residual diagnostic plots."""
    actual_vs_pred_path.parent.mkdir(parents=True, exist_ok=True)
    residual_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Actual vs Predicted
    fig, ax = plt.subplots(figsize=(6.8, 5.5))
    classes = sorted(oof_df["class_label"].unique())
    palette = {"diabetic_retinopathy": "#d62728", "glaucoma": "#1f77b4", "healthy": "#2ca02c"}

    # Add tiny x-jitter for visual clarity since ground-truth alpha labels are {0.05, 0.08}
    rng = np.random.default_rng(42)
    for cls in classes:
        sub = oof_df[oof_df["class_label"] == cls]
        jitter = rng.uniform(-0.0012, 0.0012, size=len(sub))
        ax.scatter(
            sub["actual_alpha"] + jitter,
            sub["predicted_alpha"],
            alpha=0.82,
            s=55,
            color=palette.get(cls, "#555555"),
            edgecolors="black",
            linewidth=0.5,
            label=cls,
        )

    lims = [0.03, 0.10]
    ax.plot(lims, lims, "k--", linewidth=1.4, label="Ideal (y = x)")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_title(f"{model_label}: Actual vs Predicted Alpha (OOF, N={len(oof_df)})", fontsize=11, fontweight="bold")
    ax.set_xlabel("Experimental Optimal Alpha (Jittered for Visibility)")
    ax.set_ylabel("Predicted Alpha")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(actual_vs_pred_path, dpi=180)
    plt.close(fig)

    # 2. Residual plot
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    ax_res = axes[0]
    for cls in classes:
        sub = oof_df[oof_df["class_label"] == cls]
        ax_res.scatter(
            sub["predicted_alpha"],
            sub["residual"],
            alpha=0.82,
            s=50,
            color=palette.get(cls, "#555555"),
            edgecolors="black",
            linewidth=0.5,
            label=cls,
        )
    ax_res.axhline(0.0, color="black", linestyle="--", linewidth=1.2)
    ax_res.set_title(f"{model_label}: Residuals vs Predicted Alpha", fontsize=11, fontweight="bold")
    ax_res.set_xlabel("Predicted Alpha")
    ax_res.set_ylabel("Residual (Actual - Predicted)")
    ax_res.grid(True, linestyle="--", alpha=0.35)
    ax_res.legend(fontsize=8)

    ax_hist = axes[1]
    ax_hist.hist(oof_df["residual"], bins=12, color="#4c72b0", edgecolor="black", alpha=0.8)
    ax_hist.axvline(0.0, color="red", linestyle="--", linewidth=1.2)
    ax_hist.set_title(f"{model_label}: Residual Distribution", fontsize=11, fontweight="bold")
    ax_hist.set_xlabel("Residual (Actual - Predicted)")
    ax_hist.set_ylabel("Image Count")
    ax_hist.grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout()
    fig.savefig(residual_path, dpi=180)
    plt.close(fig)


def plot_fold_performance(
    resnet_folds_df: pd.DataFrame,
    xgb_folds_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot fold-wise MAE and RMSE comparing ResNet18 and XGBoost."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    folds = resnet_folds_df["fold"].to_numpy()
    x = np.arange(len(folds))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for ax, metric, title in [
        (axes[0], "mae", "Fold-Wise Alpha MAE"),
        (axes[1], "rmse", "Fold-Wise Alpha RMSE"),
    ]:
        ax.bar(x - width / 2, resnet_folds_df[metric], width, label="ResNet18", color="#1f77b4")
        ax.bar(x + width / 2, xgb_folds_df[metric], width, label="XGBoost", color="#ff7f0e")
        ax.set_xticks(x)
        ax.set_xticklabels([f"Fold {f}" for f in folds])
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel(metric.upper())
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.legend()

    plt.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_xgboost_feature_importance(
    imp_df: pd.DataFrame,
    output_path: Path,
    top_n: int = 15,
) -> None:
    """Plot top-N handcrafted features ranked by mean CV XGBoost gain importance."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    top_df = imp_df.head(top_n).iloc[::-1]

    fig, ax = plt.subplots(figsize=(8.8, 5.8))
    ax.barh(
        top_df["feature"],
        top_df["mean_importance"],
        xerr=top_df["std_importance"],
        color="#2b8cbe",
        edgecolor="black",
        alpha=0.88,
        capsize=3,
    )
    ax.set_title(f"XGBoost Top {len(top_df)} Feature Importances (5-Fold CV)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Mean Feature Importance (± Std)")
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_research_comparison_graphs(
    summary_df: pd.DataFrame,
    per_attack_df: pd.DataFrame,
    graphs_dir: Path,
) -> Dict[str, str]:
    """Generate publication-quality research comparison charts across all strategies."""
    graphs_dir.mkdir(parents=True, exist_ok=True)
    methods = summary_df["method"].tolist()
    x = np.arange(len(methods))

    # 1. Imperceptibility vs Robustness panel
    p1 = graphs_dir / "comparison_imperceptibility_robustness.png"
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5))
    colors = ["#7f7f7f", "#595959", "#1f77b4", "#ff7f0e"][: len(methods)]

    panels = [
        (axes[0, 0], "mean_PSNR", "std_PSNR", "Mean PSNR (dB)", "Imperceptibility: PSNR (Higher = Better)"),
        (axes[0, 1], "mean_SSIM", "std_SSIM", "Mean SSIM", "Imperceptibility: SSIM (Higher = Better)"),
        (axes[1, 0], "mean_attacked_NC", "std_attacked_NC", "Mean Attacked NC", "Robustness: Mean Attacked NC (Higher = Better)"),
        (axes[1, 1], "mean_attacked_BER", "std_attacked_BER", "Mean Attacked BER", "Robustness: Mean Attacked BER (Lower = Better)"),
    ]
    for ax, m_col, s_col, ylabel, title in panels:
        bars = ax.bar(
            x,
            summary_df[m_col],
            yerr=summary_df[s_col],
            capsize=4,
            color=colors,
            edgecolor="black",
            alpha=0.88,
        )
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=15, ha="right", fontsize=9)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        for bar, val in zip(bars, summary_df[m_col]):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height(),
                f"{val:.4f}" if val < 10 else f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    plt.suptitle(
        "Fixed-Alpha vs Adaptive-Alpha Watermarking (DWT-Schur-SVD, N=45 Images)",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(p1, dpi=180)
    plt.close(fig)

    # 2. Per-attack NC comparison
    p2 = graphs_dir / "comparison_per_attack_nc.png"
    fig, ax = plt.subplots(figsize=(11.8, 5.6))
    attack_labels = (
        per_attack_df[["attack_type", "attack_severity"]]
        .drop_duplicates()
        .apply(lambda r: f"{r['attack_type']}\n({r['attack_severity']})", axis=1)
        .tolist()
    )
    n_attacks = len(attack_labels)
    bar_w = 0.8 / max(len(methods), 1)
    ax_x = np.arange(n_attacks)

    for idx, method in enumerate(methods):
        sub = per_attack_df[per_attack_df["method"] == method]
        offset = (idx - (len(methods) - 1) / 2.0) * bar_w
        ax.bar(
            ax_x + offset,
            sub["mean_NC"],
            width=bar_w,
            label=method,
            color=colors[idx],
            edgecolor="black",
            linewidth=0.4,
        )

    ax.set_xticks(ax_x)
    ax.set_xticklabels(attack_labels, fontsize=8.5)
    ax.set_ylabel("Mean Normalized Correlation (NC)")
    ax.set_ylim(0.65, 1.03)
    ax.set_title("Per-Attack Watermark Recovery (NC) Across Fixed and Adaptive Methods", fontsize=11.5, fontweight="bold")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5, loc="lower left")
    plt.tight_layout()
    fig.savefig(p2, dpi=180)
    plt.close(fig)

    # 3. Efficiency & prediction error comparison
    p3 = graphs_dir / "comparison_efficiency_and_alpha_error.png"
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5))

    learned = summary_df[summary_df["alpha_mae"].notna()]
    lx = np.arange(len(learned))
    axes[0].bar(lx - 0.17, learned["alpha_mae"], 0.34, label="MAE", color="#1f77b4")
    axes[0].bar(lx + 0.17, learned["alpha_rmse"], 0.34, label="RMSE", color="#aec7e8")
    axes[0].set_xticks(lx)
    axes[0].set_xticklabels(learned["method"], rotation=12, ha="right", fontsize=9)
    axes[0].set_title("Alpha Prediction Error (OOF)", fontsize=10.5, fontweight="bold")
    axes[0].set_ylabel("Alpha Error")
    axes[0].legend()
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.35)

    axes[1].bar(x, summary_df["mean_inference_ms"], color=colors, edgecolor="black")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(methods, rotation=15, ha="right", fontsize=8.5)
    axes[1].set_title("Alpha Inference Time (ms / image)", fontsize=10.5, fontweight="bold")
    axes[1].set_ylabel("Milliseconds")
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.35)

    axes[2].bar(x, summary_df["model_size_mb"], color=colors, edgecolor="black")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(methods, rotation=15, ha="right", fontsize=8.5)
    axes[2].set_title("Model Artifact Size (MB)", fontsize=10.5, fontweight="bold")
    axes[2].set_ylabel("Megabytes (MB)")
    axes[2].grid(True, axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    fig.savefig(p3, dpi=180)
    plt.close(fig)

    return {
        "imperceptibility_robustness": str(p1),
        "per_attack_nc": str(p2),
        "efficiency_and_error": str(p3),
    }
