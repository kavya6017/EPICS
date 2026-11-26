"""Graphs for alpha sweep curves and attack watermark recovery comparisons."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.attacks.simulator import AttackSpec, apply_attack
from src.metrics.quality import compute_ber, compute_nc
from src.preprocessing.pipeline import load_medical_image
from src.watermarking.dwt_schur_svd import embed_watermark, extract_watermark


def _plot_alpha_curve(
    sweep_df: pd.DataFrame,
    metric_col: str,
    ylabel: str,
    title: str,
    output_path: Path,
    by_attack: bool = False,
) -> None:
    """Plot alpha vs metric mean +/- std across images."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.5, 5.2))

    if not by_attack:
        # Imperceptibility metrics depend only on (image_id, alpha)
        per_img = sweep_df.drop_duplicates(subset=["image_id", "alpha"])
        stats = per_img.groupby("alpha")[metric_col].agg(["mean", "std"]).reset_index()
        ax.plot(stats["alpha"], stats["mean"], marker="o", linewidth=2, color="#1f77b4", label="Mean across images")
        std_vals = stats["std"].fillna(0.0)
        ax.fill_between(
            stats["alpha"],
            stats["mean"] - std_vals,
            stats["mean"] + std_vals,
            alpha=0.2,
            color="#1f77b4",
            label="±1 Std Dev",
        )
    else:
        for (atk_type, atk_sev), grp in sweep_df.groupby(["attack_type", "attack_severity"], sort=False):
            stats = grp.groupby("alpha")[metric_col].agg(["mean", "std"]).reset_index()
            label = f"{atk_type} ({atk_sev})"
            ax.plot(stats["alpha"], stats["mean"], marker="o", linewidth=1.8, label=label)

    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Embedding Strength (alpha)", fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8, loc="best")
    plt.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def generate_alpha_sweep_graphs(
    sweep_df: pd.DataFrame,
    graphs_dir: Path,
) -> None:
    """Generate Alpha vs PSNR, SSIM, NC, and BER plots."""
    _plot_alpha_curve(
        sweep_df,
        metric_col="PSNR",
        ylabel="PSNR (dB)",
        title="Embedding Strength (alpha) vs Imperceptibility (PSNR)",
        output_path=graphs_dir / "alpha_vs_psnr.png",
        by_attack=False,
    )
    _plot_alpha_curve(
        sweep_df,
        metric_col="SSIM",
        ylabel="SSIM",
        title="Embedding Strength (alpha) vs Structural Similarity (SSIM)",
        output_path=graphs_dir / "alpha_vs_ssim.png",
        by_attack=False,
    )
    _plot_alpha_curve(
        sweep_df,
        metric_col="NC",
        ylabel="Normalized Correlation (NC)",
        title="Embedding Strength (alpha) vs Watermark Recovery (NC)",
        output_path=graphs_dir / "alpha_vs_nc.png",
        by_attack=True,
    )
    _plot_alpha_curve(
        sweep_df,
        metric_col="BER",
        ylabel="Bit Error Rate (BER)",
        title="Embedding Strength (alpha) vs Bit Error Rate (BER)",
        output_path=graphs_dir / "alpha_vs_ber.png",
        by_attack=True,
    )


def generate_attack_recovery_graph(
    sample_image_path: Path | str,
    watermark_binary: np.ndarray,
    attack_specs: Sequence[AttackSpec],
    alphas_to_show: Sequence[float],
    output_path: Path,
    wavelet: str = "haar",
    dwt_mode: str = "symmetric",
) -> None:
    """Visualize extracted watermarks across attacks and selected alpha values."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    host_u8 = load_medical_image(sample_image_path)

    n_rows = len(alphas_to_show)
    n_cols = len(attack_specs) + 1  # +1 for reference watermark column

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.2 * n_cols, 2.3 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r_idx, alpha in enumerate(alphas_to_show):
        emb = embed_watermark(
            host_u8,
            watermark_binary,
            alpha=float(alpha),
            wavelet=wavelet,
            dwt_mode=dwt_mode,
        )

        # Reference watermark
        ax_ref = axes[r_idx, 0]
        ax_ref.imshow(watermark_binary, cmap="gray", vmin=0, vmax=1)
        ax_ref.set_title(f"Reference\nalpha={alpha:.2f}", fontsize=8)
        ax_ref.axis("off")

        for c_idx, atk in enumerate(attack_specs, start=1):
            attacked = apply_attack(emb.watermarked_uint8, atk)
            ext = extract_watermark(attacked, emb.context)
            nc = compute_nc(watermark_binary, ext.extracted_binary)
            ber = compute_ber(watermark_binary, ext.extracted_binary)

            ax = axes[r_idx, c_idx]
            ax.imshow(ext.extracted_binary, cmap="gray", vmin=0, vmax=1)
            ax.set_title(
                f"{atk.attack_type}\n({atk.severity_label})\nNC={nc:.2f} BER={ber:.2f}",
                fontsize=7,
            )
            ax.axis("off")

    fig.suptitle(
        f"Watermark Recovery Under Attacks ({Path(sample_image_path).name})",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
