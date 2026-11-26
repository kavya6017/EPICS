"""Inspection and preprocessing visualization utilities."""

from __future__ import annotations

import math
from pathlib import Path
from typing import List

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

from src.preprocessing.pipeline import load_medical_image


def generate_contact_sheet(
    inspection_df: pd.DataFrame,
    output_path: Path,
    max_images: int = 45,
    thumb_size: int = 180,
) -> None:
    """Create a labeled contact sheet thumbnail grid of dataset images."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    subset = inspection_df.head(max_images)
    n = len(subset)
    if n == 0:
        return

    cols = min(9, max(3, int(math.ceil(math.sqrt(n)))))
    rows = int(math.ceil(n / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 2.4))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax in axes_flat:
        ax.axis("off")

    for idx, row in enumerate(subset.itertuples()):
        ax = axes_flat[idx]
        if row.readable and not row.corrupted:
            try:
                img = load_medical_image(row.absolute_path)
                thumb = cv2.resize(
                    img, (thumb_size, thumb_size), interpolation=cv2.INTER_AREA
                )
                ax.imshow(thumb, cmap="gray" if thumb.ndim == 2 else None)
            except Exception:
                ax.text(0.5, 0.5, "LOAD ERR", ha="center", va="center", color="red")
        else:
            ax.text(0.5, 0.5, "UNREADABLE", ha="center", va="center", color="red")

        label = f"{row.class_label}\n{row.filename} ({row.width}x{row.height})"
        ax.set_title(label, fontsize=7, pad=3)

    fig.suptitle(
        f"Dataset Contact Sheet ({n} images shown of {len(inspection_df)} total)",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def generate_dimensions_distribution_plot(
    inspection_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot width/height scatter, aspect ratios, file sizes, and class counts."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    valid_df = inspection_df[
        inspection_df["readable"] & ~inspection_df["corrupted"]
    ].copy()

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # 1. Width vs Height by class
    ax = axes[0, 0]
    for cls_name, grp in valid_df.groupby("class_label"):
        ax.scatter(
            grp["width"],
            grp["height"],
            label=f"{cls_name} (n={len(grp)})",
            alpha=0.8,
            s=45,
        )
    ax.set_title("Image Width vs Height by Class")
    ax.set_xlabel("Width (px)")
    ax.set_ylabel("Height (px)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8)

    # 2. File size distribution
    ax = axes[0, 1]
    ax.hist(valid_df["file_size_kb"], bins=15, color="#2b7bba", edgecolor="black", alpha=0.85)
    ax.set_title("File Size Distribution (KB)")
    ax.set_xlabel("File Size (KB)")
    ax.set_ylabel("Image Count")
    ax.grid(True, linestyle="--", alpha=0.4)

    # 3. Aspect ratio distribution
    ax = axes[1, 0]
    ax.hist(valid_df["aspect_ratio"], bins=12, color="#3a9d68", edgecolor="black", alpha=0.85)
    ax.set_title("Aspect Ratio (Width / Height)")
    ax.set_xlabel("Aspect Ratio")
    ax.set_ylabel("Image Count")
    ax.grid(True, linestyle="--", alpha=0.4)

    # 4. Class & Extension Breakdown
    ax = axes[1, 1]
    class_counts = valid_df["class_label"].value_counts().sort_index()
    bars = ax.bar(class_counts.index.astype(str), class_counts.values, color="#d97724", edgecolor="black")
    ax.set_title("Valid Image Count per Class")
    ax.set_xlabel("Class / Subfolder")
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=15)
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + 0.3,
            f"{int(height)}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.suptitle("Medical Image Dataset Dimensions & Metadata Distribution", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def generate_preprocessing_comparisons(
    manifest_df: pd.DataFrame,
    output_dir: Path,
    samples_per_class: int = 2,
) -> Path:
    """Create before-and-after visual comparisons showing border crop boxes and final resized images."""
    output_dir.mkdir(parents=True, exist_ok=True)
    comp_dir = output_dir / "preprocessing_comparisons"
    comp_dir.mkdir(parents=True, exist_ok=True)

    selected_rows: List[pd.Series] = []
    for _, grp in manifest_df.groupby("class_label", sort=True):
        selected_rows.extend([row for _, row in grp.head(samples_per_class).iterrows()])

    if not selected_rows:
        raise ValueError("No rows in preprocessing manifest to visualize.")

    n = len(selected_rows)
    fig, axes = plt.subplots(n, 3, figsize=(12, 3.6 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    for idx, row in enumerate(selected_rows):
        orig_img = load_medical_image(row["original_path"])
        proc_img = load_medical_image(row["processed_path"])

        # Original + crop box
        ax0 = axes[idx, 0]
        ax0.imshow(orig_img, cmap="gray" if orig_img.ndim == 2 else None)
        x1, y1, x2, y2 = int(row["crop_x1"]), int(row["crop_y1"]), int(row["crop_x2"]), int(row["crop_y2"])
        rect = patches.Rectangle(
            (x1, y1),
            x2 - x1,
            y2 - y1,
            linewidth=2,
            edgecolor="lime" if row["border_cropped"] else "cyan",
            facecolor="none",
        )
        ax0.add_patch(rect)
        crop_tag = "cropped" if row["border_cropped"] else "unchanged"
        ax0.set_title(
            f"Original ({row['orig_width']}x{row['orig_height']})\n{row['class_label']} [{crop_tag}]",
            fontsize=9,
        )
        ax0.axis("off")

        # Processed image
        ax1 = axes[idx, 1]
        ax1.imshow(proc_img, cmap="gray" if proc_img.ndim == 2 else None)
        ax1.set_title(
            f"Processed ({row['final_width']}x{row['final_height']})\nscale={row['scale_factor']:.3f}",
            fontsize=9,
        )
        ax1.axis("off")

        # Intensity histogram comparison
        ax2 = axes[idx, 2]
        orig_norm = orig_img.astype(np.float32) / 255.0
        proc_norm = proc_img.astype(np.float32) / 255.0
        ax2.hist(orig_norm.ravel(), bins=32, alpha=0.5, density=True, label="Original", color="#1f77b4")
        ax2.hist(proc_norm.ravel(), bins=32, alpha=0.5, density=True, label="Processed", color="#ff7f0e")
        ax2.set_title("Normalized Intensity [0, 1]", fontsize=9)
        ax2.set_xlim(0.0, 1.0)
        ax2.legend(fontsize=8)
        ax2.grid(True, linestyle="--", alpha=0.3)

    fig.suptitle("Preprocessing Before & After Comparisons", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    summary_fig_path = output_dir / "preprocessing_before_after.png"
    fig.savefig(summary_fig_path, dpi=160)
    plt.close(fig)

    # Also save individual class comparison cards for quick inspection
    for row in selected_rows:
        orig_img = load_medical_image(row["original_path"])
        proc_img = load_medical_image(row["processed_path"])
        sub_fig, sub_axes = plt.subplots(1, 2, figsize=(9, 4.2))
        sub_axes[0].imshow(orig_img, cmap="gray" if orig_img.ndim == 2 else None)
        sub_axes[0].set_title(f"Original ({row['orig_width']}x{row['orig_height']})")
        sub_axes[0].axis("off")
        sub_axes[1].imshow(proc_img, cmap="gray" if proc_img.ndim == 2 else None)
        sub_axes[1].set_title(f"Preprocessed ({row['final_width']}x{row['final_height']})")
        sub_axes[1].axis("off")
        sub_fig.suptitle(f"{row['image_id']}", fontsize=10)
        plt.tight_layout()
        sub_fig.savefig(comp_dir / f"{row['image_id']}_comparison.png", dpi=140)
        plt.close(sub_fig)

    return summary_fig_path
