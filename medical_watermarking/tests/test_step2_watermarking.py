"""Unit and integration tests for DWT-Schur-SVD watermarking, attacks, metrics, and alpha optimization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.attacks.simulator import AttackSpec, apply_attack
from src.label_generation.alpha_sweep import (
    OptimizationConfig,
    generate_optimal_alpha_labels,
    run_alpha_sweep,
)
from src.metrics.quality import compute_ber, compute_nc, compute_psnr, compute_ssim
from src.watermarking.dwt_schur_svd import (
    embed_watermark,
    extract_watermark,
    verify_decompositions,
)
from src.watermarking.watermark import create_default_binary_watermark, load_or_create_watermark


def _make_synthetic_host(size: int = 128) -> np.ndarray:
    rng = np.random.default_rng(123)
    y, x = np.ogrid[:size, :size]
    center = size / 2.0
    mask = ((x - center) ** 2 + (y - center) ** 2) <= (size * 0.42) ** 2
    img = np.zeros((size, size, 3), dtype=np.uint8)
    base = rng.integers(60, 200, size=(size, size, 3), dtype=np.uint8)
    img[mask] = base[mask]
    return img


def test_watermark_creation_and_reload(tmp_path: Path) -> None:
    wm_path = tmp_path / "wm.png"
    wm1 = load_or_create_watermark(wm_path, target_size=(32, 32))
    assert wm_path.exists()
    assert wm1.shape == (32, 32)
    assert set(np.unique(wm1)).issubset({0.0, 1.0})

    wm2 = load_or_create_watermark(wm_path, target_size=(32, 32))
    assert np.array_equal(wm1, wm2)


def test_dwt_schur_svd_mathematical_reconstruction() -> None:
    host = _make_synthetic_host(128)
    gray_f = host[:, :, 0].astype(np.float64) / 255.0
    errs = verify_decompositions(gray_f, wavelet="haar", mode="symmetric")
    assert errs["dwt_max_abs_error"] < 1e-12
    assert errs["schur_max_abs_error"] < 1e-10
    assert errs["schur_orthogonality_error"] < 1e-10
    assert errs["svd_max_abs_error"] < 1e-12


def test_embed_and_no_attack_extraction_and_metrics() -> None:
    host = _make_synthetic_host(128)
    wm = create_default_binary_watermark((32, 32))

    emb = embed_watermark(host, wm, alpha=0.10)
    assert emb.watermarked_uint8.shape == host.shape
    assert emb.context.is_non_blind is True

    ext_float = extract_watermark(emb.watermarked_y_float, emb.context)
    assert compute_nc(wm, ext_float.extracted_binary) > 0.999
    assert compute_ber(wm, ext_float.extracted_binary) == 0.0

    ext_u8 = extract_watermark(emb.watermarked_uint8, emb.context)
    assert compute_nc(wm, ext_u8.extracted_binary) > 0.98
    assert compute_ber(wm, ext_u8.extracted_binary) < 0.02

    psnr_val = compute_psnr(host, emb.watermarked_uint8)
    ssim_val = compute_ssim(host, emb.watermarked_uint8)
    assert psnr_val > 30.0
    assert 0.8 < ssim_val <= 1.0
    assert compute_psnr(host, host) == float("inf")
    assert compute_ber(wm, 1.0 - wm) == 1.0


def test_all_attacks_preserve_input_and_execute() -> None:
    host = _make_synthetic_host(128)
    snapshot = host.copy()
    specs = [
        AttackSpec("no_attack", "none", {}),
        AttackSpec("jpeg_compression", "q75", {"quality": 75}),
        AttackSpec("gaussian_noise", "sigma5", {"sigma": 5.0, "seed": 1}),
        AttackSpec("salt_and_pepper", "p0.01", {"amount": 0.01, "seed": 1}),
        AttackSpec("median_filter", "k3", {"ksize": 3}),
        AttackSpec("gaussian_blur", "k3", {"ksize": 3, "sigma": 0.8}),
    ]
    for spec in specs:
        out = apply_attack(host, spec)
        assert out.shape == host.shape
        assert out.dtype == np.uint8
    assert np.array_equal(host, snapshot)


def test_alpha_sweep_and_reproducible_label_generation(tmp_path: Path) -> None:
    host_path = tmp_path / "host.png"
    from PIL import Image

    Image.fromarray(_make_synthetic_host(128)).save(host_path)
    manifest = pd.DataFrame(
        [
            {
                "image_id": "synthetic__host",
                "class_label": "synthetic",
                "processed_path": str(host_path),
            }
        ]
    )
    wm = create_default_binary_watermark((32, 32))
    specs = [
        AttackSpec("no_attack", "none", {}),
        AttackSpec("jpeg_compression", "q75", {"quality": 75}),
    ]
    sweep_df, exp_id = run_alpha_sweep(
        manifest_df=manifest,
        watermark_binary=wm,
        alphas=[0.05, 0.15, 0.25],
        attack_specs=specs,
        output_dir=tmp_path / "exp",
        experiment_id="test_exp",
    )
    assert len(sweep_df) == 6
    labels1, _ = generate_optimal_alpha_labels(
        sweep_df,
        OptimizationConfig(),
        exp_id,
        tmp_path / "meta1",
        tmp_path / "exp1",
    )
    labels2, _ = generate_optimal_alpha_labels(
        sweep_df,
        OptimizationConfig(),
        exp_id,
        tmp_path / "meta2",
        tmp_path / "exp2",
    )
    assert labels1.equals(labels2)
    assert set(
        ["image_id", "alpha", "PSNR", "SSIM", "NC", "BER", "objective_score", "experiment_id"]
    ).issubset(labels1.columns)
