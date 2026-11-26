"""Unit and integration tests for ResNet18 regression, XGBoost baseline, and adaptive pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from src.attacks.simulator import AttackSpec, apply_attack
from src.inference.pipeline import AdaptiveWatermarkingPipeline
from src.metrics.quality import compute_ber, compute_nc, compute_psnr, compute_ssim
from src.models.resnet18_regressor import (
    ResNet18AlphaRegressor,
    load_resnet18_checkpoint,
    resolve_local_resnet18_weights_path,
    save_resnet18_checkpoint,
)
from src.models.xgboost_regressor import (
    extract_handcrafted_features,
    load_xgboost_bundle,
    save_xgboost_bundle,
)
from src.preprocessing.pipeline import PreprocessingConfig
from src.training.resnet_trainer import build_resnet_transforms
from src.utils.reproducibility import (
    clamp_alpha_value,
    compute_regression_metrics,
    set_global_seed,
    validate_alpha_value,
)
from src.watermarking.dwt_schur_svd import (
    embed_watermark,
    extract_watermark,
    load_extraction_context,
    save_extraction_context,
)
from src.watermarking.watermark import create_default_binary_watermark, save_watermark_png


def _synthetic_fundus_rgb(size: int = 256) -> np.ndarray:
    rng = np.random.default_rng(99)
    y, x = np.ogrid[:size, :size]
    c = size / 2.0
    mask = ((x - c) ** 2 + (y - c) ** 2) <= (size * 0.42) ** 2
    img = np.zeros((size, size, 3), dtype=np.uint8)
    base = rng.integers(50, 210, size=(size, size, 3), dtype=np.uint8)
    img[mask] = base[mask]
    return img


def test_alpha_range_validation_and_regression_metrics() -> None:
    assert validate_alpha_value(0.06, 0.03, 0.10) == 0.06
    assert clamp_alpha_value(0.25, 0.03, 0.10) == 0.10
    assert clamp_alpha_value(0.005, 0.03, 0.10) == 0.03

    with pytest.raises(ValueError):
        validate_alpha_value(0.01, 0.03, 0.10)
    with pytest.raises(ValueError):
        validate_alpha_value(0.15, 0.03, 0.10)
    with pytest.raises(ValueError):
        validate_alpha_value(float("nan"), 0.03, 0.10)

    metrics = compute_regression_metrics([0.05, 0.08, 0.08], [0.06, 0.07, 0.08])
    assert metrics["mae"] == pytest.approx(0.006667, abs=1e-5)
    assert metrics["r2_meaningful"] is True


def test_resnet18_architecture_channels_bounds_and_checkpoint(tmp_path: Path) -> None:
    set_global_seed(42)
    # Test both 3-channel and 1-channel architectures (pretrained=False avoids cache dependency in unit test)
    model_rgb = ResNet18AlphaRegressor(
        in_channels=3, alpha_min=0.03, alpha_max=0.10, pretrained=False
    )
    model_gray = ResNet18AlphaRegressor(
        in_channels=1, alpha_min=0.03, alpha_max=0.10, pretrained=False
    )

    x_rgb = torch.randn(2, 3, 224, 224)
    x_gray = torch.randn(2, 1, 224, 224)
    out_rgb = model_rgb(x_rgb)
    out_gray = model_gray(x_gray)

    assert out_rgb.shape == (2,)
    assert out_gray.shape == (2,)
    assert torch.all((out_rgb > 0.03) & (out_rgb < 0.10))
    assert torch.all((out_gray > 0.03) & (out_gray < 0.10))

    # Freeze / unfreeze behavior
    model_rgb.freeze_backbone()
    assert all(not p.requires_grad for p in model_rgb.backbone.parameters())
    assert all(p.requires_grad for p in model_rgb.regression_head.parameters())
    model_rgb.unfreeze_backbone(unfreeze_all=True)
    assert all(p.requires_grad for p in model_rgb.backbone.parameters())

    # Checkpoint save & reload produces identical output
    ckpt_path = tmp_path / "resnet18_test.pt"
    save_resnet18_checkpoint(model_rgb, ckpt_path, metadata={"input_size": [224, 224]})
    loaded_model, payload = load_resnet18_checkpoint(ckpt_path, device="cpu")
    assert payload["model_config"]["in_channels"] == 3
    model_rgb.eval()
    with torch.no_grad():
        assert torch.allclose(model_rgb(x_rgb), loaded_model(x_rgb), atol=1e-6)


def test_resnet18_explicit_local_pretrained_weights_if_cached() -> None:
    local_path = resolve_local_resnet18_weights_path()
    if local_path is not None:
        model = ResNet18AlphaRegressor(
            in_channels=3, pretrained=True, allow_download=False
        )
        assert "ImageNet-1K" in model.initialization_note


def test_resnet_transform_prevents_val_test_augmentation() -> None:
    with pytest.raises(ValueError):
        build_resnet_transforms(split="val", augment=True)
    with pytest.raises(ValueError):
        build_resnet_transforms(split="test", augment=True)
    train_tfm = build_resnet_transforms(split="train", augment=True)
    assert callable(train_tfm)


def test_xgboost_feature_extraction_save_load_and_prediction(tmp_path: Path) -> None:
    img = _synthetic_fundus_rgb(128)
    feats = extract_handcrafted_features(img)
    expected_keys = {
        "mean_intensity",
        "std_intensity",
        "shannon_entropy",
        "rms_contrast",
        "canny_edge_density",
        "glcm_contrast",
        "glcm_homogeneity",
        "hist_p50",
    }
    assert expected_keys.issubset(feats.keys())

    feat_names = list(feats.keys())
    rng = np.random.default_rng(42)
    X = rng.normal(size=(12, len(feat_names)))
    y = rng.choice([0.05, 0.08], size=12)
    scaler = StandardScaler().fit(X)
    reg = xgb.XGBRegressor(n_estimators=10, max_depth=2, random_state=42)
    reg.fit(scaler.transform(X), y)

    m_path = tmp_path / "xgb.json"
    j_path = tmp_path / "xgb_meta.json"
    save_xgboost_bundle(reg, scaler, feat_names, m_path, j_path, alpha_min=0.03, alpha_max=0.10)
    bundle = load_xgboost_bundle(m_path, j_path)
    pred_alpha, _ = bundle.predict_image(img)
    assert 0.03 <= pred_alpha <= 0.10


def test_full_adaptive_inference_pipeline_resnet_and_xgboost(tmp_path: Path) -> None:
    # Prepare synthetic host image, watermark, ResNet18 checkpoint, and XGBoost checkpoint
    img = _synthetic_fundus_rgb(256)
    img_path = tmp_path / "unseen_medical.png"
    Image.fromarray(img).save(img_path)

    wm = create_default_binary_watermark((64, 64))
    wm_path = tmp_path / "wm.png"
    save_watermark_png(wm, wm_path)

    res_model = ResNet18AlphaRegressor(
        in_channels=3, alpha_min=0.03, alpha_max=0.10, pretrained=False
    )
    res_ckpt = tmp_path / "resnet18_best.pt"
    save_resnet18_checkpoint(res_model, res_ckpt, metadata={"input_size": [224, 224]})

    feats = extract_handcrafted_features(img)
    feat_names = list(feats.keys())
    X = np.tile(np.array([feats[k] for k in feat_names]), (10, 1))
    X += np.random.default_rng(7).normal(0, 0.01, size=X.shape)
    y = np.array([0.05, 0.08] * 5)
    scaler = StandardScaler().fit(X)
    reg = xgb.XGBRegressor(n_estimators=10, max_depth=2, random_state=42).fit(
        scaler.transform(X), y
    )
    xgb_m = tmp_path / "xgb.json"
    xgb_j = tmp_path / "xgb_meta.json"
    save_xgboost_bundle(reg, scaler, feat_names, xgb_m, xgb_j, alpha_min=0.03, alpha_max=0.10)

    pp_cfg = PreprocessingConfig(target_size=(256, 256), border_crop_enabled=False)
    atk = AttackSpec("jpeg_compression", "q75", {"quality": 75})

    for m_type in ("resnet18", "xgboost"):
        pipe = AdaptiveWatermarkingPipeline(
            model_type=m_type,
            resnet_checkpoint=res_ckpt,
            xgboost_model_path=xgb_m,
            xgboost_meta_path=xgb_j,
            preprocessing_config=pp_cfg,
            watermark_path=wm_path,
            watermark_size=(64, 64),
        )
        res = pipe.run(
            image_input=img_path,
            attack_spec=atk,
            output_dir=tmp_path / "infer_out",
            run_id=f"test_{m_type}",
        )
        assert 0.03 <= res.predicted_alpha <= 0.10
        assert res.alpha_validated is True
        assert res.psnr is not None and res.psnr > 25.0
        assert res.ssim is not None and 0.8 <= res.ssim <= 1.0
        assert res.nc is not None and 0.0 <= res.nc <= 1.0
        assert res.ber is not None and 0.0 <= res.ber <= 1.0
        assert (Path(res.output_dir) / "watermarked_image.png").exists()
        assert (Path(res.output_dir) / "extracted_watermark.png").exists()
        assert (Path(res.output_dir) / "extraction_context.npz").exists()
        assert (Path(res.output_dir) / "inference_summary.json").exists()

    # Cross-check standalone embed/attack/extract/metrics consistency
    emb = embed_watermark(img, wm, alpha=0.08)
    attacked = apply_attack(emb.watermarked_uint8, atk)
    ext = extract_watermark(attacked, emb.context)
    assert compute_psnr(img, emb.watermarked_uint8) > 30.0
    assert compute_ssim(img, emb.watermarked_uint8) > 0.90
    assert compute_nc(wm, ext.extracted_binary) > 0.85
    assert compute_ber(wm, ext.extracted_binary) < 0.15


def test_extraction_after_loading_saved_metadata(tmp_path: Path) -> None:
    img = _synthetic_fundus_rgb(256)
    wm = create_default_binary_watermark((64, 64))
    emb = embed_watermark(img, wm, alpha=0.08)

    wm_img_path = tmp_path / "watermarked.png"
    ctx_path = tmp_path / "extraction_context.npz"
    Image.fromarray(emb.watermarked_uint8).save(wm_img_path)
    save_extraction_context(emb.context, ctx_path)

    loaded_img = np.asarray(Image.open(wm_img_path).convert("RGB"), dtype=np.uint8)
    loaded_ctx = load_extraction_context(ctx_path)
    ext = extract_watermark(loaded_img, loaded_ctx)

    assert loaded_ctx.alpha == pytest.approx(0.08, abs=1e-9)
    assert compute_nc(wm, ext.extracted_binary) > 0.99
    assert compute_ber(wm, ext.extracted_binary) < 0.01

    # Missing or invalid metadata raises explicit error
    with pytest.raises(FileNotFoundError):
        load_extraction_context(tmp_path / "does_not_exist.npz")
    bad_ctx = tmp_path / "bad.npz"
    np.savez(bad_ctx, alpha=np.array([0.05]))
    with pytest.raises(ValueError):
        load_extraction_context(bad_ctx)


def test_streamlit_ui_workflow_and_downloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Streamlit 10 sections, no auto-run, explicit buttons, downloads, and error handling."""
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("WATERMARK_RUNTIME_OUTPUTS_DIR", str(tmp_path / "outputs"))
    app_path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.sidebar.radio[0].options) == 10

    # Section 6 with missing metadata shows graceful warning (no exception)
    at.sidebar.radio[0].set_value("6. Watermark Extraction").run()
    assert not at.exception
    assert len(at.warning) >= 1
    at.button(key="btn_run_extract").click().run()
    assert not at.exception
    assert len(at.error) >= 1

    # Load sample image in Section 3 (or verify upload widget is present)
    at.sidebar.radio[0].set_value("3. Image Upload & Preprocessing").run()
    assert not at.exception
    at.button(key="btn_load_sample").click().run()
    assert not at.exception
    assert "uploaded_image_np" in at.session_state

    # Section 4: no auto-prediction before clicking Run
    at.sidebar.radio[0].set_value("4. Alpha Prediction").run()
    assert not at.exception
    assert "pred_alpha" not in at.session_state
    at.button(key="btn_run_alpha").click().run()
    assert not at.exception
    assert 0.03 <= at.session_state["pred_alpha"] <= 0.10

    # Switch to XGBoost and predict
    at.sidebar.selectbox[0].set_value("xgboost").run()
    at.button(key="btn_run_alpha").click().run()
    assert not at.exception
    assert at.session_state["pred_model_type"] == "xgboost"
    assert 0.03 <= at.session_state["pred_alpha"] <= 0.10

    # Section 5: embed explicitly & verify download buttons exist
    at.sidebar.radio[0].set_value("5. Watermark Embedding").run()
    assert not at.exception
    assert "emb_state" not in at.session_state
    at.button(key="btn_run_embed").click().run()
    assert not at.exception
    assert "emb_state" in at.session_state
    assert len(at.get("download_button")) >= 3

    # Section 7: attack simulation explicitly & download button
    at.sidebar.radio[0].set_value("7. Attack Simulation").run()
    assert not at.exception
    assert "atk_state" not in at.session_state
    at.selectbox[0].set_value("jpeg_compression").run()
    at.button(key="btn_run_attack").click().run()
    assert not at.exception
    assert "atk_state" in at.session_state
    assert len(at.get("download_button")) >= 1

    # Section 6: extract explicitly & verify download buttons
    at.sidebar.radio[0].set_value("6. Watermark Extraction").run()
    assert not at.exception
    assert "ext_state" not in at.session_state
    at.button(key="btn_run_extract").click().run()
    assert not at.exception
    assert "ext_state" in at.session_state
    assert len(at.get("download_button")) >= 2

    # Sections 8, 9, 10 download buttons
    for sec in ("8. Evaluation Metrics", "9. Model Comparison", "10. Experiment History"):
        at.sidebar.radio[0].set_value(sec).run()
        assert not at.exception
        assert len(at.get("download_button")) >= 1
