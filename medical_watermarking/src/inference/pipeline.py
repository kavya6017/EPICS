"""Adaptive watermarking inference pipeline integrating ResNet18/XGBoost with DWT-Schur-SVD."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image

from src.attacks.simulator import AttackSpec, apply_attack
from src.metrics.quality import compute_ber, compute_nc, compute_psnr, compute_ssim
from src.models.resnet18_regressor import load_resnet18_checkpoint
from src.models.xgboost_regressor import load_xgboost_bundle
from src.preprocessing.pipeline import (
    PreprocessingConfig,
    load_medical_image,
    preprocess_image,
)
from src.training.resnet_trainer import preprocess_for_resnet_tensor
from src.utils.reproducibility import validate_alpha_value
from src.watermarking.dwt_schur_svd import (
    embed_watermark,
    extract_watermark,
    save_extraction_context,
)
from src.watermarking.watermark import load_or_create_watermark, save_watermark_png


@dataclass
class AdaptiveInferenceResult:
    """Complete output of adaptive alpha prediction, embedding, attack, and extraction."""

    model_type: str
    predicted_alpha: float
    alpha_validated: bool
    alpha_min: float
    alpha_max: float
    inference_time_sec: float
    embedding_time_sec: float
    extraction_time_sec: float
    psnr: Optional[float]
    ssim: Optional[float]
    nc: Optional[float]
    ber: Optional[float]
    attack_applied: str
    preprocessed_host_uint8: np.ndarray
    watermarked_uint8: np.ndarray
    received_uint8: np.ndarray
    extracted_watermark_binary: np.ndarray
    output_dir: Optional[str] = None


class AdaptiveWatermarkingPipeline:
    """End-to-end adaptive medical image watermarking inference pipeline."""

    def __init__(
        self,
        model_type: str = "resnet18",
        resnet_checkpoint: Path | str | None = None,
        xgboost_model_path: Path | str | None = None,
        xgboost_meta_path: Path | str | None = None,
        preprocessing_config: PreprocessingConfig | None = None,
        watermark_path: Path | str | None = None,
        watermark_size: tuple[int, int] = (64, 64),
        wavelet: str = "haar",
        dwt_mode: str = "symmetric",
        extraction_threshold: float = 0.5,
        alpha_min: float = 0.03,
        alpha_max: float = 0.10,
    ) -> None:
        self.model_type = model_type.strip().lower()
        if self.model_type not in {"resnet18", "xgboost"}:
            raise ValueError(
                f"Unsupported model_type '{model_type}'. Expected 'resnet18' or 'xgboost'."
            )

        self.preprocessing_config = preprocessing_config or PreprocessingConfig()
        self.watermark_path = Path(watermark_path) if watermark_path else None
        self.watermark_size = tuple(watermark_size)
        self.wavelet = wavelet
        self.dwt_mode = dwt_mode
        self.extraction_threshold = float(extraction_threshold)
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)

        self._resnet_model = None
        self._resnet_input_size = (224, 224)
        self._resnet_in_channels = 3
        self._xgb_bundle = None

        if self.model_type == "resnet18":
            if resnet_checkpoint is None:
                raise ValueError("resnet_checkpoint must be provided for model_type='resnet18'.")
            model, payload = load_resnet18_checkpoint(resnet_checkpoint, device="cpu")
            self._resnet_model = model
            self._resnet_in_channels = int(payload["model_config"]["in_channels"])
            meta_size = payload.get("metadata", {}).get("input_size", [224, 224])
            self._resnet_input_size = (int(meta_size[0]), int(meta_size[1]))
            self.alpha_min = float(payload["model_config"]["alpha_min"])
            self.alpha_max = float(payload["model_config"]["alpha_max"])
        else:
            if xgboost_model_path is None or xgboost_meta_path is None:
                raise ValueError(
                    "xgboost_model_path and xgboost_meta_path must be provided for model_type='xgboost'."
                )
            self._xgb_bundle = load_xgboost_bundle(xgboost_model_path, xgboost_meta_path)
            self.alpha_min = float(self._xgb_bundle.alpha_min)
            self.alpha_max = float(self._xgb_bundle.alpha_max)

    def predict_alpha(self, preprocessed_uint8: np.ndarray) -> tuple[float, float]:
        """Predict and validate continuous alpha from a preprocessed uint8 image."""
        import torch

        t0 = time.perf_counter()
        if self.model_type == "resnet18":
            assert self._resnet_model is not None
            tensor = preprocess_for_resnet_tensor(
                preprocessed_uint8,
                input_size=self._resnet_input_size,
                in_channels=self._resnet_in_channels,
            )
            with torch.no_grad():
                pred_val = float(self._resnet_model(tensor).item())
        else:
            assert self._xgb_bundle is not None
            pred_val, _ = self._xgb_bundle.predict_image(preprocessed_uint8)
        infer_sec = time.perf_counter() - t0

        validated_alpha = validate_alpha_value(
            pred_val, alpha_min=self.alpha_min, alpha_max=self.alpha_max
        )
        return validated_alpha, infer_sec

    def run(
        self,
        image_input: Path | str | np.ndarray,
        watermark_binary: np.ndarray | None = None,
        attack_spec: AttackSpec | None = None,
        reference_host_available: bool = True,
        reference_watermark_available: bool = True,
        output_dir: Path | str | None = None,
        run_id: str | None = None,
    ) -> AdaptiveInferenceResult:
        """Execute steps 1-10 of the adaptive watermarking pipeline."""
        # 1. Load image
        if isinstance(image_input, (str, Path)):
            raw_img = load_medical_image(image_input)
        else:
            raw_img = np.asarray(image_input, dtype=np.uint8)

        # 2. Preprocess image
        pp_res = preprocess_image(raw_img, self.preprocessing_config)
        host_u8 = pp_res.image_uint8

        # 3-5. Load model (initialized), predict alpha, validate range
        alpha, infer_sec = self.predict_alpha(host_u8)

        # Prepare watermark
        if watermark_binary is None:
            if self.watermark_path is None:
                raise ValueError("Either watermark_binary or watermark_path must be supplied.")
            wm_bin = load_or_create_watermark(
                self.watermark_path, target_size=self.watermark_size
            )
        else:
            wm_bin = (np.asarray(watermark_binary) > 0.5).astype(np.float64)

        # 6-7. Pass predicted alpha to DWT-Schur-SVD and embed watermark
        emb = embed_watermark(
            host_uint8=host_u8,
            watermark_binary=wm_bin,
            alpha=alpha,
            wavelet=self.wavelet,
            dwt_mode=self.dwt_mode,
        )

        # Optional attack simulation prior to extraction
        if attack_spec is not None and attack_spec.attack_type != "no_attack":
            received_u8 = apply_attack(emb.watermarked_uint8, attack_spec)
            attack_label = f"{attack_spec.attack_type} ({attack_spec.severity_label})"
        else:
            received_u8 = emb.watermarked_uint8.copy()
            attack_label = "no_attack (none)"

        # 8. Extract watermark
        ext = extract_watermark(
            received_u8,
            emb.context,
            threshold=self.extraction_threshold,
        )

        # 9-10. Compute PSNR/SSIM and NC/BER when references are available
        psnr_val = (
            round(float(compute_psnr(host_u8, emb.watermarked_uint8)), 6)
            if reference_host_available
            else None
        )
        ssim_val = (
            round(float(compute_ssim(host_u8, emb.watermarked_uint8)), 6)
            if reference_host_available
            else None
        )
        nc_val = (
            round(float(compute_nc(wm_bin, ext.extracted_binary)), 6)
            if reference_watermark_available
            else None
        )
        ber_val = (
            round(float(compute_ber(wm_bin, ext.extracted_binary)), 6)
            if reference_watermark_available
            else None
        )

        saved_dir_str: Optional[str] = None
        if output_dir is not None:
            out_root = Path(output_dir)
            tag = run_id or datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S")
            run_dir = out_root / tag
            run_dir.mkdir(parents=True, exist_ok=True)

            Image.fromarray(host_u8).save(run_dir / "preprocessed_host.png")
            Image.fromarray(emb.watermarked_uint8).save(run_dir / "watermarked_image.png")
            Image.fromarray(received_u8).save(run_dir / "received_image.png")
            save_watermark_png(ext.extracted_binary, run_dir / "extracted_watermark.png")
            save_extraction_context(emb.context, run_dir / "extraction_context.npz")

            summary = {
                "run_id": tag,
                "model_type": self.model_type,
                "predicted_alpha": round(float(alpha), 6),
                "alpha_range": [self.alpha_min, self.alpha_max],
                "attack_applied": attack_label,
                "inference_time_ms": round(infer_sec * 1000.0, 4),
                "embedding_time_ms": round(emb.embedding_time_sec * 1000.0, 4),
                "extraction_time_ms": round(ext.extraction_time_sec * 1000.0, 4),
                "PSNR": psnr_val,
                "SSIM": ssim_val,
                "NC": nc_val,
                "BER": ber_val,
            }
            with (run_dir / "inference_summary.json").open("w", encoding="utf-8") as handle:
                json.dump(summary, handle, indent=2)
            saved_dir_str = str(run_dir)

        return AdaptiveInferenceResult(
            model_type=self.model_type,
            predicted_alpha=float(alpha),
            alpha_validated=True,
            alpha_min=self.alpha_min,
            alpha_max=self.alpha_max,
            inference_time_sec=float(infer_sec),
            embedding_time_sec=float(emb.embedding_time_sec),
            extraction_time_sec=float(ext.extraction_time_sec),
            psnr=psnr_val,
            ssim=ssim_val,
            nc=nc_val,
            ber=ber_val,
            attack_applied=attack_label,
            preprocessed_host_uint8=host_u8,
            watermarked_uint8=emb.watermarked_uint8,
            received_uint8=received_u8,
            extracted_watermark_binary=ext.extracted_binary,
            output_dir=saved_dir_str,
        )
