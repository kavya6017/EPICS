"""Streamlit research demonstration interface for adaptive medical image watermarking."""

from __future__ import annotations

import io
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_OUTPUTS_DIR = Path(
    os.environ.get("WATERMARK_RUNTIME_OUTPUTS_DIR", str(PROJECT_ROOT / "outputs"))
)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.attacks.simulator import AttackSpec, apply_attack
from src.inference.pipeline import AdaptiveWatermarkingPipeline
from src.metrics.quality import compute_ber, compute_nc, compute_psnr, compute_ssim
from src.preprocessing.pipeline import PreprocessingConfig, preprocess_image
from src.utils.config import load_config
from src.watermarking.dwt_schur_svd import (
    embed_watermark,
    extract_watermark,
    load_extraction_context,
    save_extraction_context,
)
from src.watermarking.watermark import load_or_create_watermark, save_watermark_png

st.set_page_config(
    page_title="Adaptive Medical Image Watermarking",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_app_config() -> dict:
    return load_config(PROJECT_ROOT / "configs" / "default.yaml")


def _build_preprocessing_config(cfg: dict) -> PreprocessingConfig:
    pp_raw = cfg["preprocessing"]
    return PreprocessingConfig(
        target_size=tuple(pp_raw["target_size"]),
        preserve_aspect_ratio=bool(pp_raw["preserve_aspect_ratio"]),
        pad_value=int(pp_raw["pad_value"]),
        border_crop_enabled=bool(pp_raw["border_crop_enabled"]),
        border_intensity_threshold=int(pp_raw["border_intensity_threshold"]),
        border_margin_px=int(pp_raw["border_margin_px"]),
        min_retained_area_ratio=float(pp_raw["min_retained_area_ratio"]),
        normalization=str(pp_raw["normalization"]),
        output_format=str(pp_raw["output_format"]),
    )


@st.cache_resource
def get_pipeline(model_type: str) -> AdaptiveWatermarkingPipeline:
    cfg = load_app_config()
    pp_cfg = _build_preprocessing_config(cfg)
    wm_cfg = cfg["watermarking"]
    mod_cfg = cfg["modeling"]
    ckpt_dir = PROJECT_ROOT / "models" / "checkpoints"

    return AdaptiveWatermarkingPipeline(
        model_type=model_type,
        resnet_checkpoint=ckpt_dir / "resnet18_best.pt",
        xgboost_model_path=ckpt_dir / "xgboost_best.json",
        xgboost_meta_path=ckpt_dir / "xgboost_best_meta.json",
        preprocessing_config=pp_cfg,
        watermark_path=PROJECT_ROOT / wm_cfg["watermark_path"],
        watermark_size=tuple(int(x) for x in wm_cfg["watermark_size"]),
        wavelet=str(wm_cfg["wavelet"]),
        dwt_mode=str(wm_cfg["dwt_mode"]),
        extraction_threshold=float(wm_cfg["extraction_threshold"]),
        alpha_min=float(mod_cfg["alpha_min"]),
        alpha_max=float(mod_cfg["alpha_max"]),
    )


def _read_json_if_exists(path: Path) -> dict | None:
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    return None


def _read_csv_if_exists(path: Path) -> pd.DataFrame | None:
    if path.exists():
        return pd.read_csv(path)
    return None


def _array_to_png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def _binary_watermark_to_png_bytes(wm_bin: np.ndarray) -> bytes:
    u8 = np.where(wm_bin > 0.5, 255, 0).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(u8, mode="L").save(buf, format="PNG")
    return buf.getvalue()


def _context_to_npz_bytes(context) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        alpha=np.array([context.alpha], dtype=np.float64),
        wavelet=np.array([context.wavelet]),
        dwt_mode=np.array([context.dwt_mode]),
        watermark_shape=np.array(context.watermark_shape, dtype=np.int64),
        host_singular_values=context.host_singular_values.astype(np.float64),
        watermark_u=context.watermark_u.astype(np.float64),
        watermark_vt=context.watermark_vt.astype(np.float64),
        is_color=np.array([int(context.is_color)], dtype=np.int8),
        is_non_blind=np.array([int(context.is_non_blind)], dtype=np.int8),
    )
    return buf.getvalue()


def _load_context_from_bytes(raw_bytes: bytes):
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tmp:
        tmp.write(raw_bytes)
        tmp_path = Path(tmp.name)
    try:
        return load_extraction_context(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _append_interactive_history(record: dict) -> None:
    hist_path = RUNTIME_OUTPUTS_DIR / "experiments" / "streamlit_experiment_history.csv"
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame([record])
    if hist_path.exists():
        old_df = pd.read_csv(hist_path)
        combined = pd.concat([old_df, new_df], ignore_index=True)
    else:
        combined = new_df
    combined.to_csv(hist_path, index=False)


def _render_file_download_button(label: str, path: Path, mime: str, key: str) -> None:
    if path.exists():
        st.download_button(
            label=label,
            data=path.read_bytes(),
            file_name=path.name,
            mime=mime,
            key=key,
        )


def _get_preprocessed_host(cfg: dict) -> np.ndarray | None:
    if "preprocessed_host_uint8" in st.session_state:
        return st.session_state["preprocessed_host_uint8"]
    if "uploaded_image_np" not in st.session_state:
        return None
    pp = preprocess_image(
        st.session_state["uploaded_image_np"],
        _build_preprocessing_config(cfg),
    )
    st.session_state["preprocessed_host_uint8"] = pp.image_uint8
    return pp.image_uint8


def main() -> None:
    cfg = load_app_config()
    st.title("CNN-Based Content-Adaptive Medical Image Watermarking")
    st.caption(
        "Research Interface | DWT-Schur-SVD Watermarking + ResNet18 Regression vs Standalone XGBoost Baseline"
    )

    sections = [
        "1. Project Overview",
        "2. Dataset Inspection",
        "3. Image Upload & Preprocessing",
        "4. Alpha Prediction",
        "5. Watermark Embedding",
        "6. Watermark Extraction",
        "7. Attack Simulation",
        "8. Evaluation Metrics",
        "9. Model Comparison",
        "10. Experiment History",
    ]
    selected = st.sidebar.radio("Navigation", sections, index=0)

    st.sidebar.markdown("---")
    st.sidebar.subheader("Interactive Pipeline State")
    model_choice = st.sidebar.selectbox(
        "Active Predictor",
        options=["resnet18", "xgboost"],
        format_func=lambda m: (
            "ResNet18 Regression (Primary CNN)"
            if m == "resnet18"
            else "XGBoost Regressor (Baseline)"
        ),
    )
    if "uploaded_image_np" in st.session_state:
        st.sidebar.success(
            f"Image loaded: {st.session_state.get('uploaded_image_name', 'input')}"
        )
    else:
        st.sidebar.info("No image uploaded yet. Go to Section 3.")

    if "pred_alpha" in st.session_state:
        st.sidebar.metric(
            f"Predicted Alpha ({st.session_state.get('pred_model_type', model_choice)})",
            f"{st.session_state['pred_alpha']:.5f}",
        )
    if "emb_state" in st.session_state:
        emb_s = st.session_state["emb_state"]
        st.sidebar.metric("PSNR / SSIM", f"{emb_s['psnr']:.2f} dB / {emb_s['ssim']:.4f}")
    if "ext_state" in st.session_state:
        ext_s = st.session_state["ext_state"]
        if ext_s.get("nc") is not None:
            st.sidebar.metric("NC / BER", f"{ext_s['nc']:.4f} / {ext_s['ber']:.4f}")

    # ------------------------------------------------------------------
    # 1. Project Overview
    # ------------------------------------------------------------------
    if selected == "1. Project Overview":
        st.header("1. Project Overview")
        st.markdown(
            """
            This research system predicts a **content-adaptive embedding strength ($\\alpha$)** for
            **DWT-Schur-SVD medical image watermarking** from a single medical image.

            - **Primary CNN:** Pretrained ImageNet-1K **ResNet18** adapted with a continuous bounded regression head
              ($\\alpha \\in [0.03, 0.10]$), trained via 5-fold `StratifiedGroupKFold` cross-validation on retinal fundus images only.
            - **Separate Baseline:** Standalone **XGBoost Regressor** trained on handcrafted statistical, contrast,
              edge-density, GLCM texture, and histogram features using identical CV folds.
            - **Watermarking Domain:** 1-level 2D Haar DWT $\\rightarrow$ Real Schur Decomposition on $LL$ $\\rightarrow$ SVD singular value modification ($S_{\\text{emb}} = S_h + \\alpha S_w$).
            - **Non-Blind Disclosure:** Extraction requires the stored host singular values $S_h$ and watermark singular vectors $(U_w, V_w^T)$.
            """
        )
        col1, col2, col3 = st.columns(3)
        ds_rep = _read_json_if_exists(
            PROJECT_ROOT / "outputs" / "inspection" / "dataset_report.json"
        )
        lbl_sum = _read_json_if_exists(
            PROJECT_ROOT / "outputs" / "experiments" / "alpha_labels_summary.json"
        )
        res_eval = _read_json_if_exists(
            PROJECT_ROOT / "outputs" / "metrics" / "resnet18_evaluation.json"
        )

        with col1:
            if ds_rep:
                st.metric(
                    "Dataset Size",
                    f"{ds_rep['valid_images']} images",
                    "3 classes (15 each)",
                )
            else:
                st.warning("dataset_report.json not found.")
        with col2:
            if lbl_sum:
                st.metric(
                    "Experimental Alpha Range",
                    f"[{cfg['modeling']['alpha_min']}, {cfg['modeling']['alpha_max']}]",
                    f"Optimal labels mean={lbl_sum['mean_optimal_alpha']:.4f}",
                )
            else:
                st.warning("alpha_labels_summary.json not found.")
        with col3:
            if res_eval:
                st.metric(
                    "ResNet18 OOF MAE / RMSE",
                    f"{res_eval['oof_metrics']['mae']:.5f} / {res_eval['oof_metrics']['rmse']:.5f}",
                    f"Model {res_eval['model_size_mb']:.2f} MB",
                )
            else:
                st.info("Train Step 3 models to populate ResNet18 metrics.")

        wm_path = PROJECT_ROOT / cfg["watermarking"]["watermark_path"]
        if wm_path.exists():
            st.subheader("Reference Binary Watermark (64x64)")
            st.image(str(wm_path), width=160, caption="watermark/research_watermark.png")
        else:
            st.warning(f"Reference watermark file not found at {wm_path}.")

    # ------------------------------------------------------------------
    # 2. Dataset Inspection
    # ------------------------------------------------------------------
    elif selected == "2. Dataset Inspection":
        st.header("2. Dataset Inspection")
        ds_rep = _read_json_if_exists(
            PROJECT_ROOT / "outputs" / "inspection" / "dataset_report.json"
        )
        labels_path = PROJECT_ROOT / "data" / "metadata" / "alpha_labels.csv"
        folds_path = PROJECT_ROOT / "data" / "splits" / "cv_folds.csv"
        labels_df = _read_csv_if_exists(labels_path)
        folds_df = _read_csv_if_exists(folds_path)

        if ds_rep:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Valid Images", ds_rep["valid_images"])
            c2.metric("Dimensions", "3504 x 2336 -> 512 x 512")
            c3.metric("Color Channels", "3 (RGB)")
            c4.metric(
                "Duplicates Found",
                ds_rep["duplicates"]["exact_file_duplicate_count"],
            )
            st.info(ds_rep["sufficiency_assessment"]["explanation"])
        else:
            st.warning("Dataset inspection report not found.")

        if labels_df is not None and folds_df is not None:
            merged = folds_df.merge(labels_df, on=["image_id", "class_label"])
            st.subheader("Dataset & Experimental Alpha Labels")
            st.dataframe(merged, width="stretch")
            _render_file_download_button(
                "Download alpha_labels.csv",
                labels_path,
                "text/csv",
                key="dl_ds_alpha_labels",
            )

        for title, img_rel in [
            ("Dataset Contact Sheet", "outputs/inspection/image_contact_sheet.png"),
            (
                "Preprocessing Before vs After",
                "outputs/inspection/preprocessing_before_after.png",
            ),
        ]:
            img_p = PROJECT_ROOT / img_rel
            if img_p.exists():
                st.subheader(title)
                st.image(str(img_p), width="stretch")

    # ------------------------------------------------------------------
    # 3. Image Upload & Preprocessing
    # ------------------------------------------------------------------
    elif selected == "3. Image Upload & Preprocessing":
        st.header("3. Image Upload & Preprocessing")
        uploaded = st.file_uploader(
            "Upload a medical image (JPG, PNG, TIFF, BMP)",
            type=["jpg", "jpeg", "png", "tif", "tiff", "bmp"],
        )

        st.markdown("Or load an existing dataset image for inspection:")
        manifest_df = _read_csv_if_exists(
            PROJECT_ROOT / "data" / "processed" / "preprocessing_manifest.csv"
        )
        if manifest_df is not None:
            chosen_id = st.selectbox(
                "Select sample image", manifest_df["image_id"].tolist()
            )
            if st.button("Load Selected Sample Image", key="btn_load_sample"):
                row = manifest_df[manifest_df["image_id"] == chosen_id].iloc[0]
                src_p = Path(row["original_path"])
                if src_p.exists():
                    img_arr = np.asarray(Image.open(src_p).convert("RGB"))
                    st.session_state["uploaded_image_np"] = img_arr
                    st.session_state["uploaded_image_name"] = f"{chosen_id} (original)"
                    for k in ("preprocessed_host_uint8", "pred_alpha", "emb_state", "atk_state", "ext_state"):
                        st.session_state.pop(k, None)
                else:
                    st.error(f"Sample image file missing: {src_p}")
        else:
            st.info("preprocessing_manifest.csv not found; upload an image above.")

        if uploaded is not None:
            file_sig = (uploaded.name, uploaded.size)
            if st.session_state.get("uploaded_file_sig") != file_sig:
                try:
                    pil_in = Image.open(uploaded).convert("RGB")
                    st.session_state["uploaded_image_np"] = np.asarray(
                        pil_in, dtype=np.uint8
                    )
                    st.session_state["uploaded_image_name"] = uploaded.name
                    st.session_state["uploaded_file_sig"] = file_sig
                    for k in ("preprocessed_host_uint8", "pred_alpha", "emb_state", "atk_state", "ext_state"):
                        st.session_state.pop(k, None)
                except Exception as exc:
                    st.error(f"Could not decode uploaded image: {exc}")

        if "uploaded_image_np" in st.session_state:
            img_np = st.session_state["uploaded_image_np"]
            c1, c2 = st.columns(2)
            with c1:
                st.image(
                    img_np,
                    caption=f"Input Image: {st.session_state['uploaded_image_name']}",
                    width="stretch",
                )
            with c2:
                try:
                    pp = preprocess_image(img_np, _build_preprocessing_config(cfg))
                    st.session_state["preprocessed_host_uint8"] = pp.image_uint8
                    st.image(
                        pp.image_uint8,
                        caption="Preprocessed 512x512 RGB",
                        width="stretch",
                    )
                    st.json(
                        {
                            "original_shape": list(pp.original_shape),
                            "border_cropped": pp.border_cropped,
                            "crop_box": list(pp.crop_box),
                            "padding": list(pp.padding),
                        }
                    )
                except Exception as exc:
                    st.error(f"Preprocessing error: {exc}")

    # ------------------------------------------------------------------
    # 4. Alpha Prediction (Explicit Run Button Only)
    # ------------------------------------------------------------------
    elif selected == "4. Alpha Prediction":
        st.header("4. Alpha Prediction")
        host_u8 = _get_preprocessed_host(cfg)
        if host_u8 is None:
            st.warning("Please upload or select a medical image in Section 3 first.")
            return

        st.image(
            host_u8,
            caption=f"Preprocessed Host ({st.session_state.get('uploaded_image_name', 'input')})",
            width=320,
        )

        if st.button("Run Alpha Prediction", type="primary", key="btn_run_alpha"):
            try:
                pipe = get_pipeline(model_choice)
                alpha, infer_sec = pipe.predict_alpha(host_u8)
                st.session_state["pred_alpha"] = float(alpha)
                st.session_state["pred_model_type"] = pipe.model_type
                st.session_state["pred_infer_ms"] = round(infer_sec * 1000.0, 4)
                st.session_state["pred_alpha_range"] = [pipe.alpha_min, pipe.alpha_max]
                st.success(f"Predicted alpha = {alpha:.6f} ({pipe.model_type})")
            except FileNotFoundError as exc:
                st.error(f"Trained model checkpoint missing: {exc}")
            except Exception as exc:
                st.error(f"Alpha prediction failed: {exc}")

        if "pred_alpha" in st.session_state:
            c1, c2, c3 = st.columns(3)
            c1.metric("Predicted Alpha", f"{st.session_state['pred_alpha']:.6f}")
            c2.metric("Model Used", st.session_state["pred_model_type"])
            c3.metric("Inference Time", f"{st.session_state['pred_infer_ms']:.2f} ms")
            pred_payload = json.dumps(
                {
                    "image_name": st.session_state.get("uploaded_image_name", "input"),
                    "model_type": st.session_state["pred_model_type"],
                    "predicted_alpha": st.session_state["pred_alpha"],
                    "alpha_range": st.session_state.get("pred_alpha_range", [0.03, 0.10]),
                    "inference_time_ms": st.session_state["pred_infer_ms"],
                },
                indent=2,
            )
            st.download_button(
                "Download Alpha Prediction JSON",
                data=pred_payload.encode("utf-8"),
                file_name="alpha_prediction.json",
                mime="application/json",
                key="dl_alpha_json",
            )
        else:
            st.info("Click **Run Alpha Prediction** to predict adaptive embedding strength.")

    # ------------------------------------------------------------------
    # 5. Watermark Embedding (Explicit Run Button Only)
    # ------------------------------------------------------------------
    elif selected == "5. Watermark Embedding":
        st.header("5. Watermark Embedding")
        host_u8 = _get_preprocessed_host(cfg)
        if host_u8 is None:
            st.warning("Please upload or select a medical image in Section 3 first.")
            return

        if "pred_alpha" not in st.session_state:
            st.warning(
                "No predicted alpha in session yet. Please run **4. Alpha Prediction** first."
            )
            return

        wm_path = PROJECT_ROOT / cfg["watermarking"]["watermark_path"]
        wm_size = tuple(int(x) for x in cfg["watermarking"]["watermark_size"])
        if not wm_path.exists():
            st.error(f"Reference watermark file is missing: {wm_path}")
            return

        alpha_val = float(st.session_state["pred_alpha"])
        st.info(
            f"Ready to embed 64x64 binary watermark using predicted alpha = `{alpha_val:.6f}` "
            f"({st.session_state.get('pred_model_type', model_choice)})."
        )

        if st.button("Run Watermark Embedding", type="primary", key="btn_run_embed"):
            try:
                wm_cfg = cfg["watermarking"]
                wm_bin = load_or_create_watermark(wm_path, target_size=wm_size)
                emb = embed_watermark(
                    host_uint8=host_u8,
                    watermark_binary=wm_bin,
                    alpha=alpha_val,
                    wavelet=str(wm_cfg["wavelet"]),
                    dwt_mode=str(wm_cfg["dwt_mode"]),
                )
                psnr_val = round(float(compute_psnr(host_u8, emb.watermarked_uint8)), 6)
                ssim_val = round(float(compute_ssim(host_u8, emb.watermarked_uint8)), 6)

                run_tag = datetime.now(timezone.utc).strftime("ui_%Y%m%d_%H%M%S")
                run_dir = RUNTIME_OUTPUTS_DIR / "inference" / run_tag
                run_dir.mkdir(parents=True, exist_ok=True)
                Image.fromarray(host_u8).save(run_dir / "preprocessed_host.png")
                Image.fromarray(emb.watermarked_uint8).save(run_dir / "watermarked_image.png")
                ctx_path = save_extraction_context(
                    emb.context, run_dir / "extraction_context.npz"
                )
                emb_summary: Dict[str, Any] = {
                    "run_id": run_tag,
                    "image_name": st.session_state.get("uploaded_image_name", "input"),
                    "model_type": st.session_state.get("pred_model_type", model_choice),
                    "alpha": round(alpha_val, 6),
                    "PSNR": psnr_val,
                    "SSIM": ssim_val,
                    "embedding_time_ms": round(emb.embedding_time_sec * 1000.0, 4),
                    "extraction_context_path": str(ctx_path),
                }
                with (run_dir / "embedding_summary.json").open("w", encoding="utf-8") as handle:
                    json.dump(emb_summary, handle, indent=2)

                st.session_state["emb_state"] = {
                    "host_uint8": host_u8,
                    "watermarked_uint8": emb.watermarked_uint8,
                    "watermark_binary": wm_bin,
                    "context": emb.context,
                    "alpha": alpha_val,
                    "psnr": psnr_val,
                    "ssim": ssim_val,
                    "embedding_ms": round(emb.embedding_time_sec * 1000.0, 4),
                    "run_dir": str(run_dir),
                    "summary": emb_summary,
                }
                # Clear downstream attack/extraction states from any previous embedding
                st.session_state.pop("atk_state", None)
                st.session_state.pop("ext_state", None)
                st.success(f"Watermark embedded successfully (PSNR={psnr_val:.2f} dB, SSIM={ssim_val:.5f}).")
            except Exception as exc:
                st.error(f"Watermark embedding failed: {exc}")

        if "emb_state" in st.session_state:
            es = st.session_state["emb_state"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Alpha Used", f"{es['alpha']:.6f}")
            m2.metric("PSNR", f"{es['psnr']:.2f} dB")
            m3.metric("SSIM", f"{es['ssim']:.5f}")
            m4.metric("Embedding Time", f"{es['embedding_ms']:.2f} ms")

            c1, c2 = st.columns(2)
            c1.image(es["host_uint8"], caption="Preprocessed Host (512x512)", width="stretch")
            c2.image(es["watermarked_uint8"], caption=f"Watermarked Image (alpha={es['alpha']:.5f})", width="stretch")

            d1, d2, d3 = st.columns(3)
            with d1:
                st.download_button(
                    "Download Watermarked Image (PNG)",
                    data=_array_to_png_bytes(es["watermarked_uint8"]),
                    file_name="watermarked_image.png",
                    mime="image/png",
                    key="dl_watermarked_png",
                )
            with d2:
                st.download_button(
                    "Download Extraction Metadata (.npz)",
                    data=_context_to_npz_bytes(es["context"]),
                    file_name="extraction_context.npz",
                    mime="application/octet-stream",
                    key="dl_context_npz",
                )
            with d3:
                st.download_button(
                    "Download Embedding Metrics (JSON)",
                    data=json.dumps(es["summary"], indent=2).encode("utf-8"),
                    file_name="embedding_metrics.json",
                    mime="application/json",
                    key="dl_embed_metrics_json",
                )
        else:
            st.info("Click **Run Watermark Embedding** to embed the watermark.")

    # ------------------------------------------------------------------
    # 6. Watermark Extraction (Explicit Run Button Only)
    # ------------------------------------------------------------------
    elif selected == "6. Watermark Extraction":
        st.header("6. Watermark Extraction")

        source_mode = st.radio(
            "Extraction Source",
            options=["Current Session Image & Context", "Upload Image & Saved Metadata (.npz)"],
            horizontal=True,
        )

        target_img_u8 = None
        target_context = None
        attack_label = "no_attack (none)"

        if source_mode == "Current Session Image & Context":
            if "emb_state" not in st.session_state:
                st.warning(
                    "No watermarked image or extraction metadata found in current session. "
                    "Run **5. Watermark Embedding** first, or switch to **Upload Image & Saved Metadata (.npz)**."
                )
            else:
                es = st.session_state["emb_state"]
                target_context = es["context"]
                if "atk_state" in st.session_state:
                    target_img_u8 = st.session_state["atk_state"]["attacked_uint8"]
                    attack_label = st.session_state["atk_state"]["attack_label"]
                else:
                    target_img_u8 = es["watermarked_uint8"]
                st.info(f"Target image ready for extraction (`{attack_label}`).")
        else:
            up_wm_img = st.file_uploader(
                "Upload Watermarked / Attacked Image (PNG/JPG)",
                type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
                key="up_extract_img",
            )
            up_ctx = st.file_uploader(
                "Upload Extraction Metadata (extraction_context.npz)",
                type=["npz"],
                key="up_extract_ctx",
            )
            if up_wm_img is not None:
                try:
                    target_img_u8 = np.asarray(Image.open(up_wm_img).convert("RGB"), dtype=np.uint8)
                except Exception as exc:
                    st.error(f"Could not decode uploaded watermarked image: {exc}")
            if up_ctx is not None:
                try:
                    target_context = _load_context_from_bytes(up_ctx.getvalue())
                    attack_label = "uploaded_image"
                except Exception as exc:
                    st.error(f"Invalid extraction metadata file: {exc}")

        if st.button("Run Watermark Extraction", type="primary", key="btn_run_extract"):
            if target_img_u8 is None:
                st.error("Missing watermarked/attacked image for extraction.")
            elif target_context is None:
                st.error(
                    "Missing non-blind extraction metadata (`WatermarkExtractionContext`). "
                    "Embed a watermark in Section 5 or upload `extraction_context.npz`."
                )
            else:
                try:
                    threshold = float(cfg["watermarking"]["extraction_threshold"])
                    ext = extract_watermark(
                        target_img_u8,
                        target_context,
                        threshold=threshold,
                    )
                    wm_path = PROJECT_ROOT / cfg["watermarking"]["watermark_path"]
                    wm_size = tuple(int(x) for x in cfg["watermarking"]["watermark_size"])
                    nc_val = None
                    ber_val = None
                    ref_wm = None
                    if wm_path.exists():
                        ref_wm = load_or_create_watermark(wm_path, target_size=wm_size)
                        nc_val = round(float(compute_nc(ref_wm, ext.extracted_binary)), 6)
                        ber_val = round(float(compute_ber(ref_wm, ext.extracted_binary)), 6)

                    ext_ms = round(ext.extraction_time_sec * 1000.0, 4)
                    es = st.session_state.get("emb_state")
                    psnr_val = es["psnr"] if es else None
                    ssim_val = es["ssim"] if es else None

                    ext_summary = {
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "image_name": st.session_state.get("uploaded_image_name", "uploaded"),
                        "model_type": st.session_state.get("pred_model_type", model_choice),
                        "predicted_alpha": round(float(target_context.alpha), 6),
                        "attack": attack_label,
                        "PSNR": psnr_val,
                        "SSIM": ssim_val,
                        "NC": nc_val,
                        "BER": ber_val,
                        "inference_ms": st.session_state.get("pred_infer_ms"),
                        "embedding_ms": es["embedding_ms"] if es else None,
                        "extraction_ms": ext_ms,
                    }
                    _append_interactive_history(ext_summary)

                    if es and Path(es["run_dir"]).exists():
                        rdir = Path(es["run_dir"])
                        save_watermark_png(ext.extracted_binary, rdir / "extracted_watermark.png")
                        with (rdir / "extraction_summary.json").open("w", encoding="utf-8") as handle:
                            json.dump(ext_summary, handle, indent=2)

                    st.session_state["ext_state"] = {
                        "extracted_binary": ext.extracted_binary,
                        "ref_wm": ref_wm,
                        "nc": nc_val,
                        "ber": ber_val,
                        "extraction_ms": ext_ms,
                        "attack_label": attack_label,
                        "summary": ext_summary,
                    }
                    st.success("Watermark extraction complete.")
                except Exception as exc:
                    st.error(f"Watermark extraction failed: {exc}")

        if "ext_state" in st.session_state:
            xs = st.session_state["ext_state"]
            m1, m2, m3 = st.columns(3)
            m1.metric("NC", f"{xs['nc']:.5f}" if xs["nc"] is not None else "N/A")
            m2.metric("BER", f"{xs['ber']:.5f}" if xs["ber"] is not None else "N/A")
            m3.metric("Extraction Time", f"{xs['extraction_ms']:.2f} ms")

            c1, c2 = st.columns(2)
            if xs["ref_wm"] is not None:
                c1.image(
                    (xs["ref_wm"] * 255).astype(np.uint8),
                    caption="Reference Watermark (64x64)",
                    width=200,
                )
            c2.image(
                (xs["extracted_binary"] * 255).astype(np.uint8),
                caption=f"Extracted Watermark ({xs['attack_label']})",
                width=200,
            )

            d1, d2 = st.columns(2)
            with d1:
                st.download_button(
                    "Download Extracted Watermark (PNG)",
                    data=_binary_watermark_to_png_bytes(xs["extracted_binary"]),
                    file_name="extracted_watermark.png",
                    mime="image/png",
                    key="dl_extracted_wm_png",
                )
            with d2:
                st.download_button(
                    "Download Extraction Metrics (JSON)",
                    data=json.dumps(xs["summary"], indent=2).encode("utf-8"),
                    file_name="extraction_metrics.json",
                    mime="application/json",
                    key="dl_extract_metrics_json",
                )
        else:
            st.info("Click **Run Watermark Extraction** to extract the watermark.")

    # ------------------------------------------------------------------
    # 7. Attack Simulation (Explicit Run Button Only)
    # ------------------------------------------------------------------
    elif selected == "7. Attack Simulation":
        st.header("7. Attack Simulation")
        if "emb_state" not in st.session_state:
            st.warning(
                "No watermarked image in session. Please run **5. Watermark Embedding** first."
            )
            return

        es = st.session_state["emb_state"]
        col_ctrl1, col_ctrl2 = st.columns(2)
        with col_ctrl1:
            attack_type = st.selectbox(
                "Select Distortion Attack",
                [
                    "no_attack",
                    "jpeg_compression",
                    "gaussian_noise",
                    "salt_and_pepper",
                    "median_filter",
                    "gaussian_blur",
                ],
                index=1,
            )
        with col_ctrl2:
            params: dict = {}
            severity = "none"
            if attack_type == "jpeg_compression":
                q = st.slider("JPEG Quality", 20, 95, 75)
                params = {"quality": int(q)}
                severity = f"q{q}"
            elif attack_type == "gaussian_noise":
                sigma = st.slider("Gaussian Noise Sigma", 1.0, 25.0, 5.0, step=0.5)
                params = {"sigma": float(sigma), "seed": 42}
                severity = f"sigma{sigma}"
            elif attack_type == "salt_and_pepper":
                amt = st.slider(
                    "Impulse Noise Density",
                    0.001,
                    0.05,
                    0.005,
                    step=0.001,
                    format="%.3f",
                )
                params = {"amount": float(amt), "seed": 42}
                severity = f"p{amt:.3f}"
            elif attack_type == "median_filter":
                ksize = st.selectbox("Median Kernel Size", [3, 5])
                params = {"ksize": int(ksize)}
                severity = f"k{ksize}"
            elif attack_type == "gaussian_blur":
                ksize = st.selectbox("Gaussian Blur Kernel", [3, 5])
                sigma_b = st.slider("Blur Sigma", 0.3, 2.5, 0.8, step=0.1)
                params = {"ksize": int(ksize), "sigma": float(sigma_b)}
                severity = f"k{ksize}_s{sigma_b:.1f}"

        if st.button("Run Attack Simulation", type="primary", key="btn_run_attack"):
            try:
                spec = AttackSpec(
                    attack_type=attack_type,
                    severity_label=severity,
                    params=params,
                )
                attacked_u8 = apply_attack(es["watermarked_uint8"], spec)
                atk_label = f"{attack_type} ({severity})"
                psnr_atk = round(
                    float(compute_psnr(es["watermarked_uint8"], attacked_u8)), 6
                )
                ssim_atk = round(
                    float(compute_ssim(es["watermarked_uint8"], attacked_u8)), 6
                )

                if Path(es["run_dir"]).exists():
                    Image.fromarray(attacked_u8).save(
                        Path(es["run_dir"]) / "attacked_image.png"
                    )

                st.session_state["atk_state"] = {
                    "attacked_uint8": attacked_u8,
                    "attack_label": atk_label,
                    "psnr_vs_watermarked": psnr_atk,
                    "ssim_vs_watermarked": ssim_atk,
                }
                st.success(
                    f"Applied `{atk_label}`. Go to **6. Watermark Extraction** and click **Run Watermark Extraction** to test recovery."
                )
            except Exception as exc:
                st.error(f"Attack simulation failed: {exc}")

        if "atk_state" in st.session_state:
            aks = st.session_state["atk_state"]
            m1, m2, m3 = st.columns(3)
            m1.metric("Applied Attack", aks["attack_label"])
            m2.metric("Distortion PSNR", f"{aks['psnr_vs_watermarked']:.2f} dB")
            m3.metric("Distortion SSIM", f"{aks['ssim_vs_watermarked']:.5f}")

            c1, c2 = st.columns(2)
            c1.image(
                es["watermarked_uint8"],
                caption="Watermarked Image (Unattacked)",
                width="stretch",
            )
            c2.image(
                aks["attacked_uint8"],
                caption=f"Attacked Image: {aks['attack_label']}",
                width="stretch",
            )
            st.download_button(
                "Download Attacked Image (PNG)",
                data=_array_to_png_bytes(aks["attacked_uint8"]),
                file_name="attacked_image.png",
                mime="image/png",
                key="dl_attacked_png",
            )
        else:
            st.info("Select attack parameters and click **Run Attack Simulation**.")

    # ------------------------------------------------------------------
    # 8. Evaluation Metrics
    # ------------------------------------------------------------------
    elif selected == "8. Evaluation Metrics":
        st.header("8. Model Training & Evaluation Metrics")
        res_eval_path = PROJECT_ROOT / "outputs" / "metrics" / "resnet18_evaluation.json"
        xgb_eval_path = PROJECT_ROOT / "outputs" / "metrics" / "xgboost_evaluation.json"
        res_folds_path = PROJECT_ROOT / "outputs" / "experiments" / "resnet18_fold_metrics.csv"
        xgb_folds_path = PROJECT_ROOT / "outputs" / "experiments" / "xgboost_fold_metrics.csv"

        res_eval = _read_json_if_exists(res_eval_path)
        xgb_eval = _read_json_if_exists(xgb_eval_path)
        res_folds = _read_csv_if_exists(res_folds_path)
        xgb_folds = _read_csv_if_exists(xgb_folds_path)

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("ResNet18 Regression (5-Fold CV OOF)")
            if res_eval:
                st.json(res_eval)
                _render_file_download_button(
                    "Download ResNet18 Evaluation JSON",
                    res_eval_path,
                    "application/json",
                    key="dl_res_eval_json",
                )
            else:
                st.info("resnet18_evaluation.json not found.")
            if res_folds is not None:
                st.dataframe(res_folds, width="stretch")
                _render_file_download_button(
                    "Download ResNet18 Fold Metrics CSV",
                    res_folds_path,
                    "text/csv",
                    key="dl_res_folds_csv",
                )
        with c2:
            st.subheader("XGBoost Regressor (5-Fold CV OOF)")
            if xgb_eval:
                st.json(xgb_eval)
                _render_file_download_button(
                    "Download XGBoost Evaluation JSON",
                    xgb_eval_path,
                    "application/json",
                    key="dl_xgb_eval_json",
                )
            else:
                st.info("xgboost_evaluation.json not found.")
            if xgb_folds is not None:
                st.dataframe(xgb_folds, width="stretch")
                _render_file_download_button(
                    "Download XGBoost Fold Metrics CSV",
                    xgb_folds_path,
                    "text/csv",
                    key="dl_xgb_folds_csv",
                )

        graph_list = [
            ("ResNet18 Training & Validation Loss", "outputs/graphs/resnet18_loss_curves.png"),
            ("CV Fold Performance (MAE & RMSE)", "outputs/graphs/cv_fold_performance.png"),
            ("ResNet18 Actual vs Predicted Alpha", "outputs/graphs/resnet18_actual_vs_predicted.png"),
            ("ResNet18 Residual Diagnostics", "outputs/graphs/resnet18_residuals.png"),
            ("XGBoost Actual vs Predicted Alpha", "outputs/graphs/xgboost_actual_vs_predicted.png"),
            ("XGBoost Residual Diagnostics", "outputs/graphs/xgboost_residuals.png"),
            ("XGBoost Feature Importance", "outputs/graphs/xgboost_feature_importance.png"),
        ]
        for title, rel in graph_list:
            p = PROJECT_ROOT / rel
            if p.exists():
                st.subheader(title)
                st.image(str(p), width="stretch")

    # ------------------------------------------------------------------
    # 9. Model Comparison
    # ------------------------------------------------------------------
    elif selected == "9. Model Comparison":
        st.header("9. Research Comparison: Fixed-Alpha vs ResNet18 vs XGBoost")
        comp_path = PROJECT_ROOT / "outputs" / "experiments" / "model_comparison_summary.csv"
        atk_path = PROJECT_ROOT / "outputs" / "experiments" / "model_comparison_per_attack.csv"
        comp_df = _read_csv_if_exists(comp_path)
        atk_df = _read_csv_if_exists(atk_path)

        if comp_df is not None:
            st.subheader("Summary Comparison Table (N=45 Images, Leakage-Free OOF)")
            st.dataframe(comp_df, width="stretch")
            _render_file_download_button(
                "Download model_comparison_summary.csv",
                comp_path,
                "text/csv",
                key="dl_comp_summary_csv",
            )
        else:
            st.warning("Run `main.py --step compare` to generate model_comparison_summary.csv.")

        for title, rel in [
            (
                "Imperceptibility & Robustness Comparison",
                "outputs/graphs/comparison_imperceptibility_robustness.png",
            ),
            (
                "Per-Attack NC Comparison",
                "outputs/graphs/comparison_per_attack_nc.png",
            ),
            (
                "Alpha Prediction Error & Efficiency",
                "outputs/graphs/comparison_efficiency_and_alpha_error.png",
            ),
        ]:
            p = PROJECT_ROOT / rel
            if p.exists():
                st.subheader(title)
                st.image(str(p), width="stretch")

        if atk_df is not None:
            st.subheader("Per-Attack Breakdown")
            st.dataframe(atk_df, width="stretch")
            _render_file_download_button(
                "Download model_comparison_per_attack.csv",
                atk_path,
                "text/csv",
                key="dl_comp_attack_csv",
            )

    # ------------------------------------------------------------------
    # 10. Experiment History
    # ------------------------------------------------------------------
    elif selected == "10. Experiment History":
        st.header("10. Experiment History")
        st.subheader("Interactive Streamlit Inference Runs")
        hist_path = RUNTIME_OUTPUTS_DIR / "experiments" / "streamlit_experiment_history.csv"
        st_hist = _read_csv_if_exists(hist_path)
        if st_hist is not None:
            st.dataframe(st_hist.iloc[::-1], width="stretch")
            _render_file_download_button(
                "Download Interactive Experiment History CSV",
                hist_path,
                "text/csv",
                key="dl_st_history_csv",
            )
        else:
            st.info(
                "No interactive runs recorded yet. Run Section 4 -> 5 -> 6 to log an experiment."
            )

        st.subheader("Step 2 Alpha Sweep Summary (`alpha_labels.csv`)")
        lbl_path = PROJECT_ROOT / "outputs" / "experiments" / "alpha_labels.csv"
        lbl_df = _read_csv_if_exists(lbl_path)
        if lbl_df is not None:
            st.dataframe(lbl_df, width="stretch")
            _render_file_download_button(
                "Download Experimental alpha_labels.csv",
                lbl_path,
                "text/csv",
                key="dl_hist_alpha_labels_csv",
            )

        st.subheader("Alpha Sweep Tradeoff Curves")
        c1, c2 = st.columns(2)
        for col, title, rel in [
            (c1, "Alpha vs PSNR", "outputs/graphs/alpha_vs_psnr.png"),
            (c2, "Alpha vs NC", "outputs/graphs/alpha_vs_nc.png"),
        ]:
            p = PROJECT_ROOT / rel
            if p.exists():
                col.image(str(p), caption=title, width="stretch")


if __name__ == "__main__":
    main()
