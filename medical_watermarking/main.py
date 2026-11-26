"""CLI entrypoint for Step 1 (dataset/preprocessing) and Step 2 (DWT-Schur-SVD & alpha labels)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

import pandas as pd

from src.attacks.simulator import AttackSpec
from src.dataset.discovery import discover_dataset
from src.dataset.inspector import inspect_dataset
from src.dataset.splitter import create_data_splits
from src.label_generation.alpha_sweep import (
    OptimizationConfig,
    generate_optimal_alpha_labels,
    run_alpha_sweep,
)
from src.preprocessing.pipeline import (
    PreprocessingConfig,
    load_medical_image,
    run_preprocessing_pipeline,
)
from src.utils.config import get_project_root, load_config
from src.visualization.plots import (
    generate_contact_sheet,
    generate_dimensions_distribution_plot,
    generate_preprocessing_comparisons,
)
from src.visualization.watermark_plots import (
    generate_alpha_sweep_graphs,
    generate_attack_recovery_graph,
)
from src.watermarking.dwt_schur_svd import (
    _extract_luminance_and_chroma,
    embed_watermark,
    extract_watermark,
    verify_decompositions,
)
from src.watermarking.watermark import load_or_create_watermark
from src.metrics.quality import compute_ber, compute_nc, compute_psnr, compute_ssim


def verify_environment() -> dict:
    """Verify required scientific/ML packages and detect CUDA availability."""
    import cv2
    import matplotlib
    import numpy
    import pandas
    import pywt
    import scipy
    import skimage
    import sklearn
    import torch
    import xgboost

    cuda_available = bool(torch.cuda.is_available())
    device_count = int(torch.cuda.device_count()) if cuda_available else 0
    device_names = (
        [torch.cuda.get_device_name(i) for i in range(device_count)]
        if cuda_available
        else []
    )

    info = {
        "python_version": sys.version.split()[0],
        "packages": {
            "torch": torch.__version__,
            "opencv": cv2.__version__,
            "numpy": numpy.__version__,
            "scipy": scipy.__version__,
            "PyWavelets": pywt.__version__,
            "scikit-image": skimage.__version__,
            "scikit-learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "matplotlib": matplotlib.__version__,
            "pandas": pandas.__version__,
        },
        "cuda_available": cuda_available,
        "cuda_device_count": device_count,
        "cuda_devices": device_names,
    }
    print(json.dumps(info, indent=2))
    return info


def run_step1_pipeline(
    config_path: str | None = None,
    dataset_dir: str | None = None,
    run_inspect: bool = True,
    run_preprocess: bool = True,
    run_split: bool = True,
) -> int:
    """Execute dataset discovery, inspection, preprocessing, and splitting."""
    project_root = get_project_root()
    cfg = load_config(config_path)

    ds_cfg = cfg["dataset"]
    discovery = discover_dataset(
        project_root=project_root,
        search_roots=ds_cfg["search_roots"],
        excluded_dirs=ds_cfg["excluded_dirs"],
        supported_extensions=ds_cfg["supported_extensions"],
        explicit_dataset_dir=dataset_dir,
    )

    if discovery.requires_user_confirmation or discovery.selected_root is None:
        print(discovery.message)
        return 2

    print(discovery.message)

    inspection_dir = project_root / "outputs" / "inspection"
    metadata_dir = project_root / "data" / "metadata"
    processed_dir = project_root / "data" / "processed"
    splits_dir = project_root / "data" / "splits"

    inspection_df, report = inspect_dataset(
        images=discovery.images,
        dataset_root=discovery.selected_root,
        output_dir=inspection_dir,
        metadata_dir=metadata_dir,
        near_dup_threshold=int(ds_cfg["near_duplicate_hamming_threshold"]),
        min_recommended_images=int(ds_cfg["min_recommended_images"]),
    )

    if run_inspect:
        generate_contact_sheet(
            inspection_df,
            inspection_dir / "image_contact_sheet.png",
        )
        generate_dimensions_distribution_plot(
            inspection_df,
            inspection_dir / "image_dimensions_distribution.png",
        )
        print("Inspection summary:")
        print(json.dumps(report, indent=2))

    if not run_preprocess and not run_split:
        return 0

    pp_cfg_raw = cfg["preprocessing"]
    pp_cfg = PreprocessingConfig(
        target_size=tuple(pp_cfg_raw["target_size"]),
        preserve_aspect_ratio=bool(pp_cfg_raw["preserve_aspect_ratio"]),
        pad_value=int(pp_cfg_raw["pad_value"]),
        border_crop_enabled=bool(pp_cfg_raw["border_crop_enabled"]),
        border_intensity_threshold=int(pp_cfg_raw["border_intensity_threshold"]),
        border_margin_px=int(pp_cfg_raw["border_margin_px"]),
        min_retained_area_ratio=float(pp_cfg_raw["min_retained_area_ratio"]),
        normalization=str(pp_cfg_raw["normalization"]),
        output_format=str(pp_cfg_raw["output_format"]),
    )

    manifest_df = run_preprocessing_pipeline(
        inspection_df=inspection_df,
        processed_dir=processed_dir,
        config=pp_cfg,
    )
    comp_fig = generate_preprocessing_comparisons(
        manifest_df=manifest_df,
        output_dir=inspection_dir,
    )
    print(f"Preprocessed {len(manifest_df)} images -> {processed_dir / 'images'}")
    print(f"Before/after comparison figure -> {comp_fig}")

    if run_split:
        sp_cfg = cfg["splitting"]
        _, split_summary = create_data_splits(
            manifest_df=manifest_df,
            splits_dir=splits_dir,
            train_ratio=float(sp_cfg["train_ratio"]),
            val_ratio=float(sp_cfg["val_ratio"]),
            test_ratio=float(sp_cfg["test_ratio"]),
            n_folds=int(sp_cfg["n_folds"]),
            seed=int(sp_cfg["random_seed"]),
            patient_identifiers_available=bool(
                report["patient_and_grouping_info"]["patient_identifiers_available"]
            ),
        )
        print("Split summary:")
        print(json.dumps(split_summary, indent=2))

    return 0


def run_step2_pipeline(config_path: str | None = None) -> int:
    """Execute DWT-Schur-SVD verification, alpha sweep, graphs, and alpha_labels.csv generation."""
    project_root = get_project_root()
    cfg = load_config(config_path)

    manifest_path = project_root / "data" / "processed" / "preprocessing_manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Preprocessed manifest not found at {manifest_path}. Run Step 1 first."
        )
    manifest_df = pd.read_csv(manifest_path)

    wm_cfg = cfg["watermarking"]
    wm_path = project_root / wm_cfg["watermark_path"]
    wm_size = tuple(int(x) for x in wm_cfg["watermark_size"])
    watermark_bin = load_or_create_watermark(wm_path, target_size=wm_size)
    print(f"Watermark ready ({wm_size}) at {wm_path}")

    # Verify numerical accuracy of DWT, Schur, SVD, and ideal no-attack extraction
    sample_host = load_medical_image(manifest_df.iloc[0]["processed_path"])
    sample_y, _, _ = _extract_luminance_and_chroma(sample_host)
    decomp_errors = verify_decompositions(
        sample_y,
        wavelet=str(wm_cfg["wavelet"]),
        mode=str(wm_cfg["dwt_mode"]),
    )
    sample_emb = embed_watermark(
        sample_host,
        watermark_bin,
        alpha=0.10,
        wavelet=str(wm_cfg["wavelet"]),
        dwt_mode=str(wm_cfg["dwt_mode"]),
    )
    ideal_ext_float = extract_watermark(sample_emb.watermarked_y_float, sample_emb.context)
    ideal_ext_u8 = extract_watermark(sample_emb.watermarked_uint8, sample_emb.context)
    verification_report = {
        "decomposition_errors": decomp_errors,
        "ideal_no_attack_float": {
            "NC": compute_nc(watermark_bin, ideal_ext_float.extracted_binary),
            "BER": compute_ber(watermark_bin, ideal_ext_float.extracted_binary),
        },
        "ideal_no_attack_uint8": {
            "PSNR": compute_psnr(sample_host, sample_emb.watermarked_uint8),
            "SSIM": compute_ssim(sample_host, sample_emb.watermarked_uint8),
            "NC": compute_nc(watermark_bin, ideal_ext_u8.extracted_binary),
            "BER": compute_ber(watermark_bin, ideal_ext_u8.extracted_binary),
        },
    }
    print("Watermarking mathematical verification:")
    print(json.dumps(verification_report, indent=2))

    experiments_dir = project_root / "outputs" / "experiments"
    graphs_dir = project_root / "outputs" / "graphs"
    metrics_dir = project_root / "outputs" / "metrics"
    metadata_dir = project_root / "data" / "metadata"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    with (metrics_dir / "watermark_verification.json").open("w", encoding="utf-8") as handle:
        json.dump(verification_report, handle, indent=2)

    sweep_cfg = cfg["alpha_sweep"]
    alphas: List[float] = [float(a) for a in sweep_cfg["alphas"]]
    attack_specs = [
        AttackSpec(
            attack_type=str(a["attack_type"]),
            severity_label=str(a["severity_label"]),
            params=dict(a.get("params", {})),
        )
        for a in sweep_cfg["attacks"]
    ]

    sweep_df, exp_id = run_alpha_sweep(
        manifest_df=manifest_df,
        watermark_binary=watermark_bin,
        alphas=alphas,
        attack_specs=attack_specs,
        output_dir=experiments_dir,
        wavelet=str(wm_cfg["wavelet"]),
        dwt_mode=str(wm_cfg["dwt_mode"]),
    )
    print(f"Alpha sweep complete: {len(sweep_df)} evaluation rows (experiment_id={exp_id})")

    generate_alpha_sweep_graphs(sweep_df=sweep_df, graphs_dir=graphs_dir)
    generate_attack_recovery_graph(
        sample_image_path=manifest_df.iloc[0]["processed_path"],
        watermark_binary=watermark_bin,
        attack_specs=attack_specs,
        alphas_to_show=[0.03, 0.10, 0.25],
        output_path=graphs_dir / "attack_recovery_grid.png",
        wavelet=str(wm_cfg["wavelet"]),
        dwt_mode=str(wm_cfg["dwt_mode"]),
    )

    opt_raw = cfg["alpha_optimization"]
    opt_cfg = OptimizationConfig(
        psnr_min_db=float(opt_raw["psnr_min_db"]),
        psnr_ref_db=float(opt_raw["psnr_ref_db"]),
        ssim_min=float(opt_raw["ssim_min"]),
        ssim_floor=float(opt_raw["ssim_floor"]),
        nc_min=float(opt_raw["nc_min"]),
        ber_max=float(opt_raw["ber_max"]),
        weight_robustness=float(opt_raw["weight_robustness"]),
        weight_psnr=float(opt_raw["weight_psnr"]),
        weight_ssim=float(opt_raw["weight_ssim"]),
    )

    _, labels_summary = generate_optimal_alpha_labels(
        sweep_df=sweep_df,
        opt_cfg=opt_cfg,
        experiment_id=exp_id,
        metadata_dir=metadata_dir,
        experiments_dir=experiments_dir,
    )
    print("Optimal alpha labels summary:")
    print(json.dumps(labels_summary, indent=2))
    return 0


def run_step3_pipeline(config_path: str | None = None) -> int:
    """Execute ResNet18 regression CV, XGBoost baseline CV, and evaluation visualizations."""
    from src.training.resnet_trainer import ResNetTrainingConfig, train_resnet18_cv
    from src.training.xgboost_trainer import XGBoostTrainingConfig, train_xgboost_cv
    from src.visualization.model_plots import (
        plot_actual_vs_predicted_and_residuals,
        plot_fold_performance,
        plot_resnet_loss_curves,
        plot_xgboost_feature_importance,
    )

    project_root = get_project_root()
    cfg = load_config(config_path)

    mod_cfg = cfg["modeling"]
    labels_path = project_root / mod_cfg["alpha_labels_path"]
    folds_path = project_root / mod_cfg["cv_folds_path"]
    if not labels_path.exists() or not folds_path.exists():
        raise FileNotFoundError(
            "Required alpha_labels.csv or cv_folds.csv not found. Run Step 1 & Step 2 first."
        )

    labels_df = pd.read_csv(labels_path)
    folds_df = pd.read_csv(folds_path)

    checkpoints_dir = project_root / "models" / "checkpoints"
    experiments_dir = project_root / "outputs" / "experiments"
    metrics_dir = project_root / "outputs" / "metrics"
    graphs_dir = project_root / "outputs" / "graphs"

    r_raw = cfg["resnet18"]
    r_cfg = ResNetTrainingConfig(
        alpha_min=float(mod_cfg["alpha_min"]),
        alpha_max=float(mod_cfg["alpha_max"]),
        in_channels=int(mod_cfg["in_channels"]),
        input_size=(int(r_raw["input_size"][0]), int(r_raw["input_size"][1])),
        pretrained=bool(r_raw["pretrained"]),
        allow_download=bool(r_raw["allow_download"]),
        dropout=float(r_raw["dropout"]),
        hidden_dim=int(r_raw["hidden_dim"]),
        freeze_epochs=int(r_raw["freeze_epochs"]),
        total_epochs=int(r_raw["total_epochs"]),
        batch_size=int(r_raw["batch_size"]),
        head_lr=float(r_raw["head_lr"]),
        finetune_backbone_lr=float(r_raw["finetune_backbone_lr"]),
        finetune_head_lr=float(r_raw["finetune_head_lr"]),
        weight_decay=float(r_raw["weight_decay"]),
        loss=str(r_raw["loss"]),
        smooth_l1_beta=float(r_raw["smooth_l1_beta"]),
        early_stopping_patience=int(r_raw["early_stopping_patience"]),
        lr_scheduler_patience=int(r_raw["lr_scheduler_patience"]),
        lr_scheduler_factor=float(r_raw["lr_scheduler_factor"]),
        seed=int(r_raw["seed"]),
    )

    print("Training ResNet18 Regression (5-fold StratifiedGroupKFold CV)...")
    resnet_summary = train_resnet18_cv(
        labels_df=labels_df,
        folds_df=folds_df,
        checkpoints_dir=checkpoints_dir,
        experiments_dir=experiments_dir,
        metrics_dir=metrics_dir,
        config=r_cfg,
    )
    print("ResNet18 CV evaluation summary:")
    print(json.dumps(resnet_summary, indent=2))

    x_raw = cfg["xgboost"]
    x_cfg = XGBoostTrainingConfig(
        alpha_min=float(mod_cfg["alpha_min"]),
        alpha_max=float(mod_cfg["alpha_max"]),
        n_estimators=int(x_raw["n_estimators"]),
        max_depth=int(x_raw["max_depth"]),
        learning_rate=float(x_raw["learning_rate"]),
        subsample=float(x_raw["subsample"]),
        colsample_bytree=float(x_raw["colsample_bytree"]),
        min_child_weight=int(x_raw["min_child_weight"]),
        reg_alpha=float(x_raw["reg_alpha"]),
        reg_lambda=float(x_raw["reg_lambda"]),
        random_state=int(x_raw["random_state"]),
    )

    print("Training standalone XGBoost Regressor baseline (5-fold CV)...")
    xgb_summary = train_xgboost_cv(
        labels_df=labels_df,
        folds_df=folds_df,
        checkpoints_dir=checkpoints_dir,
        experiments_dir=experiments_dir,
        metrics_dir=metrics_dir,
        config=x_cfg,
    )
    print("XGBoost CV evaluation summary:")
    print(json.dumps(xgb_summary, indent=2))

    # Generate diagnostic & evaluation plots
    history_df = pd.read_csv(experiments_dir / "resnet18_training_history.csv")
    resnet_folds_df = pd.read_csv(experiments_dir / "resnet18_fold_metrics.csv")
    resnet_oof_df = pd.read_csv(experiments_dir / "resnet18_oof_predictions.csv")
    xgb_folds_df = pd.read_csv(experiments_dir / "xgboost_fold_metrics.csv")
    xgb_oof_df = pd.read_csv(experiments_dir / "xgboost_oof_predictions.csv")
    xgb_imp_df = pd.read_csv(experiments_dir / "xgboost_feature_importance.csv")

    plot_resnet_loss_curves(history_df, graphs_dir / "resnet18_loss_curves.png")
    plot_actual_vs_predicted_and_residuals(
        resnet_oof_df,
        "ResNet18 Regression",
        graphs_dir / "resnet18_actual_vs_predicted.png",
        graphs_dir / "resnet18_residuals.png",
    )
    plot_actual_vs_predicted_and_residuals(
        xgb_oof_df,
        "XGBoost Regressor",
        graphs_dir / "xgboost_actual_vs_predicted.png",
        graphs_dir / "xgboost_residuals.png",
    )
    plot_fold_performance(
        resnet_folds_df,
        xgb_folds_df,
        graphs_dir / "cv_fold_performance.png",
    )
    plot_xgboost_feature_importance(
        xgb_imp_df,
        graphs_dir / "xgboost_feature_importance.png",
    )
    return 0


def run_comparison_pipeline(config_path: str | None = None) -> int:
    """Compare Fixed-Alpha, ResNet18 Adaptive, and XGBoost Adaptive watermarking."""
    from src.training.comparison import run_research_comparison
    from src.visualization.model_plots import plot_research_comparison_graphs

    project_root = get_project_root()
    cfg = load_config(config_path)

    manifest_df = pd.read_csv(
        project_root / "data" / "processed" / "preprocessing_manifest.csv"
    )
    labels_df = pd.read_csv(project_root / cfg["modeling"]["alpha_labels_path"])
    experiments_dir = project_root / "outputs" / "experiments"
    metrics_dir = project_root / "outputs" / "metrics"
    graphs_dir = project_root / "outputs" / "graphs"
    checkpoints_dir = project_root / "models" / "checkpoints"

    resnet_oof_df = pd.read_csv(experiments_dir / "resnet18_oof_predictions.csv")
    xgb_oof_df = pd.read_csv(experiments_dir / "xgboost_oof_predictions.csv")

    wm_cfg = cfg["watermarking"]
    attack_specs = [
        AttackSpec(
            attack_type=str(a["attack_type"]),
            severity_label=str(a["severity_label"]),
            params=dict(a.get("params", {})),
        )
        for a in cfg["alpha_sweep"]["attacks"]
    ]
    fixed_alphas = [float(x) for x in cfg["comparison"]["fixed_alphas"]]

    comp = run_research_comparison(
        manifest_df=manifest_df,
        labels_df=labels_df,
        resnet_oof_df=resnet_oof_df,
        xgb_oof_df=xgb_oof_df,
        checkpoints_dir=checkpoints_dir,
        experiments_dir=experiments_dir,
        metrics_dir=metrics_dir,
        watermark_path=project_root / wm_cfg["watermark_path"],
        watermark_size=tuple(int(x) for x in wm_cfg["watermark_size"]),
        attack_specs=attack_specs,
        fixed_alphas=fixed_alphas,
        wavelet=str(wm_cfg["wavelet"]),
        dwt_mode=str(wm_cfg["dwt_mode"]),
        extraction_threshold=float(wm_cfg["extraction_threshold"]),
    )
    plot_research_comparison_graphs(
        summary_df=comp["summary_df"],
        per_attack_df=comp["per_attack_df"],
        graphs_dir=graphs_dir,
    )
    print("Research comparison summary:")
    print(comp["summary_df"].to_string(index=False))
    return 0


def run_single_inference(
    image_path: str,
    model_type: str = "resnet18",
    config_path: str | None = None,
) -> int:
    """Run complete adaptive watermarking inference on a single image."""
    from src.inference.pipeline import AdaptiveWatermarkingPipeline

    project_root = get_project_root()
    cfg = load_config(config_path)
    pp_raw = cfg["preprocessing"]
    pp_cfg = PreprocessingConfig(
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
    wm_cfg = cfg["watermarking"]
    mod_cfg = cfg["modeling"]
    ckpt_dir = project_root / "models" / "checkpoints"

    pipeline = AdaptiveWatermarkingPipeline(
        model_type=model_type,
        resnet_checkpoint=ckpt_dir / "resnet18_best.pt",
        xgboost_model_path=ckpt_dir / "xgboost_best.json",
        xgboost_meta_path=ckpt_dir / "xgboost_best_meta.json",
        preprocessing_config=pp_cfg,
        watermark_path=project_root / wm_cfg["watermark_path"],
        watermark_size=tuple(int(x) for x in wm_cfg["watermark_size"]),
        wavelet=str(wm_cfg["wavelet"]),
        dwt_mode=str(wm_cfg["dwt_mode"]),
        extraction_threshold=float(wm_cfg["extraction_threshold"]),
        alpha_min=float(mod_cfg["alpha_min"]),
        alpha_max=float(mod_cfg["alpha_max"]),
    )
    res = pipeline.run(
        image_input=image_path,
        output_dir=project_root / "outputs" / "inference",
    )
    print(
        json.dumps(
            {
                "model_type": res.model_type,
                "predicted_alpha": round(res.predicted_alpha, 6),
                "PSNR": res.psnr,
                "SSIM": res.ssim,
                "NC": res.nc,
                "BER": res.ber,
                "inference_time_ms": round(res.inference_time_sec * 1000.0, 4),
                "embedding_time_ms": round(res.embedding_time_sec * 1000.0, 4),
                "extraction_time_ms": round(res.extraction_time_sec * 1000.0, 4),
                "output_dir": res.output_dir,
            },
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="Medical Image Watermarking Research Pipeline (Steps 1-3 & Inference)"
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    parser.add_argument(
        "--dataset-dir",
        type=str,
        default=None,
        help="Optional explicit dataset directory if multiple candidates exist.",
    )
    parser.add_argument(
        "--verify-env",
        action="store_true",
        help="Verify installed Python libraries and CUDA availability.",
    )
    parser.add_argument(
        "--step",
        choices=["step1", "step2", "step3", "compare", "all"],
        default="all",
        help="Pipeline stage to execute (default: all).",
    )
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Run dataset discovery and inspection only.",
    )
    parser.add_argument(
        "--infer",
        type=str,
        default=None,
        help="Path to an unseen medical image for adaptive watermarking inference.",
    )
    parser.add_argument(
        "--model-type",
        choices=["resnet18", "xgboost"],
        default="resnet18",
        help="Model to use with --infer (default: resnet18).",
    )
    return parser


def main() -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args()

    if args.verify_env:
        verify_environment()
        if (
            args.step == "all"
            and not args.inspect_only
            and args.dataset_dir is None
            and args.infer is None
        ):
            return 0

    if args.infer is not None:
        return run_single_inference(
            image_path=args.infer,
            model_type=args.model_type,
            config_path=args.config,
        )

    if args.inspect_only:
        return run_step1_pipeline(
            config_path=args.config,
            dataset_dir=args.dataset_dir,
            run_inspect=True,
            run_preprocess=False,
            run_split=False,
        )

    if args.step in ("step1", "all"):
        rc = run_step1_pipeline(
            config_path=args.config,
            dataset_dir=args.dataset_dir,
            run_inspect=True,
            run_preprocess=True,
            run_split=True,
        )
        if rc != 0:
            return rc

    if args.step in ("step2", "all"):
        rc = run_step2_pipeline(config_path=args.config)
        if rc != 0:
            return rc

    if args.step in ("step3", "all"):
        rc = run_step3_pipeline(config_path=args.config)
        if rc != 0:
            return rc

    if args.step in ("compare", "all"):
        return run_comparison_pipeline(config_path=args.config)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
