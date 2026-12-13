"""Remote-sensing segmentation baselines for generalized ecotone probability.

All main-table methods use the same vegetation, climate and observation-quality
data without land cover, plus L4 weak labels, reliability map, valid domain and
temporal split.  Static 2-D models receive one common temporal-statistics
adapter; U-TAE, VistaFormer and TSViT receive the full time series.
Author-released architectures are loaded only
from pinned external repositories and never replaced by same-name local
approximations.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import gc
import hashlib
import json
import math
import os
import random
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from datasets.climate import build_climate_dataloader
from datasets.ndvi_evi import build_vegetation_dataloader
from diagnostics.landcover import landcover_to_diagnostic_boundary
from diagnostics.landcover.evaluation import landcover_diagnostic_row, publication_metric_row
from experiments.artifacts import (
    created_at,
    export_jsonl_table,
    run_id,
    write_final_test_artifact,
    write_table_bundle,
)
from experiments.efficiency import profile_torch_model, write_efficiency_artifact
from experiments.protocol import (
    PAPER_PROTOCOL,
    training_budget_record,
    validate_deep_training_budget,
    validate_shared_deep_comparison_contract,
)
from losses.ecotone_belt_losses import (
    ecotone_soft_bce_loss,
    reliability_balanced_ecotone_soft_bce_loss,
    reliability_weighted_ecotone_soft_bce_loss,
)
from metrics.probability_quality_metrics import probability_quality_metrics
from models.official_baselines import (
    OFFICIAL_SOURCE_SPECS,
    build_official_baseline,
)
from train_boundary import (
    CONFIG_DEFAULTS,
    DEFAULT_TEST_YEARS,
    DEFAULT_TRAIN_YEARS,
    DEFAULT_VAL_YEARS,
    _apply_config_to_args,
    _aligned_climate_for_model,
    _apply_observation_month_dropout,
    _best_threshold_rows,
    _build_clean_evaluation_patch,
    _build_eval_loaders,
    _build_stratified_ecotone_sampler,
    _climate_batch_for_vegetation_windows,
    _ecotone_training_mask,
    _ecotone_prior_batch_for_windows,
    _json_value,
    _landcover_batch_for_windows,
    _mask_probability_to_clean_domain,
    _mkdirs,
    _normalize_clean_full_map_references,
    _resolve_device,
    _sample_ecotone_training_batch,
    _threshold_sweep_rows_from_maps,
    _threshold_values,
    _training_process_validity,
    _vegetation_batch_for_windows,
    _weak_boundary_kwargs,
    _windows_from_batch,
    _write_probability_tif,
    _write_resolved_config,
    _write_selected_thresholds,
    build_loss,
)
from utils.frozen_comparison import (
    DEFAULT_THRESHOLD_GRID,
    acquire_final_test_lock,
    apply_frozen_comparison_args,
    evaluation_settings,
    final_test_output_dir,
    load_frozen_comparison_manifest,
    validate_validation_sweep,
    write_final_test_receipt,
    write_frozen_comparison_manifest,
)
from utils.sliding_window import StreamingMultiMapMerger, merge_sliding_window_predictions
from plot.training_visualization import save_boundary_heatmap


MAIN_TABLE_METHODS = (
    "unet_full",
    "segformer_b2_full",
    "utae_full",
    "tsvit_full",
    "vistaformer_full",
    "unetformer_full",
    "unetmamba_full",
)
METHOD_DISPLAY = {
    "unet_full": "(2015) U-Net",
    "segformer_b2_full": "(2021) SegFormer-B2",
    "utae_full": "(2021) U-TAE",
    "tsvit_full": "(2023) TSViT",
    "vistaformer_full": "(2024) VistaFormer",
    "unetformer_full": "(2022) UNetFormer",
    "unetmamba_full": "(2025) UNetMamba",
}
METHOD_CATEGORY = {
    "unet_full": "static_segmentation",
    "segformer_b2_full": "static_segmentation",
    "utae_full": "full_temporal",
    "tsvit_full": "full_temporal",
    "vistaformer_full": "full_temporal",
    "unetformer_full": "remote_sensing_segmentation",
    "unetmamba_full": "remote_sensing_segmentation",
}
METHOD_ALIASES = {
    "unet": "unet_full",
    "unet_full": "unet_full",
    "segformer_b2": "segformer_b2_full",
    "segformer_b2_full": "segformer_b2_full",
    "unetformer": "unetformer_full",
    "unetformer_full": "unetformer_full",
    "unetformer_2022": "unetformer_full",
    "unetmamba": "unetmamba_full",
    "unetmamba_full": "unetmamba_full",
    "unetmamba_2024": "unetmamba_full",
    "unetmamba_2025": "unetmamba_full",
    "utae": "utae_full",
    "u_tae": "utae_full",
    "utae_full": "utae_full",
    "vistaformer": "vistaformer_full",
    "vistaformer_full": "vistaformer_full",
    "tsvit": "tsvit_full",
    "tsvit_full": "tsvit_full",
}
METHOD_SOURCES = {
    "unet_full": "https://arxiv.org/abs/1505.04597",
    "segformer_b2_full": "https://github.com/NVlabs/SegFormer",
    "unetformer_full": "https://github.com/WangLibo1995/GeoSeg",
    "unetmamba_full": "https://github.com/EnzeZhu2001/UNetMamba",
    "utae_full": "https://github.com/VSainteuf/utae-paps",
    "vistaformer_full": "https://github.com/macdonaldezra/VistaFormer",
    "tsvit_full": "https://github.com/michaeltrs/DeepSatModels",
}
DEFAULT_BOUNDARY_THRESHOLDS = list(DEFAULT_THRESHOLD_GRID)
FROZEN_EVALUATION_KEYS = (
    "root_dir",
    "train_years",
    "training_target",
    "patch_size",
    "climate_patch_size",
    "stride",
    "merge_mode",
    "merge_sigma_scale",
    "batch_size",
    "eval_batch_size",
    "tolerance_radius",
    "topk_percent",
    "small_component_pixels",
    "spatial_connectivity",
    "min_contour_length_pixels",
    "model_selection_primary_metric",
    "selection_min_boundary_ratio",
    "selection_max_boundary_ratio",
    "selection_max_small_component_ratio",
    "selection_min_mean_component_pixels",
    "selection_max_mean_boundary_width",
    "selection_max_overlap_disagreement",
    "selection_rank_weight",
    "selection_topk_weight",
    "selection_monotonicity_weight",
    "selection_contrast_weight",
    "selection_probability_weight",
    "selection_morphology_weight",
    "selection_source_min_weight",
    "selection_probability_skill_weight",
    "clean_score_version",
    "weak_boundary_dilation",
    "weak_boundary_ignore_buffer",
    "weak_boundary_majority_kernel",
    "weak_boundary_min_patch_pixels",
    "weak_boundary_connectivity",
    "weak_boundary_ignore_ids",
    "weak_boundary_veg_gradient_quantile",
)


def _timestamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())


def _format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "unknown"
    total = max(int(round(float(seconds))), 0)
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def _cli_has(argv: Sequence[str], option: str) -> bool:
    prefix = f"{option}="
    return any(token == option or token.startswith(prefix) for token in argv)


def _normalize_methods(methods: Sequence[str]) -> list[str]:
    normalized: list[str] = []
    for method in methods:
        key = str(method).strip().lower().replace("-", "_")
        if key not in METHOD_ALIASES:
            raise ValueError(f"Unsupported method {method!r}; expected one of {sorted(METHOD_ALIASES)}.")
        value = METHOD_ALIASES[key]
        if value not in normalized:
            normalized.append(value)
    return normalized


def _validate_unified_comparison_protocol(args: argparse.Namespace) -> None:
    """Reject config overrides that would make the paper baselines incomparable."""
    errors: list[str] = []
    try:
        validate_deep_training_budget(
            epochs=int(getattr(args, "epochs", 0)),
            steps_per_epoch=getattr(args, "steps_per_epoch", None),
            protocol_name=str(getattr(args, "experiment_protocol", "paper")),
            context="Deep baseline",
        )
    except ValueError as exc:
        errors.append(str(exc))
    try:
        validate_shared_deep_comparison_contract(
            args,
            protocol_name=str(getattr(args, "experiment_protocol", "paper")),
            context="Deep baseline",
        )
    except ValueError as exc:
        errors.append(str(exc))
    if str(getattr(args, "training_target", "")).strip().lower() != "ecotone_label":
        errors.append("training_target must be ecotone_label")
    if str(getattr(args, "ecotone_prior_variant", "")).strip().upper() != "L4":
        errors.append("ecotone_prior_variant must be L4")
    expected_loss = str(PAPER_PROTOCOL.deep_baseline_loss)
    if str(getattr(args, "baseline_loss", "")).strip().lower() != expected_loss:
        errors.append(f"baseline_loss must be {expected_loss}")
    if abs(float(getattr(args, "dice_weight", 0.0))) > 1.0e-12:
        errors.append("dice_weight must be 0")
    if bool(getattr(args, "official_pretrained", False)):
        errors.append("main-table methods must be trained from scratch (official_pretrained=False)")
    methods = tuple(str(value) for value in getattr(args, "methods", ()))
    unsupported = sorted(set(methods) - set(MAIN_TABLE_METHODS))
    if unsupported:
        errors.append(f"methods must be selected from the fixed main-table set, got {unsupported}")
    expected_splits = (
        ("train_years", tuple(DEFAULT_TRAIN_YEARS)),
        ("val_years", tuple(DEFAULT_VAL_YEARS)),
        ("test_years", tuple(DEFAULT_TEST_YEARS)),
    )
    for key, expected in expected_splits:
        actual = tuple(int(value) for value in getattr(args, key, ()))
        if actual != expected:
            errors.append(f"{key} must be {list(expected)}, got {list(actual)}")
    if errors:
        raise ValueError("Unified deep-baseline protocol violation: " + "; ".join(errors))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run unified static and full-temporal segmentation baselines.")
    parser.add_argument(
        "--experiment-protocol",
        choices=("paper", "custom", "debug"),
        default="paper",
        help=(
            f"Paper enforces the shared {PAPER_PROTOCOL.epochs}x"
            f"{PAPER_PROTOCOL.steps_per_epoch} optimizer-update budget."
        ),
    )
    parser.add_argument("--config", nargs="+", default=None, help="YAML config file(s), merged left to right.")
    parser.add_argument("--override", nargs="+", default=None, help="Override config values, e.g. training.epochs=12.")
    parser.add_argument(
        "--mode",
        dest="runner_mode",
        choices=("train-validate", "final-test", "profile"),
        default="train-validate",
    )
    parser.add_argument("--frozen-evaluation", default=None)
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Optional trained checkpoint for profile mode; required for full-map profiling.",
    )
    parser.add_argument("--city", default="IM")
    parser.add_argument("--root-dir", default="data")
    parser.add_argument("--output-dir", default="artifacts/runs/comparisons/deep")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=list(MAIN_TABLE_METHODS),
        help="Fixed deep main-table methods: " + ", ".join(MAIN_TABLE_METHODS) + ".",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--train-years", nargs="+", type=int, default=list(DEFAULT_TRAIN_YEARS))
    parser.add_argument("--val-years", nargs="+", type=int, default=list(DEFAULT_VAL_YEARS))
    parser.add_argument("--test-years", nargs="+", type=int, default=list(DEFAULT_TEST_YEARS))
    parser.add_argument(
        "--years",
        nargs="+",
        type=int,
        default=None,
        help="Evaluation/profile years; defaults to validation years outside frozen final-test.",
    )
    parser.add_argument("--train-patch-size", type=int, default=None, help="Training patch size; defaults to config training patch_size.")
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--climate-patch-size", type=int, default=PAPER_PROTOCOL.climate_patch_size)
    parser.add_argument("--stride", type=int, default=32)
    parser.add_argument("--merge-mode", choices=("gaussian", "center", "average"), default="gaussian")
    parser.add_argument("--merge-sigma-scale", type=float, default=0.25)
    parser.add_argument("--full-map-eval-patch-size", type=int, default=64)
    parser.add_argument("--full-map-eval-stride", type=int, default=PAPER_PROTOCOL.full_map_stride)
    parser.add_argument("--full-map-eval-merge-mode", choices=("gaussian", "center", "average"), default="gaussian")
    parser.add_argument("--batch-size", type=int, default=PAPER_PROTOCOL.batch_size)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=PAPER_PROTOCOL.epochs)
    parser.add_argument("--steps-per-epoch", type=int, default=PAPER_PROTOCOL.steps_per_epoch)
    parser.add_argument("--lr", type=float, default=PAPER_PROTOCOL.learning_rate)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--grad-max-norm", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--progress-interval", type=int, default=25)
    parser.add_argument("--log-interval", type=int, default=25)
    parser.add_argument(
        "--eval-memory-cleanup-interval-batches",
        type=int,
        default=250,
        help=(
            "Recycle full-map raster readers and native allocator caches every N evaluation batches; "
            "this changes only I/O resource lifetime, not windows or predictions."
        ),
    )
    parser.add_argument("--checkpoint-interval", type=int, default=1, help="Save latest checkpoint every N epochs.")
    parser.add_argument(
        "--eval-interval-epochs",
        type=int,
        default=1,
        help="Run full-map-lite checkpoint selection every N epochs; 0 means only evaluate final.",
    )
    parser.add_argument("--boundary-threshold", type=float, default=0.3)
    parser.add_argument("--thresholds", nargs="+", type=float, default=None)
    parser.add_argument("--tolerance-radius", type=int, default=1)
    parser.add_argument("--min-contour-length-pixels", type=int, default=3)
    parser.add_argument("--small-component-pixels", type=int, default=9)
    parser.add_argument("--spatial-connectivity", type=int, choices=(4, 8), default=8)
    parser.add_argument("--weak-boundary-dilation", type=int, default=0)
    parser.add_argument("--weak-boundary-ignore-buffer", type=int, default=1)
    parser.add_argument("--weak-boundary-majority-kernel", type=int, default=3)
    parser.add_argument("--weak-boundary-min-patch-pixels", type=int, default=9)
    parser.add_argument("--weak-boundary-connectivity", type=int, choices=(4, 8), default=4)
    parser.add_argument("--weak-boundary-ignore-ids", nargs="+", type=int, default=[0, 4, 5, 7, 8, 10, 12])
    parser.add_argument("--weak-boundary-veg-gradient-quantile", type=float, default=0.6)
    parser.add_argument(
        "--training-target",
        choices=("ecotone_label",),
        default="ecotone_label",
        help="Fixed paper protocol: shared L4 soft labels; LC weak-boundary training is not a comparison mode.",
    )
    parser.add_argument(
        "--baseline-loss",
        choices=("reliability_weighted", "reliability_balanced", "soft_bce"),
        default="reliability_weighted",
        help=(
            "Common probability-preserving weak-supervision loss for every deep baseline; "
            "balanced and unweighted variants are diagnostic-only."
        ),
    )
    parser.add_argument("--bce-weight", type=float, default=1.0, help=argparse.SUPPRESS)
    parser.add_argument("--dice-weight", type=float, default=0.0, help=argparse.SUPPRESS)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--decoder-dim", type=int, default=256)
    parser.add_argument("--official-source-root", default="external/official_models")
    parser.add_argument("--profile-batch-size", type=int, default=1)
    parser.add_argument("--profile-time-steps", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--profile-warmup", type=int, default=5)
    parser.add_argument("--profile-iterations", type=int, default=20)
    parser.add_argument(
        "--profile-full-map",
        action="store_true",
        help="Also time end-to-end full-map inference; requires --checkpoint.",
    )
    parser.add_argument(
        "--official-pretrained",
        action="store_true",
        default=False,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--no-official-pretrained",
        dest="official_pretrained",
        action="store_false",
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--unetformer-window-size", type=int, default=None)
    parser.add_argument("--tsvit-patch-size", type=int, default=2)
    parser.add_argument(
        "--official-aux-loss-weight",
        type=float,
        default=0.4,
        help="Author-recipe deep-supervision weight for official UNetFormer/UNetMamba; uses the same reliability-balanced BCE.",
    )
    parser.add_argument(
        "--temporal-model-input-size",
        type=int,
        default=None,
        help=(
            "Common spatial input size for U-TAE, VistaFormer and TSViT. The main table defaults to the native training "
            "patch size; a smaller value is a separately reported compute-matched setting."
        ),
    )
    raw_argv = sys.argv[1:]
    args = parser.parse_args()
    args = _apply_config_to_args(args, parser, raw_argv)
    args.mode = str(args.runner_mode)
    configured_patch_size = int(getattr(args, "patch_size", 64))
    for dest, value in CONFIG_DEFAULTS.items():
        if not hasattr(args, dest):
            setattr(args, dest, value)

    # Keep the comparison protocol aligned with the existing full-map results.
    if not _cli_has(raw_argv, "--train-patch-size"):
        args.train_patch_size = configured_patch_size
    if args.temporal_model_input_size is None:
        args.temporal_model_input_size = int(args.train_patch_size)
    if args.unetformer_window_size is None:
        deepest_size = max(int(args.train_patch_size) // 32, 1)
        args.unetformer_window_size = next(
            (value for value in (8, 4, 2, 1) if value <= deepest_size and deepest_size % value == 0),
            1,
        )
    if not _cli_has(raw_argv, "--patch-size"):
        args.patch_size = 64
    if not _cli_has(raw_argv, "--stride"):
        args.stride = 32
    if not _cli_has(raw_argv, "--merge-mode"):
        args.merge_mode = "gaussian"
    if not _cli_has(raw_argv, "--merge-sigma-scale"):
        args.merge_sigma_scale = 0.25
    if args.mode == "train-validate":
        args.thresholds = list(DEFAULT_BOUNDARY_THRESHOLDS)
    if args.mode == "train-validate" and not _cli_has(raw_argv, "--years"):
        args.years = list(args.val_years or DEFAULT_VAL_YEARS)
    if not _cli_has(raw_argv, "--steps-per-epoch"):
        args.steps_per_epoch = int(
            getattr(args, "steps_per_epoch", PAPER_PROTOCOL.steps_per_epoch)
            or PAPER_PROTOCOL.steps_per_epoch
        )
    if not _cli_has(raw_argv, "--full-map-eval-patch-size"):
        args.full_map_eval_patch_size = int(getattr(args, "full_map_eval_patch_size", 64) or 64)
    if not _cli_has(raw_argv, "--full-map-eval-stride"):
        args.full_map_eval_stride = int(getattr(args, "full_map_eval_stride", 48) or 48)
    if not _cli_has(raw_argv, "--full-map-eval-merge-mode"):
        args.full_map_eval_merge_mode = str(getattr(args, "full_map_eval_merge_mode", "gaussian") or "gaussian")
    if not _cli_has(raw_argv, "--eval-interval-epochs"):
        args.eval_interval_epochs = 1

    args.methods = _normalize_methods(args.methods)
    args.use_ecotone_prior = True
    args.use_ecotone_patch_filter = True
    _validate_unified_comparison_protocol(args)
    return args


def _set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def feature_names() -> list[str]:
    names: list[str] = []
    veg_channels = [
        "NDVI_filled",
        "EVI_filled",
        "NDVI_p25",
        "NDVI_p75",
        "NDVI_stddev",
        "EVI_p25",
        "EVI_p75",
        "EVI_stddev",
    ]
    for stat in ("mean", "std", "min", "max", "delta"):
        names.extend(f"veg_{channel}_{stat}" for channel in veg_channels)
    names.extend(
        [
            "veg_valid_obs_mean",
            "veg_valid_obs_std",
            "veg_temporal_gap_mean",
            "veg_temporal_gap_max",
            "veg_fill_original_ratio",
            "veg_fill_interpolated_ratio",
            "veg_fill_reconstructed_ratio",
            "veg_fill_invalid_ratio",
            "veg_mask_valid_ratio",
            "veg_mask_cloud_ratio",
            "veg_mask_no_observation_ratio",
            "veg_mask_invalid_ratio",
            "veg_ndvi_iqr_mean",
            "veg_evi_iqr_mean",
            "veg_ndvi_gradient",
            "veg_evi_gradient",
            "veg_ndvi_local_std",
            "veg_evi_local_std",
        ]
    )
    climate_channels = ("ppt", "tmax", "tmin", "vpd", "soil", "pet")
    for stat in ("mean", "std", "min", "max", "delta"):
        names.extend(f"climate_{channel}_{stat}" for channel in climate_channels)
    return names


def _temporal_stats(x: Tensor) -> list[Tensor]:
    return [x.mean(dim=1), x.std(dim=1, unbiased=False), x.amin(dim=1), x.amax(dim=1), x[:, -1] - x[:, 0]]


def _gradient_magnitude(x: Tensor) -> Tensor:
    dx = torch.zeros_like(x)
    dy = torch.zeros_like(x)
    dx[..., :, 1:-1] = 0.5 * (x[..., :, 2:] - x[..., :, :-2])
    dx[..., :, 0] = x[..., :, 1] - x[..., :, 0]
    dx[..., :, -1] = x[..., :, -1] - x[..., :, -2]
    dy[..., 1:-1, :] = 0.5 * (x[..., 2:, :] - x[..., :-2, :])
    dy[..., 0, :] = x[..., 1, :] - x[..., 0, :]
    dy[..., -1, :] = x[..., -1, :] - x[..., -2, :]
    return torch.sqrt(dx.square() + dy.square()).clamp_min(0.0)


def _local_std(x: Tensor, kernel_size: int = 5) -> Tensor:
    padding = int(kernel_size) // 2
    mean = F.avg_pool2d(x, kernel_size=kernel_size, stride=1, padding=padding)
    mean_sq = F.avg_pool2d(x.square(), kernel_size=kernel_size, stride=1, padding=padding)
    return torch.sqrt((mean_sq - mean.square()).clamp_min(0.0))


def _upsample_climate(climate: Tensor, size: tuple[int, int]) -> Tensor:
    batch, steps, channels, height, width = climate.shape
    flat = climate.reshape(batch * steps, channels, height, width)
    upsampled = F.interpolate(flat, size=size, mode="bilinear", align_corners=False)
    return upsampled.reshape(batch, steps, channels, int(size[0]), int(size[1]))


def build_full_feature_tensor(vegetation: Tensor, climate: Tensor, landcover: Tensor) -> Tensor:
    """Build LC-free [B,F,H,W] feature maps for main-table segmentation baselines."""
    vegetation = torch.nan_to_num(vegetation.float(), nan=0.0, posinf=0.0, neginf=0.0)
    climate = torch.nan_to_num(climate.float(), nan=0.0, posinf=0.0, neginf=0.0)
    _ = landcover  # Loader compatibility only; LC is forbidden as a main-table predictor.
    _batch, _steps, _channels, height, width = vegetation.shape

    parts: list[Tensor] = []
    continuous = vegetation[:, :, :8]
    parts.extend(_temporal_stats(continuous))
    valid_obs = vegetation[:, :, 8:9]
    gap_length = vegetation[:, :, 10:11]
    fill_method = vegetation[:, :, 9]
    mask_reason = vegetation[:, :, 11]
    parts.extend([valid_obs.mean(dim=1), valid_obs.std(dim=1, unbiased=False), gap_length.mean(dim=1), gap_length.amax(dim=1)])
    for value in (0.0, 1.0, 2.0, 255.0):
        parts.append((fill_method == value).float().mean(dim=1, keepdim=True))
    for value in (0.0, 1.0, 5.0, 255.0):
        parts.append((mask_reason == value).float().mean(dim=1, keepdim=True))
    ndvi_iqr = (vegetation[:, :, 3:4] - vegetation[:, :, 2:3]).clamp_min(0.0).mean(dim=1)
    evi_iqr = (vegetation[:, :, 6:7] - vegetation[:, :, 5:6]).clamp_min(0.0).mean(dim=1)
    ndvi_mean = vegetation[:, :, 0:1].mean(dim=1)
    evi_mean = vegetation[:, :, 1:2].mean(dim=1)
    parts.extend([ndvi_iqr, evi_iqr, _gradient_magnitude(ndvi_mean), _gradient_magnitude(evi_mean), _local_std(ndvi_mean), _local_std(evi_mean)])
    climate_up = _upsample_climate(climate, size=(int(height), int(width)))
    parts.extend(_temporal_stats(climate_up))
    features = torch.cat(parts, dim=1)
    return torch.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0).contiguous()


def temporal_feature_names() -> list[str]:
    """LC-free channel contract for full-temporal U-TAE/VistaFormer/TSViT inputs."""
    names = [
        "NDVI_filled",
        "EVI_filled",
        "NDVI_p25",
        "NDVI_p75",
        "NDVI_stddev",
        "EVI_p25",
        "EVI_p75",
        "EVI_stddev",
        "veg_valid_observation",
        "veg_gap_length_normalized",
    ]
    names.extend(f"veg_fill_method_{value}" for value in (0, 1, 2, 255))
    names.extend(f"veg_mask_reason_{value}" for value in (0, 1, 5, 255))
    names.extend(f"climate_{channel}" for channel in ("ppt", "tmax", "tmin", "vpd", "soil", "pet"))
    return names


def _align_climate_time(climate: Tensor, target_steps: int) -> Tensor:
    if int(climate.shape[1]) == int(target_steps):
        return climate
    # Only the temporal dimension is resampled here; spatial alignment is
    # handled by _upsample_climate immediately afterwards.
    values = climate.permute(0, 2, 1, 3, 4).contiguous()
    values = F.interpolate(
        values,
        size=(int(target_steps), int(climate.shape[-2]), int(climate.shape[-1])),
        mode="trilinear",
        align_corners=False,
    )
    return values.permute(0, 2, 1, 3, 4).contiguous()


def build_full_temporal_tensor(vegetation: Tensor, climate: Tensor, landcover: Tensor) -> Tensor:
    """Build the shared LC-free [B,T,C,H,W] raw-sequence adapter."""
    vegetation = torch.nan_to_num(vegetation.float(), nan=0.0, posinf=0.0, neginf=0.0)
    climate = torch.nan_to_num(climate.float(), nan=0.0, posinf=0.0, neginf=0.0)
    _ = landcover  # Loader compatibility only; LC is forbidden as a main-table predictor.
    _batch, steps, _channels, height, width = vegetation.shape
    climate = _align_climate_time(climate, int(steps))
    climate = _upsample_climate(climate, size=(int(height), int(width)))

    fill_method = vegetation[:, :, 9]
    mask_reason = vegetation[:, :, 11]
    gap_scale = max(float(steps), 1.0)
    parts: list[Tensor] = [
        vegetation[:, :, :8],
        vegetation[:, :, 8:9].clamp(0.0, 1.0),
        (vegetation[:, :, 10:11] / gap_scale).clamp(0.0, 1.0),
    ]
    for value in (0.0, 1.0, 2.0, 255.0):
        parts.append((fill_method == value).float().unsqueeze(2))
    for value in (0.0, 1.0, 5.0, 255.0):
        parts.append((mask_reason == value).float().unsqueeze(2))
    parts.append(climate)
    features = torch.cat(parts, dim=2)
    if int(features.shape[2]) != len(temporal_feature_names()):
        raise RuntimeError(
            f"Temporal feature contract mismatch: tensor has {features.shape[2]} channels, "
            f"metadata declares {len(temporal_feature_names())}."
        )
    return torch.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0).contiguous()


def _method_input_kind(method: str) -> str:
    spec = OFFICIAL_SOURCE_SPECS.get(method)
    return spec.input_kind if spec is not None else "static_2d"


def _model_input_channels(method: str) -> int:
    return len(temporal_feature_names()) if _method_input_kind(method) == "full_temporal" else len(feature_names())


def _build_model_input(method: str, vegetation: Tensor, climate: Tensor, landcover: Tensor) -> Tensor:
    if _method_input_kind(method) == "full_temporal":
        return build_full_temporal_tensor(vegetation, climate, landcover)
    return build_full_feature_tensor(vegetation, climate, landcover)


def _prepare_semantic_model_inputs(
    method: str,
    *,
    vegetation: Tensor,
    climate_batch: dict[str, Any],
    landcover: Tensor,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Apply the one model-input contract used by every semantic data flow.

    Training, validation, frozen testing and profiling may select different
    windows, but they must not select different modality geometry or feature
    adapters.  In particular, the native TerraClimate read context is only I/O
    provenance; the model always receives climate reprojected onto the exact
    vegetation window.
    """
    vegetation = vegetation.to(device=device, dtype=torch.float32)
    climate = _aligned_climate_for_model(
        climate_batch,
        vegetation,
        device=device,
    )
    landcover = landcover.to(device=device).long()
    features = _build_model_input(method, vegetation, climate, landcover)
    return vegetation, climate, landcover, features


def _norm_groups(channels: int) -> int:
    return max(math.gcd(int(channels), 8), 1)


class ConvGNAct(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1) -> None:
        super().__init__()
        padding = int(kernel_size) // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False),
            nn.GroupNorm(_norm_groups(out_channels), out_channels),
            nn.GELU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            ConvGNAct(in_channels, out_channels),
            ConvGNAct(out_channels, out_channels),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class UNetBaseline(nn.Module):
    def __init__(self, in_channels: int, base_channels: int = 32) -> None:
        super().__init__()
        c = int(base_channels)
        self.enc1 = DoubleConv(in_channels, c)
        self.enc2 = DoubleConv(c, c * 2)
        self.enc3 = DoubleConv(c * 2, c * 4)
        self.enc4 = DoubleConv(c * 4, c * 8)
        self.bottom = DoubleConv(c * 8, c * 16)
        self.dec4 = DoubleConv(c * 16 + c * 8, c * 8)
        self.dec3 = DoubleConv(c * 8 + c * 4, c * 4)
        self.dec2 = DoubleConv(c * 4 + c * 2, c * 2)
        self.dec1 = DoubleConv(c * 2 + c, c)
        self.out = nn.Conv2d(c, 1, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        e4 = self.enc4(F.max_pool2d(e3, 2))
        b = self.bottom(F.max_pool2d(e4, 2))
        d4 = self.dec4(torch.cat([F.interpolate(b, size=e4.shape[-2:], mode="bilinear", align_corners=False), e4], dim=1))
        d3 = self.dec3(torch.cat([F.interpolate(d4, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1))
        return self.out(d1)


class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_channels: int, embed_dim: int, kernel_size: int, stride: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size, stride=stride, padding=kernel_size // 2)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: Tensor) -> tuple[Tensor, int, int]:
        x = self.proj(x)
        height, width = x.shape[-2:]
        tokens = x.flatten(2).transpose(1, 2)
        return self.norm(tokens), int(height), int(width)


class EfficientSelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, sr_ratio: int) -> None:
        super().__init__()
        self.num_heads = int(num_heads)
        self.head_dim = int(dim) // int(num_heads)
        self.scale = self.head_dim ** -0.5
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.proj = nn.Linear(dim, dim)
        self.sr_ratio = int(sr_ratio)
        if self.sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=self.sr_ratio, stride=self.sr_ratio)
            self.norm = nn.LayerNorm(dim)
        else:
            self.sr = None
            self.norm = None

    def forward(self, x: Tensor, height: int, width: int) -> Tensor:
        batch, tokens, channels = x.shape
        q = self.q(x).reshape(batch, tokens, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        if self.sr is not None and self.norm is not None:
            reduced = x.transpose(1, 2).reshape(batch, channels, height, width)
            reduced = self.sr(reduced).flatten(2).transpose(1, 2)
            reduced = self.norm(reduced)
        else:
            reduced = x
        kv = self.kv(reduced).reshape(batch, -1, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        key, value = kv[0], kv[1]
        attn = (q @ key.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ value).transpose(1, 2).reshape(batch, tokens, channels)
        return self.proj(out)


class MixFFN(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        hidden = int(dim * float(mlp_ratio))
        self.fc1 = nn.Linear(dim, hidden)
        self.dwconv = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: Tensor, height: int, width: int) -> Tensor:
        batch, _tokens, _channels = x.shape
        x = self.fc1(x)
        hidden = x.shape[-1]
        x_img = x.transpose(1, 2).reshape(batch, hidden, height, width)
        x_img = self.dwconv(x_img)
        x = x_img.flatten(2).transpose(1, 2)
        return self.fc2(self.act(x))


class SegFormerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, sr_ratio: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = EfficientSelfAttention(dim, num_heads=num_heads, sr_ratio=sr_ratio)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = MixFFN(dim, mlp_ratio=mlp_ratio)

    def forward(self, x: Tensor, height: int, width: int) -> Tensor:
        x = x + self.attn(self.norm1(x), height, width)
        x = x + self.ffn(self.norm2(x), height, width)
        return x


class SegFormerBaseline(nn.Module):
    """SegFormer-B2 adapted to the shared LC-free static feature tensor."""

    def __init__(self, in_channels: int, decoder_dim: int = 256) -> None:
        super().__init__()
        dims = [64, 128, 320, 512]
        depths = [3, 4, 6, 3]
        heads = [1, 2, 5, 8]
        sr_ratios = [8, 4, 2, 1]
        self.patch_embeds = nn.ModuleList(
            [
                OverlapPatchEmbed(in_channels, dims[0], kernel_size=7, stride=4),
                OverlapPatchEmbed(dims[0], dims[1], kernel_size=3, stride=2),
                OverlapPatchEmbed(dims[1], dims[2], kernel_size=3, stride=2),
                OverlapPatchEmbed(dims[2], dims[3], kernel_size=3, stride=2),
            ]
        )
        self.blocks = nn.ModuleList(
            [
                nn.ModuleList(
                    [SegFormerBlock(dims[i], num_heads=heads[i], sr_ratio=sr_ratios[i]) for _ in range(depths[i])]
                )
                for i in range(4)
            ]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(dim) for dim in dims])
        self.proj = nn.ModuleList([nn.Conv2d(dim, int(decoder_dim), kernel_size=1) for dim in dims])
        self.fuse = nn.Sequential(
            ConvGNAct(int(decoder_dim) * 4, int(decoder_dim), kernel_size=1),
            ConvGNAct(int(decoder_dim), int(decoder_dim), kernel_size=3),
            nn.Conv2d(int(decoder_dim), 1, kernel_size=1),
        )

    def forward(self, x: Tensor) -> Tensor:
        input_size = x.shape[-2:]
        features: list[Tensor] = []
        for index in range(4):
            tokens, height, width = self.patch_embeds[index](x)
            for block in self.blocks[index]:
                tokens = block(tokens, height, width)
            tokens = self.norms[index](tokens)
            x = tokens.transpose(1, 2).reshape(tokens.shape[0], -1, height, width)
            features.append(x)
        target_size = features[0].shape[-2:]
        decoded = [
            F.interpolate(proj(feature), size=target_size, mode="bilinear", align_corners=False)
            for proj, feature in zip(self.proj, features)
        ]
        out = self.fuse(torch.cat(decoded, dim=1))
        return F.interpolate(out, size=input_size, mode="bilinear", align_corners=False)


def build_model(method: str, in_channels: int, args: argparse.Namespace) -> nn.Module:
    if method == "unet_full":
        return UNetBaseline(in_channels=in_channels, base_channels=int(args.base_channels))
    if method == "segformer_b2_full":
        return SegFormerBaseline(in_channels=in_channels, decoder_dim=int(args.decoder_dim))
    if method in OFFICIAL_SOURCE_SPECS:
        official_input_size = (
            int(args.temporal_model_input_size)
            if _method_input_kind(method) == "full_temporal"
            else int(args.train_patch_size)
        )
        return build_official_baseline(
            method,
            in_channels=int(in_channels),
            input_size=official_input_size,
            source_root=args.official_source_root,
            pretrained=False,
            unetformer_window_size=int(args.unetformer_window_size),
            tsvit_patch_size=int(args.tsvit_patch_size),
        )
    raise ValueError(f"Unsupported method {method!r}.")


def _full_map_eval_args(args: argparse.Namespace) -> argparse.Namespace:
    """Return the training-time full-map checkpoint-selection namespace."""
    full_args = argparse.Namespace(**vars(args))
    full_args.patch_size = int(args.full_map_eval_patch_size)
    full_args.stride = int(args.full_map_eval_stride)
    full_args.merge_mode = str(args.full_map_eval_merge_mode)
    full_args.years = list(args.val_years)
    return full_args


def _checkpoint_selection_thresholds(args: argparse.Namespace) -> list[float]:
    """Return the single preregistered threshold used for epoch selection.

    The publication protocol selects checkpoints with the clean score at the
    fixed main probability-belt threshold.  LC threshold sweeps are diagnostic
    only, so rerunning all 99 display thresholds after every epoch cannot alter
    the selected checkpoint and is deferred to the final validation pass.
    """
    return [float(args.boundary_threshold)]


def _release_process_host_memory() -> None:
    """Release Python and Linux host-allocator caches."""
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass


def _release_process_memory(device: torch.device) -> None:
    """Release Python, CUDA and Linux allocator caches between full-map passes."""
    _release_process_host_memory()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _close_loader_dataset(loader: Any) -> None:
    """Close native readers owned by a single-process DataLoader dataset."""
    close = getattr(getattr(loader, "dataset", None), "close", None)
    if callable(close):
        close()


def _close_dataset(dataset: Any) -> None:
    """Close native readers owned directly by a dataset instance."""
    close = getattr(dataset, "close", None)
    if callable(close):
        close()


def _process_memory_gib() -> dict[str, float]:
    """Return Linux resident-memory components from procfs in GiB."""
    proc_names = ("VmRSS", "RssAnon", "RssFile", "RssShmem", "VmSwap")
    values: dict[str, float] = {}
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            name, separator, remainder = line.partition(":")
            if separator and name in proc_names:
                values[name] = float(remainder.split()[0]) / (1024.0 * 1024.0)
    except (OSError, ValueError, IndexError):
        return {}
    return values


def _process_rss_gib() -> float | None:
    """Return Linux resident memory in GiB when procfs is available."""
    return _process_memory_gib().get("VmRSS")


def _process_memory_text() -> str:
    """Format the memory split needed to distinguish heap growth from mappings."""
    memory = _process_memory_gib()
    labels = (
        ("VmRSS", "rss"),
        ("RssAnon", "anon"),
        ("RssFile", "file"),
        ("VmSwap", "swap"),
    )
    return " ".join(
        f"{label}={memory[name]:.2f}GiB"
        for name, label in labels
        if name in memory
    )


def _training_args(args: argparse.Namespace) -> argparse.Namespace:
    """Return namespace for patch training, matching the main model training patch size."""
    train_args = argparse.Namespace(**vars(args))
    train_args.patch_size = int(args.train_patch_size)
    return train_args


def masked_bce_dice_loss(
    logits: Tensor,
    target: Tensor,
    mask: Tensor,
    args: argparse.Namespace,
    reliability: Tensor | None = None,
) -> tuple[Tensor, dict[str, float]]:
    """Common weak-label objective used by every trainable deep baseline.

    The historical function name is retained for checkpoint/script
    compatibility; Dice is intentionally disabled in the unified main-table
    protocol.
    """
    if target.dim() == 3:
        target = target.unsqueeze(1)
    if mask.dim() == 3:
        mask = mask.unsqueeze(1)
    target = torch.nan_to_num(target.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    mask = mask.bool()
    if float(getattr(args, "dice_weight", 0.0)) != 0.0:
        raise ValueError(
            "The unified deep-baseline protocol uses reliability-weighted soft BCE only; set dice_weight=0."
        )
    loss_type = str(getattr(args, "baseline_loss", "reliability_weighted"))
    if loss_type == "reliability_weighted":
        if reliability is None:
            raise ValueError("reliability_weighted baseline loss requires the L4 reliability map.")
        if reliability.dim() == 3:
            reliability = reliability.unsqueeze(1)
        bce = reliability_weighted_ecotone_soft_bce_loss(
            boundary_logits=logits,
            ecotone_label=target,
            ecotone_mask=mask,
            reliability=reliability,
        )
    elif loss_type == "reliability_balanced":
        if reliability is None:
            raise ValueError("reliability_balanced baseline loss requires the L4 reliability map.")
        if reliability.dim() == 3:
            reliability = reliability.unsqueeze(1)
        bce = reliability_balanced_ecotone_soft_bce_loss(
            boundary_logits=logits,
            ecotone_label=target,
            ecotone_mask=mask,
            reliability=reliability,
        )
    elif loss_type == "soft_bce":
        bce = ecotone_soft_bce_loss(
            boundary_logits=logits,
            ecotone_label=target,
            ecotone_mask=mask,
        )
    else:
        raise ValueError(f"Unsupported baseline loss {loss_type!r}.")
    loss = float(getattr(args, "bce_weight", 1.0)) * bce
    return loss, {
        "bce_loss": float(bce.detach().cpu().item()),
        "dice_loss": 0.0,
        "reliability_weighted_bce_loss": float(bce.detach().cpu().item()) if loss_type == "reliability_weighted" else 0.0,
        "reliability_balanced_bce_loss": float(bce.detach().cpu().item()) if loss_type == "reliability_balanced" else 0.0,
    }


def _prepare_targets(
    vegetation: Tensor,
    prior_batch: dict[str, Tensor],
    aligned_climate_validity: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    # Training is deliberately single-path: every deep baseline receives the
    # same L4 label, process-valid domain and reliability map. LC-derived
    # boundaries remain available only as explicitly named diagnostics.
    target = prior_batch["ecotone_label"].to(device=vegetation.device, dtype=torch.float32).clamp(0.0, 1.0)
    train_mask = _ecotone_training_mask(
        vegetation,
        aligned_climate_validity.to(device=vegetation.device),
        prior_batch["ecotone_mask"],
    )
    if "ecotone_reliability" not in prior_batch:
        raise KeyError("Unified L4 baseline training requires prior_batch['ecotone_reliability'].")
    reliability = prior_batch["ecotone_reliability"].to(
        device=vegetation.device,
        dtype=torch.float32,
    ).clamp(0.0, 1.0)
    valid_mask = train_mask
    return target, train_mask, reliability, valid_mask


def _shared_full_objective_forward(
    *,
    model: nn.Module,
    method: str,
    loss_fn: nn.Module,
    vegetation: Tensor,
    climate: Tensor,
    landcover: Tensor,
    complete_features: Tensor,
    aligned_climate_validity: Tensor,
    target: Tensor,
    train_mask: Tensor,
    reliability: Tensor,
    climate_stats: dict[str, dict[str, float]],
) -> tuple[Tensor, Tensor, dict[str, float]]:
    """Apply the same WS-Full output objective used by M3 to one baseline.

    The objective only consumes the common prediction, vegetation/climate
    observations and L4 targets.  Architecture-specific auxiliary heads remain
    a separately logged exception and are handled by the caller.
    """
    process_valid_mask, _, _ = _training_process_validity(
        vegetation,
        aligned_climate_validity,
    )
    teacher_probability: Tensor | None = None
    student_vegetation = vegetation
    student_climate = climate
    consistency_dropout_applied = False
    if (
        model.training
        and float(getattr(loss_fn, "weak_consistency_weight", 0.0)) != 0.0
        and float(getattr(loss_fn, "weak_consistency_month_dropout", 0.0)) > 0.0
    ):
        model.eval()
        try:
            with torch.no_grad():
                teacher_probability = torch.sigmoid(model(complete_features)).detach()
        finally:
            model.train()
        (
            student_vegetation,
            student_climate,
            _student_climate_target,
            _student_validity,
        ) = _apply_observation_month_dropout(
            vegetation,
            climate,
            climate,
            aligned_climate_validity,
            float(getattr(loss_fn, "weak_consistency_month_dropout", 0.0)),
        )
        consistency_dropout_applied = True

    student_features = (
        _build_model_input(
            method,
            student_vegetation,
            student_climate,
            landcover,
        )
        if consistency_dropout_applied
        else complete_features
    )
    logits = model(student_features)
    total_loss, diagnostics = loss_fn(
        boundary_logits=logits,
        landcover=None,
        z_all=None,
        veg_features=vegetation,
        x_climate=student_climate,
        x_climate_target=climate,
        climate_stats=climate_stats,
        valid_mask=process_valid_mask,
        ecotone_label=target,
        ecotone_mask=train_mask,
        ecotone_reliability=reliability,
        teacher_probability=teacher_probability,
    )
    scalar_parts = {
        name: float(value.detach().cpu().item())
        for name, value in diagnostics.items()
        if isinstance(value, Tensor) and value.numel() == 1
    }
    belt_loss = scalar_parts.get("ecotone_belt_loss", 0.0)
    loss_type = str(getattr(loss_fn, "ecotone_loss_type", "reliability_weighted"))
    scalar_parts.update(
        {
            "bce_loss": belt_loss,
            "dice_loss": 0.0,
            "reliability_weighted_bce_loss": belt_loss if loss_type == "reliability_weighted" else 0.0,
            "reliability_balanced_bce_loss": belt_loss if loss_type == "reliability_balanced" else 0.0,
        }
    )
    return logits, total_loss, scalar_parts


def _load_climate_context(args: argparse.Namespace) -> tuple[Any, dict[str, dict[str, float]]]:
    loader = build_climate_dataloader(
        city=args.city,
        root_dir=args.root_dir,
        batch_size=1,
        patch_size=args.climate_patch_size,
        num_workers=args.num_workers,
        shuffle=False,
        split="train",
        years=args.train_years,
        samples_per_epoch=1,
    )
    return loader.dataset, loader.dataset.normalization_stats


def _train_one_method(
    method: str,
    args: argparse.Namespace,
    device: torch.device,
    output_paths: dict[str, Path],
) -> tuple[nn.Module, dict[str, dict[str, float]], Path | None]:
    # Each method must be invariant to its position in --methods. This resets
    # initialization, dropout and sampler RNGs to the experiment seed.
    _set_seed(int(args.seed))
    feature_count = _model_input_channels(method)
    model = build_model(method, feature_count, args).to(device)
    loss_fn = build_loss(args, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    train_args = _training_args(args)
    vegetation_probe = build_vegetation_dataloader(
        city=args.city,
        root_dir=args.root_dir,
        batch_size=1,
        patch_size=train_args.patch_size,
        num_workers=args.num_workers,
        shuffle=False,
        split="test",
        years=args.train_years,
    )
    vegetation_dataset = vegetation_probe.dataset
    climate_dataset, climate_stats = _load_climate_context(args)
    stratified_sampler = _build_stratified_ecotone_sampler(train_args, vegetation_dataset.grid)
    log_path = output_paths["logs"] / "train_log.jsonl"
    start = time.perf_counter()
    best_selection = float("-inf")
    best_selection_path: Path | None = None
    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        epoch_losses: list[float] = []
        epoch_bce: list[float] = []
        epoch_dice: list[float] = []
        for step in range(1, int(args.steps_per_epoch) + 1):
            if stratified_sampler is not None:
                batch_windows, prior_batch, _sampler_diag = stratified_sampler.sample_batch(
                    batch_id=step,
                    epoch=epoch,
                    total_epochs=int(args.epochs),
                    batch_size=int(args.batch_size),
                )
            else:
                batch_windows, prior_batch, _sampler_diag = _sample_ecotone_training_batch(train_args, vegetation_dataset.grid)
            veg_batch = _vegetation_batch_for_windows(train_args, batch_windows, years=args.train_years, dataset=vegetation_dataset)
            landcover_batch = _landcover_batch_for_windows(train_args, batch_windows)
            climate_batch = _climate_batch_for_vegetation_windows(
                args=train_args,
                windows=batch_windows,
                years=args.train_years,
                climate_stats=climate_stats,
                vegetation_grid=vegetation_dataset.grid,
                dataset=climate_dataset,
            )
            vegetation, climate, landcover, features = _prepare_semantic_model_inputs(
                method,
                vegetation=veg_batch["veg"],
                climate_batch=climate_batch,
                landcover=landcover_batch["landcover"],
                device=device,
            )
            prior_batch = {key: value.to(device=device) for key, value in prior_batch.items()}
            target, train_mask, reliability, _valid = _prepare_targets(
                vegetation,
                prior_batch,
                climate_batch["aligned_valid_mask"],
            )
            logits, loss, loss_parts = _shared_full_objective_forward(
                model=model,
                method=method,
                loss_fn=loss_fn,
                vegetation=vegetation,
                climate=climate,
                landcover=landcover,
                complete_features=features,
                aligned_climate_validity=climate_batch["aligned_valid_mask"].to(device=device),
                target=target,
                train_mask=train_mask,
                reliability=reliability,
                climate_stats=climate_stats,
            )
            auxiliary_logits = getattr(model, "auxiliary_logits", None)
            auxiliary_loss = None
            auxiliary_parts = None
            if auxiliary_logits is not None:
                auxiliary_loss, auxiliary_parts = masked_bce_dice_loss(
                    auxiliary_logits,
                    target,
                    train_mask,
                    args,
                    reliability=reliability,
                )
                auxiliary_weight = float(args.official_aux_loss_weight)
                loss = loss + auxiliary_weight * auxiliary_loss
                loss_parts["official_aux_bce_loss"] = auxiliary_parts["bce_loss"]
                loss_parts["official_aux_loss_weight"] = auxiliary_weight
            else:
                loss_parts["official_aux_bce_loss"] = 0.0
                loss_parts["official_aux_loss_weight"] = 0.0
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if float(args.grad_max_norm) > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_max_norm))
            optimizer.step()
            loss_value = float(loss.detach().cpu().item())
            epoch_losses.append(loss_value)
            epoch_bce.append(loss_parts["bce_loss"])
            epoch_dice.append(loss_parts["dice_loss"])
            if step == 1 or step % max(int(args.log_interval), 1) == 0 or step == int(args.steps_per_epoch):
                row = {
                    "created_at": created_at(),
                    "run_id": str(getattr(args, "run_id", "")),
                    "epoch": epoch,
                    "step": step,
                    "global_step": (epoch - 1) * int(args.steps_per_epoch) + step,
                    "method": method,
                    "loss": loss_value,
                    **loss_parts,
                    "target_mean": float(target.detach().mean().cpu().item()),
                    "train_mask_ratio": float(train_mask.float().mean().detach().cpu().item()),
                    "reliability_mean": float(
                        (reliability.float() * train_mask.float()).sum().detach().cpu().item()
                        / train_mask.float().sum().clamp_min(1.0).detach().cpu().item()
                    ),
                    "prob_mean": float(torch.sigmoid(logits).detach().mean().cpu().item()),
                }
                with log_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(_json_value(row), sort_keys=True) + "\n")
                print(
                    f"[{_timestamp()}] {METHOD_DISPLAY[method]} epoch={epoch}/{int(args.epochs)} "
                    f"step={step}/{int(args.steps_per_epoch)} loss={loss_value:.5f} "
                    f"bce={loss_parts['bce_loss']:.5f} dice={loss_parts['dice_loss']:.5f} "
                    f"elapsed={_format_duration(time.perf_counter() - start)}",
                    flush=True,
                )
            # Gradients and official auxiliary heads are not needed after the
            # optimizer update. Releasing them here prevents the final step of
            # an epoch from staying resident during full-map validation.
            optimizer.zero_grad(set_to_none=True)
            if hasattr(model, "auxiliary_logits"):
                model.auxiliary_logits = None
            del (
                logits,
                loss,
                loss_parts,
                auxiliary_logits,
                auxiliary_loss,
                auxiliary_parts,
                target,
                train_mask,
                reliability,
                _valid,
                features,
                landcover,
                climate,
                vegetation,
                climate_batch,
                landcover_batch,
                veg_batch,
                prior_batch,
                batch_windows,
                _sampler_diag,
            )
        print(
            f"[{_timestamp()}] {METHOD_DISPLAY[method]} epoch={epoch} done: "
            f"loss={np.mean(epoch_losses):.5f} bce={np.mean(epoch_bce):.5f} dice={np.mean(epoch_dice):.5f}",
            flush=True,
        )
        if int(args.checkpoint_interval) > 0 and epoch % int(args.checkpoint_interval) == 0:
            _save_checkpoint(output_paths["checkpoints"] / "latest.pt", model, args, climate_stats, method, epoch)
        if int(args.eval_interval_epochs) > 0 and epoch % int(args.eval_interval_epochs) == 0:
            full_args = _full_map_eval_args(args)
            # Training and validation use separate raster readers. Close the
            # training handles here; the lazy dataset reopens them next epoch.
            _close_dataset(vegetation_dataset)
            _release_process_memory(device)
            memory_text = _process_memory_text()
            if memory_text:
                print(
                    f"[{_timestamp()}] {METHOD_DISPLAY[method]} memory before validation: "
                    f"{memory_text}",
                    flush=True,
                )
            summary = evaluate_model(
                model,
                method,
                full_args,
                climate_stats,
                device,
                output_paths,
                suffix=f"epoch_{epoch:03d}",
                save_predictions=False,
                thresholds=_checkpoint_selection_thresholds(full_args),
            )
            _release_process_memory(device)
            memory_text = _process_memory_text()
            if memory_text:
                print(
                    f"[{_timestamp()}] {METHOD_DISPLAY[method]} memory after validation release: "
                    f"{memory_text}",
                    flush=True,
                )
            _save_checkpoint(output_paths["checkpoints"] / f"epoch_{epoch:03d}.pt", model, args, climate_stats, method, epoch, summary=summary)
            selection_score = float(summary["best_selection"]["model_selection_score"])
            if selection_score >= best_selection:
                best_selection = selection_score
                best_selection_path = output_paths["checkpoints"] / "best_clean_score.pt"
                _save_checkpoint(best_selection_path, model, args, climate_stats, method, epoch, summary=summary)
                print(
                    f"[{_timestamp()}] {METHOD_DISPLAY[method]} updated best_clean_score.pt: "
                    f"epoch={epoch} clean_score={selection_score:.4f} "
                    f"coupling_topk={summary['best_selection'].get('veg_climate_coupling_topk_overlap', 0.0):.4f}",
                    flush=True,
                )
            _release_process_memory(device)
    _save_checkpoint(output_paths["checkpoints"] / "final.pt", model, args, climate_stats, method, int(args.epochs))
    return model, climate_stats, best_selection_path


def _save_checkpoint(
    path: Path,
    model: nn.Module,
    args: argparse.Namespace,
    climate_stats: dict[str, dict[str, float]],
    method: str,
    epoch: int,
    summary: dict[str, Any] | None = None,
) -> None:
    publication_summary = dict(summary or {})
    publication_summary.pop("best_f1", None)
    publication_summary.pop("best_tolerant_f1", None)
    if "best_selection" in publication_summary:
        publication_summary["best_selection"] = publication_metric_row(
            dict(publication_summary["best_selection"])
        )
    payload = {
        "created_at": created_at(),
        "method": method,
        "display_name": METHOD_DISPLAY[method],
        "category": METHOD_CATEGORY[method],
        "source_url": METHOD_SOURCES.get(method, ""),
        "official_source": dict(getattr(model, "official_source_metadata", {})),
        "input_kind": _method_input_kind(method),
        "initialization": "scratch",
        "pretrained": False,
        "epoch": int(epoch),
        "global_step": int(epoch) * int(args.steps_per_epoch),
        "training_budget": training_budget_record(
            args,
            family="deep_baseline",
            actual_optimizer_steps=int(epoch) * int(args.steps_per_epoch),
        ),
        "model_state": model.state_dict(),
        "config": vars(args),
        "feature_names": temporal_feature_names() if _method_input_kind(method) == "full_temporal" else feature_names(),
        "climate_stats": climate_stats,
        "summary": publication_summary,
        "validation_metadata": (
            {
                "criterion": "generalized_ecotone_clean_score",
                "years": list(args.val_years),
                "best_selection": publication_summary.get("best_selection", {}),
                "evaluated_thresholds": publication_summary.get("evaluated_thresholds", []),
                "threshold_role": publication_summary.get("threshold_role", ""),
            }
            if summary
            else None
        ),
    }
    torch.save(payload, path)


def _load_model_checkpoint(model: nn.Module, path: Path, device: torch.device) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    return checkpoint


def _write_rows(
    output_paths: dict[str, Path],
    rows: list[dict[str, float]],
    suffix: str | None = None,
    stem_override: str | None = None,
) -> tuple[Path, Path]:
    stem = stem_override or ("threshold_sweep" if suffix is None else f"threshold_sweep_{suffix}")
    json_path = output_paths["metrics"] / f"{stem}.json"
    csv_path = output_paths["metrics"] / f"{stem}.csv"
    generated = created_at()
    publication_rows = [{"created_at": generated, **publication_metric_row(row)} for row in rows]
    json_path.write_text(json.dumps(_json_value(publication_rows), indent=2, sort_keys=True), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(publication_rows[0].keys()))
        writer.writeheader()
        writer.writerows(publication_rows)
    write_table_bundle(
        output_dir=output_paths["landcover_diagnostics"],
        stem=f"{stem}_lc_diagnostics",
        rows=[landcover_diagnostic_row(row) for row in rows],
        artifact_type="landcover_threshold_diagnostic",
        metadata={"selection_role": "diagnostic_only"},
    )
    return json_path, csv_path


def _write_probability_quality(
    output_paths: dict[str, Path],
    quality: dict[str, float],
    suffix: str | None = None,
    stem_override: str | None = None,
) -> tuple[Path, Path]:
    stem = stem_override or ("probability_quality" if suffix is None else f"probability_quality_{suffix}")
    json_path = output_paths["metrics"] / f"{stem}.json"
    csv_path = output_paths["metrics"] / f"{stem}.csv"
    payload = {"created_at": created_at(), **quality}
    json_path.write_text(json.dumps(_json_value(payload), indent=2, sort_keys=True), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(payload.keys()))
        writer.writeheader()
        writer.writerow(payload)
    return json_path, csv_path


_FULL_MAP_STATIC_REFERENCE_NAMES = (
    "weak_boundary",
    "lc_diagnostic_mask",
    "clean_valid_mask",
    "veg_gradient_target",
    "climate_gradient_target",
    "veg_climate_coupling_target",
)


def _full_map_reference_signature(
    args: argparse.Namespace,
    years: Sequence[int],
    output_shape: tuple[int, int],
    climate_stats: dict[str, dict[str, float]],
) -> str:
    """Return a deterministic signature for model-independent validation maps."""
    relevant_keys = (
        "city",
        "root_dir",
        "patch_size",
        "stride",
        "merge_mode",
        "merge_sigma_scale",
        "climate_patch_size",
        "clean_vegetation_min_original_fraction",
        "weak_boundary_dilation",
        "weak_boundary_ignore_ids",
        "weak_boundary_majority_kernel",
        "weak_boundary_min_patch_pixels",
        "weak_boundary_connectivity",
        "weak_boundary_ignore_buffer",
        "weak_boundary_veg_gradient_quantile",
        "physics_broad_gradient_weight",
        "physics_heterogeneity_weight",
        "physics_local_kernel_size",
    )
    payload = {
        "schema": "semantic_full_map_static_references_v1",
        "years": [int(year) for year in years],
        "output_shape": [int(value) for value in output_shape],
        "config": {
            key: _json_value(getattr(args, key, None))
            for key in relevant_keys
        },
        "climate_stats": _json_value(climate_stats),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()


class _DiskBackedReferenceMap(dict):
    """Tensor views of static references with explicitly closable mmap owners."""

    def __init__(self, arrays: dict[str, np.memmap]) -> None:
        super().__init__({name: torch.from_numpy(array) for name, array in arrays.items()})
        self._arrays = arrays

    def close(self) -> None:
        # Tensor views must be dropped before their underlying file mappings.
        self.clear()
        arrays, self._arrays = self._arrays, {}
        for array in arrays.values():
            mapping = getattr(array, "_mmap", None)
            if mapping is not None and not mapping.closed:
                mapping.close()


def _close_full_map_reference_cache(references: dict[str, Tensor] | None) -> None:
    """Explicitly close disk-backed full-map references when present."""
    close = getattr(references, "close", None)
    if callable(close):
        close()


def _load_full_map_reference_cache(
    cache_dir: Path,
    *,
    signature: str,
    output_shape: tuple[int, int],
) -> dict[str, Tensor] | None:
    """Load static full-map references as disk-backed NumPy mappings."""
    manifest_path = cache_dir / "manifest.json"
    if not manifest_path.is_file():
        return None
    arrays: dict[str, np.memmap] = {}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("signature") != signature:
            return None
        expected_shape = (1, int(output_shape[0]), int(output_shape[1]))
        for name in _FULL_MAP_STATIC_REFERENCE_NAMES:
            path = cache_dir / f"{name}.npy"
            array = np.load(path, mmap_mode="r+")
            if tuple(array.shape) != expected_shape or array.dtype != np.float32:
                mapping = getattr(array, "_mmap", None)
                if mapping is not None:
                    mapping.close()
                for opened in arrays.values():
                    opened._mmap.close()
                return None
            arrays[name] = array
        return _DiskBackedReferenceMap(arrays)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        for array in arrays.values():
            mapping = getattr(array, "_mmap", None)
            if mapping is not None and not mapping.closed:
                mapping.close()
        return None


def _write_full_map_reference_cache(
    cache_dir: Path,
    *,
    signature: str,
    references: dict[str, Tensor],
) -> None:
    """Atomically persist model-independent references for later epochs."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}
    for name in _FULL_MAP_STATIC_REFERENCE_NAMES:
        value = references[name].detach().cpu().float().contiguous().numpy()
        temporary_path = cache_dir / f".{name}.tmp.npy"
        final_path = cache_dir / f"{name}.npy"
        np.save(temporary_path, value, allow_pickle=False)
        temporary_path.replace(final_path)
        files[name] = final_path.name
    manifest = {
        "schema": "semantic_full_map_static_references_v1",
        "signature": str(signature),
        "files": files,
    }
    temporary_manifest = cache_dir / ".manifest.tmp.json"
    temporary_manifest.write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temporary_manifest.replace(cache_dir / "manifest.json")


def evaluate_model(
    model: nn.Module,
    method: str,
    args: argparse.Namespace,
    climate_stats: dict[str, dict[str, float]],
    device: torch.device,
    output_paths: dict[str, Path],
    suffix: str | None = None,
    save_predictions: bool = True,
    thresholds: Sequence[float] | None = None,
    final_test: bool = False,
) -> dict[str, Any]:
    years = list(args.years or args.val_years or DEFAULT_VAL_YEARS)
    eval_args = args
    if _method_input_kind(method) == "full_temporal":
        # Full-temporal models are constructed at the native training-patch grid.
        # Evaluate them with native-resolution sliding tiles instead of
        # shrinking a larger tile and then upsampling its boundary logits.
        eval_args = argparse.Namespace(**vars(args))
        eval_args.patch_size = int(args.temporal_model_input_size)
        eval_args.stride = min(int(args.stride), max(int(eval_args.patch_size) // 2, 1))
    # Full-map reader recycling below must happen in the process that owns the
    # GDAL handles.  Worker processes would keep their private readers and
    # native caches alive across the entire pass.  This is an I/O scheduling
    # choice only; sample order, windows and model inputs are unchanged.
    if int(getattr(eval_args, "num_workers", 0)) != 0:
        eval_args = argparse.Namespace(**vars(eval_args))
        eval_args.num_workers = 0
        print(
            f"[{_timestamp()}] {METHOD_DISPLAY[method]} full-map evaluation "
            "uses num_workers=0 for bounded GDAL memory",
            flush=True,
        )
    vegetation_loader, landcover_loader, climate_loader, windows, grid = _build_eval_loaders(
        eval_args,
        years,
        climate_stats,
    )
    output_shape = (int(grid.height), int(grid.width))
    reference_cache_dir = output_paths["root"] / "full_map_static_reference_cache"
    reference_signature = _full_map_reference_signature(
        eval_args,
        years,
        output_shape,
        climate_stats,
    )
    static_references = _load_full_map_reference_cache(
        reference_cache_dir,
        signature=reference_signature,
        output_shape=output_shape,
    )
    reference_cache_hit = static_references is not None
    print(
        f"[{_timestamp()}] {METHOD_DISPLAY[method]} static-reference cache: "
        f"{'hit' if reference_cache_hit else 'miss'}",
        flush=True,
    )
    merger = StreamingMultiMapMerger(
        output_shape,
        merge_mode=str(eval_args.merge_mode),
        merge_sigma_scale=float(eval_args.merge_sigma_scale),
        seam_key="boundary_probability",
    )
    model.eval()
    start = time.perf_counter()
    processed = 0
    cleanup_interval = max(
        int(getattr(args, "eval_memory_cleanup_interval_batches", 250)),
        1,
    )
    with torch.no_grad():
        for batch_index, (veg_batch, landcover_batch) in enumerate(zip(vegetation_loader, landcover_loader), 1):
            batch_windows = _windows_from_batch(veg_batch)
            climate_batch = _climate_batch_for_vegetation_windows(
                args=eval_args,
                windows=batch_windows,
                years=years,
                climate_stats=climate_stats,
                vegetation_grid=vegetation_loader.dataset.grid,
                dataset=climate_loader.dataset,
            )
            vegetation, climate, landcover, features = _prepare_semantic_model_inputs(
                method,
                vegetation=veg_batch["veg"],
                climate_batch=climate_batch,
                landcover=landcover_batch["landcover"],
                device=device,
            )
            probability = torch.sigmoid(model(features)).detach().cpu()
            batch_maps: dict[str, Tensor] = {"boundary_probability": probability}
            if not reference_cache_hit:
                weak_boundary, valid_mask = landcover_to_diagnostic_boundary(
                    landcover.detach().cpu(),
                    **_weak_boundary_kwargs(args, vegetation.detach().cpu()),
                )
                clean_reference = _build_clean_evaluation_patch(
                    vegetation=vegetation,
                    climate=climate,
                    aligned_climate_validity=climate_batch["aligned_valid_mask"],
                    landcover=landcover,
                    climate_stats=climate_stats,
                    args=eval_args,
                )
                batch_maps.update(
                    {
                        "weak_boundary": weak_boundary.detach().cpu().float(),
                        "lc_diagnostic_mask": valid_mask.detach().cpu().float(),
                        "clean_valid_mask": clean_reference["clean_valid_mask"].detach().cpu().float(),
                        "veg_gradient_target": clean_reference["veg_gradient_target"].detach().cpu().float(),
                        "climate_gradient_target": clean_reference["climate_gradient_target"].detach().cpu().float(),
                        "veg_climate_coupling_target": clean_reference[
                            "veg_climate_coupling_target"
                        ].detach().cpu().float(),
                    }
                )
            merger.update(batch_maps, batch_windows)
            processed += len(batch_windows)
            if hasattr(model, "auxiliary_logits"):
                model.auxiliary_logits = None
            if not reference_cache_hit:
                del weak_boundary, valid_mask, clean_reference
            del (
                batch_maps,
                probability,
                features,
                landcover,
                climate,
                vegetation,
                climate_batch,
                batch_windows,
                landcover_batch,
                veg_batch,
            )
            recycled = batch_index % cleanup_interval == 0
            recycle_before_rss = _process_rss_gib() if recycled else None
            if recycled:
                _close_loader_dataset(landcover_loader)
                _close_loader_dataset(vegetation_loader)
                _release_process_host_memory()
            if batch_index == 1 or processed >= len(windows) or batch_index % max(int(args.progress_interval), 1) == 0:
                rss_gib = _process_rss_gib()
                rss_text = "" if rss_gib is None else f" rss={rss_gib:.2f}GiB"
                recycle_text = ""
                if recycled:
                    if recycle_before_rss is not None and rss_gib is not None:
                        recycle_text = (
                            f" native-cache=recycled({recycle_before_rss:.2f}->{rss_gib:.2f}GiB)"
                        )
                    else:
                        recycle_text = " native-cache=recycled"
                print(
                    f"[{_timestamp()}] {METHOD_DISPLAY[method]} eval progress: "
                    f"{processed}/{len(windows)} windows "
                    f"elapsed={_format_duration(time.perf_counter() - start)}{rss_text}{recycle_text}",
                    flush=True,
                )
    # Release the final reader/cache segment before full-raster finalize
    # allocates its merged and seam diagnostic tensors.
    _close_loader_dataset(landcover_loader)
    _close_loader_dataset(vegetation_loader)
    _release_process_memory(device)
    # Official 2-D adapters retain an auxiliary tensor as a module attribute.
    # It is needed only for the training loss; keeping the final validation
    # batch alive during CPU full-map metrics unnecessarily reserves GPU RAM.
    if hasattr(model, "auxiliary_logits"):
        model.auxiliary_logits = None
    if device.type == "cuda":
        torch.cuda.empty_cache()
    merged_maps, overlap_disagreement_map, overlap_count_map = merger.finalize()
    # ``finalize`` creates independent merged tensors.  Release the weighted
    # sums, float64 seam accumulators and count map before rank/morphology
    # metrics allocate their own full-raster workspaces.
    del merger
    if overlap_disagreement_map is None or overlap_count_map is None:
        raise RuntimeError("Baseline overlap diagnostics were not initialized.")
    merged_probability = merged_maps["boundary_probability"]
    if reference_cache_hit:
        assert static_references is not None
        merged_weak = static_references["weak_boundary"]
        merged_lc_diagnostic = static_references["lc_diagnostic_mask"]
        merged_clean_valid = static_references["clean_valid_mask"]
        merged_ecological = static_references["veg_gradient_target"]
        merged_climate_reference = static_references["climate_gradient_target"]
        merged_coupling_reference = static_references["veg_climate_coupling_target"]
    else:
        merged_weak = (merged_maps["weak_boundary"] > 0.5).float()
        merged_lc_diagnostic = (merged_maps["lc_diagnostic_mask"] > 0.5).float()
        merged_clean_valid = (merged_maps["clean_valid_mask"] > 0.5).float()
        merged_ecological = merged_maps["veg_gradient_target"]
        merged_climate_reference = merged_maps["climate_gradient_target"]
        merged_coupling_reference = merged_maps["veg_climate_coupling_target"]
        (
            merged_ecological,
            merged_climate_reference,
            merged_coupling_reference,
        ) = _normalize_clean_full_map_references(
            clean_valid_mask=merged_clean_valid,
            vegetation_gradient_target=merged_ecological,
            climate_gradient_target=merged_climate_reference,
            coupling_target=merged_coupling_reference,
        )
        cache_values = {
            "weak_boundary": merged_weak,
            "lc_diagnostic_mask": merged_lc_diagnostic,
            "clean_valid_mask": merged_clean_valid,
            "veg_gradient_target": merged_ecological,
            "climate_gradient_target": merged_climate_reference,
            "veg_climate_coupling_target": merged_coupling_reference,
        }
        _write_full_map_reference_cache(
            reference_cache_dir,
            signature=reference_signature,
            references=cache_values,
        )
        static_references = _load_full_map_reference_cache(
            reference_cache_dir,
            signature=reference_signature,
            output_shape=output_shape,
        )
        if static_references is None:
            raise RuntimeError("Failed to reopen the completed static-reference cache.")
        del cache_values
        merged_weak = static_references["weak_boundary"]
        merged_lc_diagnostic = static_references["lc_diagnostic_mask"]
        merged_clean_valid = static_references["clean_valid_mask"]
        merged_ecological = static_references["veg_gradient_target"]
        merged_climate_reference = static_references["climate_gradient_target"]
        merged_coupling_reference = static_references["veg_climate_coupling_target"]
    base_maps = {
        "weak_boundary": merged_weak,
        "clean_valid_mask": merged_clean_valid,
        "lc_diagnostic_mask": merged_lc_diagnostic,
        "ecological_target": merged_ecological,
        "veg_gradient_target": merged_ecological,
        "climate_gradient_target": merged_climate_reference,
        "veg_climate_coupling_target": merged_coupling_reference,
        "crop_overlap_disagreement": overlap_disagreement_map,
        "crop_overlap_count": overlap_count_map,
    }
    del merged_maps
    _release_process_memory(device)
    if bool(getattr(args, "use_ecotone_prior", False)):
        full_window = {
            "row_off": 0,
            "col_off": 0,
            "height": int(grid.height),
            "width": int(grid.width),
        }
        full_prior = _ecotone_prior_batch_for_windows(args, [full_window])
        base_maps["ecotone_label"] = full_prior["ecotone_label"][0]
        base_maps["ecotone_mask"] = full_prior["ecotone_mask"][0].float()
        if "landcover_transition_diagnostic" in full_prior:
            base_maps["landcover_transition_diagnostic"] = full_prior[
                "landcover_transition_diagnostic"
            ][0]
    metric_thresholds = (
        list(_threshold_values(args))
        if thresholds is None
        else [float(value) for value in thresholds]
    )
    print(
        f"[{_timestamp()}] {METHOD_DISPLAY[method]} computing full-map metrics: "
        f"thresholds={len(metric_thresholds)}",
        flush=True,
    )
    rows = _threshold_sweep_rows_from_maps(
        args,
        merged_probability,
        base_maps,
        thresholds=metric_thresholds,
    )
    json_path, csv_path = _write_rows(
        output_paths,
        rows,
        suffix=suffix,
        stem_override="final_test_metrics" if final_test else None,
    )
    quality = probability_quality_metrics(
        probability=merged_probability,
        ecological_target=merged_coupling_reference,
        valid_mask=merged_clean_valid,
    )
    quality_json_path, quality_csv_path = _write_probability_quality(
        output_paths,
        quality,
        suffix=suffix,
        stem_override="final_test_probability_quality" if final_test else None,
    )
    if final_test:
        if len(rows) != 1:
            raise RuntimeError("Final test must evaluate exactly one frozen threshold.")
        best_f1 = best_tolerant = best_selection = rows[0]
        selected_path: str | Path = ""
    else:
        best_f1, best_tolerant, best_selection = _best_threshold_rows(rows)
        selected_path = _write_selected_thresholds(output_paths, best_f1, best_tolerant, best_selection)
    tag = "_final_test" if final_test else ("" if suffix is None else f"_{suffix}")
    prediction_base = output_paths["predictions"] / f"{args.city}_{method}_prob{tag}"
    prediction_npy = ""
    prediction_tif = ""
    if save_predictions:
        export_probability = _mask_probability_to_clean_domain(
            merged_probability,
            merged_clean_valid,
        )
        prediction_npy = str(prediction_base.with_suffix(".npy"))
        prediction_tif = str(prediction_base.with_suffix(".tif"))
        np.save(prediction_base.with_suffix(".npy"), export_probability.numpy().astype("float32"))
        save_boundary_heatmap(
            prediction_base.with_suffix(".png"),
            export_probability,
            title=f"{args.city} {METHOD_DISPLAY[method]} probability",
        )
        _write_probability_tif(
            prediction_base.with_suffix(".tif"),
            probability=export_probability,
            vegetation_dataset=vegetation_loader.dataset,
        )
    result = {
        "method": METHOD_DISPLAY[method],
        "method_key": method,
        "category": METHOD_CATEGORY[method],
        "initialization": "scratch",
        "source_url": METHOD_SOURCES.get(method, ""),
        "threshold_sweep_json": str(json_path),
        "threshold_sweep_csv": str(csv_path),
        "selected_thresholds": str(selected_path),
        "probability_quality_json": str(quality_json_path),
        "probability_quality_csv": str(quality_csv_path),
        "probability_quality": quality,
        "best_f1": best_f1,
        "best_tolerant_f1": best_tolerant,
        "best_selection": best_selection,
        "prediction_npy": prediction_npy,
        "prediction_tif": prediction_tif,
        "evaluation_patch_size": int(eval_args.patch_size),
        "evaluation_stride": int(eval_args.stride),
        "evaluated_thresholds": list(metric_thresholds),
        "threshold_role": (
            "frozen_final_test"
            if final_test
            else (
                "epoch_checkpoint_selection"
                if len(metric_thresholds) == 1
                else "validation_diagnostic_sweep"
            )
        ),
    }
    # The result contains scalars and paths only.  Drop every full-map
    # reference before the next training epoch so WSL/Linux does not carry the
    # previous validation high-water mark into the next one.
    del base_maps
    if "export_probability" in locals():
        del export_probability
    del merged_probability, merged_weak, merged_lc_diagnostic, merged_clean_valid
    del merged_ecological, merged_climate_reference, merged_coupling_reference
    del overlap_disagreement_map, overlap_count_map
    _close_full_map_reference_cache(static_references)
    del static_references
    if "full_prior" in locals():
        del full_prior
    _close_loader_dataset(vegetation_loader)
    _close_loader_dataset(landcover_loader)
    del vegetation_loader, landcover_loader, climate_loader, windows, grid
    _release_process_memory(device)
    return result


def run(args: argparse.Namespace) -> None:
    _validate_unified_comparison_protocol(args)
    _set_seed(int(args.seed))
    years = validate_validation_sweep(
        args.years or list(args.val_years or DEFAULT_VAL_YEARS),
        args.val_years,
        args.test_years,
    )
    args.years = years
    args.thresholds = list(DEFAULT_THRESHOLD_GRID)
    args.epoch_checkpoint_thresholds = _checkpoint_selection_thresholds(args)
    args.epoch_checkpoint_threshold_role = "fixed_main_probability_threshold"
    args.validation_diagnostic_threshold_grid = list(DEFAULT_THRESHOLD_GRID)
    device = _resolve_device(str(args.device))
    root = Path(args.output_dir)
    for method in args.methods:
        frozen_path = root / method / "metrics" / "frozen_final_test.json"
        if frozen_path.exists():
            raise FileExistsError(
                f"Frozen comparison manifest already exists: {frozen_path}. "
                "Use a new output directory instead of re-selecting."
            )
    # The comparison root is only a container. All mutable artifacts are
    # method-local so independent machines/runs can be synchronized safely.
    root.mkdir(parents=True, exist_ok=True)
    for method in args.methods:
        args.run_id = run_id()
        method_start = time.perf_counter()
        print(f"\n[{_timestamp()}] === Semantic baseline: {METHOD_DISPLAY[method]} ===", flush=True)
        method_paths = _mkdirs(root / method)
        _write_resolved_config(method_paths, args)
        (method_paths["root"] / "feature_names.json").write_text(
            json.dumps(feature_names(), indent=2),
            encoding="utf-8",
        )
        (method_paths["root"] / "temporal_feature_names.json").write_text(
            json.dumps(temporal_feature_names(), indent=2),
            encoding="utf-8",
        )
        model, climate_stats, best_clean_path = _train_one_method(method, args, device, method_paths)
        if best_clean_path is not None and best_clean_path.exists():
            checkpoint = _load_model_checkpoint(model, best_clean_path, device)
            print(
                f"[{_timestamp()}] {METHOD_DISPLAY[method]} final threshold sweep uses "
                f"best_clean_score checkpoint: {best_clean_path} epoch={checkpoint.get('epoch')}",
                flush=True,
            )
        else:
            print(
                f"[{_timestamp()}] {METHOD_DISPLAY[method]} final threshold sweep uses final checkpoint "
                "(no epoch checkpoint selection was run).",
                flush=True,
            )
        summary = evaluate_model(model, method, args, climate_stats, device, method_paths)
        _save_checkpoint(method_paths["checkpoints"] / "final_with_metrics.pt", model, args, climate_stats, method, int(args.epochs), summary=summary)
        if best_clean_path is None or not best_clean_path.exists():
            raise RuntimeError(
                f"{METHOD_DISPLAY[method]} has no validation-selected best_clean_score.pt; "
                "enable validation checkpoint selection before freezing final testing."
            )
        frozen_path = write_frozen_comparison_manifest(
            path=method_paths["metrics"] / "frozen_final_test.json",
            family="semantic_segmentation_baseline",
            method=method,
            city=args.city,
            selection_years=years,
            val_years=args.val_years,
            test_years=args.test_years,
            best_selection=summary["best_selection"],
            evaluation=evaluation_settings(args, FROZEN_EVALUATION_KEYS),
            artifact_path=best_clean_path,
            artifact_kind="torch_checkpoint",
            metadata={
                "display_name": METHOD_DISPLAY[method],
                "category": METHOD_CATEGORY[method],
                "source_url": METHOD_SOURCES.get(method, ""),
                "initialization": "scratch",
                "pretrained": False,
                "input_kind": _method_input_kind(method),
                "official_source": dict(getattr(model, "official_source_metadata", {})),
                "actual_optimizer_steps": int(args.epochs) * int(args.steps_per_epoch),
                "training_run_id": str(args.run_id),
            },
        )
        summary["frozen_final_test"] = str(frozen_path)
        export_jsonl_table(
            source=method_paths["logs"] / "train_log.jsonl",
            output_dir=method_paths["tables"],
            stem="training_curve",
            artifact_type="deep_baseline_training_curve",
            metadata={
                "run_id": str(args.run_id),
                "method": method,
                "seed": int(args.seed),
            },
        )
        selection = summary["best_selection"]
        print(
            f"[{_timestamp()}] {METHOD_DISPLAY[method]} fixed display threshold="
            f"{selection['threshold']:.2f} "
            f"clean_score={selection.get('clean_score', selection['model_selection_score']):.4f} "
            f"coupling_topk={selection.get('veg_climate_coupling_topk_overlap', 0.0):.4f}",
            flush=True,
        )
        print(
            f"[{_timestamp()}] LC shortcut diagnostics saved separately: "
            f"{method_paths['landcover_diagnostics']}; "
            f"elapsed={_format_duration(time.perf_counter() - method_start)}",
            flush=True,
        )
    print(
        f"\n[{_timestamp()}] Semantic baseline run finished; "
        "method-local frozen manifests are the validation summary source.",
        flush=True,
    )


def run_final_test(args: argparse.Namespace) -> None:
    """Load one frozen segmentation checkpoint and evaluate it once on test_years."""
    if not args.frozen_evaluation:
        raise ValueError("--frozen-evaluation is required for final-test mode.")
    explicit = set(getattr(args, "explicit_cli_dests", []))
    forbidden = sorted(explicit & {"methods", "years", "val_years", "test_years", "thresholds", "boundary_threshold"})
    if forbidden:
        raise ValueError(
            "final-test takes method, years, and threshold from the frozen manifest; "
            f"remove CLI overrides for: {forbidden}."
        )
    manifest_path = Path(args.frozen_evaluation).resolve()
    manifest = load_frozen_comparison_manifest(
        manifest_path,
        expected_family="semantic_segmentation_baseline",
    )
    artifact_path = Path(manifest["artifact"]["path"])
    checkpoint = torch.load(artifact_path, map_location="cpu")
    method = str(checkpoint.get("method", manifest["method"]))
    if method != str(manifest["method"]):
        raise ValueError(
            f"Frozen segmentation method mismatch: manifest={manifest['method']!r}, checkpoint={method!r}."
        )
    saved_config = checkpoint.get("config")
    if isinstance(saved_config, dict):
        runtime_keys = {
            "mode",
            "runner_mode",
            "device",
            "output_dir",
            "frozen_evaluation",
            "years",
            "val_years",
            "test_years",
            "thresholds",
            "boundary_threshold",
            "methods",
            "explicit_cli_dests",
        }
        for key, value in saved_config.items():
            if key not in runtime_keys:
                setattr(args, key, value)
    apply_frozen_comparison_args(args, manifest)
    _validate_unified_comparison_protocol(args)
    device = _resolve_device(str(args.device))
    build_args = argparse.Namespace(**vars(args))
    if method in OFFICIAL_SOURCE_SPECS:
        # The complete checkpoint immediately overwrites every parameter, so
        # reconstructing with pretrained=True would only trigger an unnecessary
        # network download and make frozen evaluation non-portable.
        build_args.official_pretrained = False
    model = build_model(method, _model_input_channels(method), build_args).to(device)
    model.load_state_dict(checkpoint["model_state"])
    climate_stats = checkpoint.get("climate_stats")
    if climate_stats is None:
        raise KeyError("Frozen semantic checkpoint has no climate_stats.")
    output_paths = _mkdirs(final_test_output_dir(manifest_path))
    receipt_path, lock_path = acquire_final_test_lock(manifest_path)
    try:
        _write_resolved_config(output_paths, args)
        frozen_threshold = float(manifest["selection"]["threshold"])
        summary = evaluate_model(
            model,
            method,
            args,
            climate_stats,
            device,
            output_paths,
            save_predictions=True,
            thresholds=[frozen_threshold],
            final_test=True,
        )
        result_path = Path(summary["threshold_sweep_json"])
        canonical_result = write_final_test_artifact(
            output_paths=output_paths,
            run={
                "family": "deep_baseline",
                "method": method,
                "variant": method,
                "seed": int(args.seed),
                "track": "scratch",
                "city": str(args.city),
            },
            protocol={
                "name": str(getattr(args, "experiment_protocol", "paper")),
                "training_budget": training_budget_record(
                    args,
                    family="deep_baseline",
                    actual_optimizer_steps=int(
                        manifest.get("metadata", {}).get(
                            "actual_optimizer_steps",
                            int(args.epochs) * int(args.steps_per_epoch),
                        )
                    ),
                ),
                "train_years": [int(year) for year in args.train_years],
                "validation_years": [int(year) for year in args.val_years],
                "test_years": [int(year) for year in args.test_years],
                "target": "L4",
                "input_kind": _method_input_kind(method),
                "pretrained": bool(manifest.get("metadata", {}).get("pretrained", False)),
            },
            selection={
                "threshold": frozen_threshold,
                "selected_on": "validation",
                "criterion": "predefined_boundary_threshold",
                "role": "frozen_binary_display",
            },
            metrics=publication_metric_row(summary["best_selection"]),
            probability_quality=summary.get("probability_quality", {}),
            artifacts={"legacy_result": str(result_path.resolve())},
        )
        write_final_test_receipt(
            receipt_path=receipt_path,
            manifest_path=manifest_path,
            result_path=result_path,
            years=args.test_years,
            threshold=frozen_threshold,
        )
        print(
            f"[{_timestamp()}] Frozen semantic final test complete: method={method} "
            f"years={args.test_years} threshold={frozen_threshold:.2f}; "
            f"canonical_result={canonical_result}",
            flush=True,
        )
    finally:
        lock_path.unlink(missing_ok=True)


def _synchronize_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _representative_profile_inputs(
    args: argparse.Namespace,
    device: torch.device,
    climate_stats: dict[str, dict[str, float]],
    method: str,
) -> tuple[Tensor, Tensor, Tensor, Tensor, list[int]]:
    """Load one real validation batch through the canonical model adapter."""
    if args.profile_time_steps is not None:
        raise ValueError(
            "Unified profile mode uses the complete real temporal sequence; "
            "remove --profile-time-steps and select periods with --years."
        )
    years = [int(year) for year in (args.years or args.val_years or DEFAULT_VAL_YEARS)]
    profile_args = argparse.Namespace(**vars(args))
    profile_args.eval_batch_size = max(int(args.profile_batch_size), 1)
    profile_args.patch_size = (
        int(args.temporal_model_input_size)
        if _method_input_kind(method) == "full_temporal"
        else int(args.train_patch_size)
    )
    profile_args.stride = min(
        int(args.stride),
        max(int(profile_args.patch_size) // 2, 1),
    )
    vegetation_loader, landcover_loader, climate_loader, _windows, _grid = _build_eval_loaders(
        profile_args,
        years,
        climate_stats,
    )
    veg_batch = next(iter(vegetation_loader))
    landcover_batch = next(iter(landcover_loader))
    batch_windows = _windows_from_batch(veg_batch)
    climate_batch = _climate_batch_for_vegetation_windows(
        args=profile_args,
        windows=batch_windows,
        years=years,
        climate_stats=climate_stats,
        vegetation_grid=vegetation_loader.dataset.grid,
        dataset=climate_loader.dataset,
    )
    vegetation, climate, landcover, features = _prepare_semantic_model_inputs(
        method,
        vegetation=veg_batch["veg"],
        climate_batch=climate_batch,
        landcover=landcover_batch["landcover"],
        device=device,
    )
    return vegetation, climate, landcover, features, years


def _time_full_map_inference(
    *,
    model: nn.Module,
    method: str,
    args: argparse.Namespace,
    climate_stats: dict[str, dict[str, float]],
    device: torch.device,
) -> dict[str, Any]:
    """Time data loading, shared adapter, model forward and sliding merge only."""
    years = list(args.years or args.val_years or DEFAULT_VAL_YEARS)
    eval_args = args
    if _method_input_kind(method) == "full_temporal":
        eval_args = argparse.Namespace(**vars(args))
        eval_args.patch_size = int(args.temporal_model_input_size)
        eval_args.stride = min(int(args.stride), max(int(eval_args.patch_size) // 2, 1))
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    _synchronize_device(device)
    started = time.perf_counter()
    vegetation_loader, landcover_loader, climate_loader, windows, grid = _build_eval_loaders(
        eval_args,
        years,
        climate_stats,
    )
    probability_patches: list[Tensor] = []
    used_windows: list[dict[str, int]] = []
    model.eval()
    with torch.inference_mode():
        for veg_batch, landcover_batch in zip(vegetation_loader, landcover_loader):
            batch_windows = _windows_from_batch(veg_batch)
            climate_batch = _climate_batch_for_vegetation_windows(
                args=eval_args,
                windows=batch_windows,
                years=years,
                climate_stats=climate_stats,
                vegetation_grid=vegetation_loader.dataset.grid,
                dataset=climate_loader.dataset,
            )
            vegetation, climate, landcover, features = _prepare_semantic_model_inputs(
                method,
                vegetation=veg_batch["veg"],
                climate_batch=climate_batch,
                landcover=landcover_batch["landcover"],
                device=device,
            )
            probability = torch.sigmoid(model(features)).detach().cpu()
            for index, window in enumerate(batch_windows):
                probability_patches.append(probability[index, 0])
                used_windows.append(window)
    merged = merge_sliding_window_predictions(
        probability_patches,
        used_windows,
        output_shape=(int(grid.height), int(grid.width)),
        merge_mode=str(args.merge_mode),
        merge_sigma_scale=float(args.merge_sigma_scale),
    )
    _synchronize_device(device)
    seconds = time.perf_counter() - started
    megapixels = max(float(merged.numel()) / 1.0e6, 1.0e-12)
    return {
        "full_map_years": [int(year) for year in years],
        "full_map_shape": list(merged.shape[-2:]),
        "full_map_windows": len(used_windows),
        "full_map_end_to_end_inference_seconds": float(seconds),
        "full_map_seconds_per_megapixel": float(seconds / megapixels),
        "full_map_timing_scope": "data_loading+shared_input_adapter+model_forward+sliding_merge",
        "full_map_peak_cuda_allocated_bytes": (
            int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
        ),
        "full_map_peak_cuda_reserved_bytes": (
            int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else None
        ),
        "full_map_peak_cuda_allocated_megabytes": (
            float(torch.cuda.max_memory_allocated(device) / (1024.0**2))
            if device.type == "cuda"
            else None
        ),
        "full_map_peak_cuda_reserved_megabytes": (
            float(torch.cuda.max_memory_reserved(device) / (1024.0**2))
            if device.type == "cuda"
            else None
        ),
    }


def run_efficiency_profile(args: argparse.Namespace) -> None:
    """Profile every requested deep baseline with one shared artifact schema."""
    _validate_unified_comparison_protocol(args)
    _set_seed(int(args.seed))
    if args.checkpoint and len(args.methods) != 1:
        raise ValueError("Profile mode accepts exactly one --methods value when --checkpoint is used.")
    if args.profile_full_map and not args.checkpoint:
        raise ValueError("--profile-full-map requires --checkpoint with saved climate_stats.")
    device = _resolve_device(str(args.device))
    root = Path(args.output_dir)
    for method in args.methods:
        method_paths = _mkdirs(root / method)
        profile_paths = dict(method_paths)
        profile_paths["metadata"] = method_paths["efficiency"] / "metadata"
        profile_paths["metadata"].mkdir(parents=True, exist_ok=True)
        _write_resolved_config(
            {
                "root": method_paths["efficiency"],
                "metadata": profile_paths["metadata"],
            },
            args,
        )
        model = build_model(method, _model_input_channels(method), args).to(device)
        checkpoint: dict[str, Any] | None = None
        if args.checkpoint:
            checkpoint = _load_model_checkpoint(model, Path(args.checkpoint), device)
            checkpoint_method = str(checkpoint.get("method", method))
            if checkpoint_method != method:
                raise ValueError(
                    f"Checkpoint method mismatch: checkpoint={checkpoint_method!r}, requested={method!r}."
                )

        climate_stats = checkpoint.get("climate_stats") if checkpoint is not None else None
        if not isinstance(climate_stats, dict):
            _climate_dataset, climate_stats = _load_climate_context(args)
        vegetation, climate, landcover, features, profile_years = _representative_profile_inputs(
            args,
            device,
            climate_stats,
            method,
        )

        def forward_once() -> Tensor:
            return model(features)

        def representative_training_loss(logits: Tensor) -> Tensor:
            return F.binary_cross_entropy_with_logits(logits, torch.zeros_like(logits))

        profile = profile_torch_model(
            model=model,
            forward_once=forward_once,
            device=device,
            warmup=int(args.profile_warmup),
            iterations=int(args.profile_iterations),
            input_metadata={
                "batch_size": int(vegetation.shape[0]),
                "time_steps": int(vegetation.shape[1]),
                "spatial_height": int(vegetation.shape[-2]),
                "spatial_width": int(vegetation.shape[-1]),
                "aligned_climate_height": int(climate.shape[-2]),
                "aligned_climate_width": int(climate.shape[-1]),
                "native_climate_context_patch_size": int(args.climate_patch_size),
                "model_climate_geometry": "vegetation_co_registered",
                "raw_vegetation_shape": list(vegetation.shape),
                "aligned_climate_shape": list(climate.shape),
                "raw_landcover_shape": list(landcover.shape),
                "model_input_shape": list(features.shape),
                "input_kind": _method_input_kind(method),
                "dtype": str(features.dtype),
                "years": profile_years,
                "data_source": "real_sliding_window_batch",
            },
            training_loss=representative_training_loss,
        )
        profile["training_memory_scope"] = (
            "one representative forward+backward; excludes optimizer state and data-loader memory"
        )
        profile["weights"] = "trained_checkpoint" if checkpoint is not None else "random_initialization"
        if args.profile_full_map:
            profile.update(
                _time_full_map_inference(
                    model=model,
                    method=method,
                    args=args,
                    climate_stats=climate_stats,
                    device=device,
                )
            )
        canonical = write_efficiency_artifact(
            output_paths=profile_paths,
            run={
                "run_id": run_id(),
                "family": "deep_baseline",
                "method": method,
                "variant": "scratch",
                "seed": int(args.seed),
                "city": str(args.city),
            },
            protocol={
                "name": str(args.experiment_protocol),
                "training_budget": training_budget_record(args, family="deep_baseline"),
                "input_kind": _method_input_kind(method),
                "profile_patch_size": int(args.train_patch_size),
            },
            profile=profile,
        )
        print(
            f"[{_timestamp()}] Efficiency profile complete: method={method} "
            f"parameters={profile['parameter_count']:,} "
            f"profiler_flops={profile['supported_operator_flops_per_forward']:,} "
            f"artifact={canonical}",
            flush=True,
        )


def main() -> None:
    args = parse_args()
    isolated_unetmamba_requested = "unetmamba_full" in args.methods
    if args.mode == "final-test":
        isolated_unetmamba_requested = False
        if args.frozen_evaluation:
            frozen_payload = json.loads(Path(args.frozen_evaluation).read_text(encoding="utf-8"))
            isolated_unetmamba_requested = frozen_payload.get("method") == "unetmamba_full"
    if isolated_unetmamba_requested:
        raise RuntimeError(
            "UNetMamba has an isolated Python 3.8 entry point. Run "
            "unetmamba_baseline_py38.py instead of semantic_segmentation_baselines.py."
        )
    if args.mode == "train-validate":
        run(args)
    elif args.mode == "final-test":
        run_final_test(args)
    elif args.mode == "profile":
        run_efficiency_profile(args)
    else:
        raise ValueError(f"Unsupported semantic baseline mode {args.mode!r}.")


if __name__ == "__main__":
    main()
