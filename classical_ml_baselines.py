"""Traditional machine-learning baselines for ecological boundary detection.

This script fits LC-free traditional ML baselines from vegetation, climate,
and observation-quality features, then evaluates full-map sliding-window
predictions with boundary-detection metrics and probability-map quality metrics.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import random
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from datasets.climate import build_climate_dataloader
from datasets.ndvi_evi import build_vegetation_dataloader
from diagnostics.landcover import landcover_to_diagnostic_boundary
from diagnostics.landcover.evaluation import landcover_diagnostic_row, publication_metric_row
from experiments.artifacts import created_at, run_id, write_final_test_artifact, write_table_bundle
from experiments.efficiency import runtime_metadata, write_efficiency_artifact
from experiments.protocol import (
    PAPER_PROTOCOL,
    training_budget_record,
    validate_shared_evaluation_contract,
)
from metrics.probability_quality_metrics import probability_quality_metrics
from train_boundary import (
    CONFIG_DEFAULTS,
    DEFAULT_TEST_YEARS,
    DEFAULT_TRAIN_YEARS,
    DEFAULT_VAL_YEARS,
    _apply_config_to_args,
    _aligned_climate_for_model,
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
    _random_grid_window,
    _threshold_sweep_rows_from_maps,
    _vegetation_batch_for_windows,
    _weak_boundary_kwargs,
    _windows_from_batch,
    _write_probability_tif,
    _write_resolved_config,
    _write_selected_thresholds,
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


MAIN_TABLE_METHODS = ("random_forest_full", "xgboost_full")
METHOD_DISPLAY = {
    "random_forest_full": "(2001) Random Forest",
    "xgboost_full": "(2016) XGBoost",
}
METHOD_CATEGORY = {method: "machine_learning" for method in MAIN_TABLE_METHODS}
METHOD_ALIASES = {
    "rf_full": "random_forest_full",
    "random_forest": "random_forest_full",
    "random_forest_full": "random_forest_full",
    "xgb_full": "xgboost_full",
    "xgboost": "xgboost_full",
    "xgboost_full": "xgboost_full",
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
    "prediction_chunk_size",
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
            raise ValueError(
                f"Unsupported method {method!r}; expected one of {sorted(METHOD_ALIASES)}."
            )
        value = METHOD_ALIASES[key]
        if value not in normalized:
            normalized.append(value)
    return normalized


def _validate_unified_comparison_protocol(args: argparse.Namespace) -> None:
    """Reject config overrides that would change the shared ML baseline target."""
    errors: list[str] = []
    if str(getattr(args, "training_target", "")).strip().lower() != "ecotone_label":
        errors.append("training_target must be ecotone_label")
    if str(getattr(args, "ecotone_prior_variant", "")).strip().upper() != "L4":
        errors.append("ecotone_prior_variant must be L4")
    expected_splits = (
        ("train_years", tuple(DEFAULT_TRAIN_YEARS)),
        ("val_years", tuple(DEFAULT_VAL_YEARS)),
        ("test_years", tuple(DEFAULT_TEST_YEARS)),
    )
    for key, expected in expected_splits:
        actual = tuple(int(value) for value in getattr(args, key, ()))
        if actual != expected:
            errors.append(f"{key} must be {list(expected)}, got {list(actual)}")
    try:
        validate_shared_evaluation_contract(
            args,
            protocol_name=str(getattr(args, "experiment_protocol", "paper")),
            context="Classical baseline",
        )
    except ValueError as exc:
        errors.append(str(exc))
    if (
        str(getattr(args, "experiment_protocol", "paper")).strip().lower() == "paper"
        and int(getattr(args, "seed", -1)) not in PAPER_PROTOCOL.seeds
    ):
        errors.append(f"seed must be one of {list(PAPER_PROTOCOL.seeds)}")
    if str(getattr(args, "experiment_protocol", "paper")).strip().lower() == "paper":
        expected_sampling = {
            "train_patches": PAPER_PROTOCOL.classical_train_patches,
            "pixels_per_patch": PAPER_PROTOCOL.classical_pixels_per_patch,
            "max_train_samples": PAPER_PROTOCOL.classical_max_train_samples,
            "stratified_index_stride": 16,
            "batch_size": PAPER_PROTOCOL.batch_size,
        }
        for key, expected in expected_sampling.items():
            actual = getattr(args, key, None)
            if actual != expected:
                errors.append(f"{key} must be {expected!r}, got {actual!r}")
        for key in (
            "use_stratified_ecotone_sampler",
            "use_reliability_aware_sampling",
            "use_spatially_balanced_sampling",
            "use_ecotone_patch_filter",
        ):
            if not bool(getattr(args, key, False)):
                errors.append(f"{key} must be true")
    if errors:
        raise ValueError("Unified ML-baseline protocol violation: " + "; ".join(errors))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the fixed RF/XGBoost main-table baselines.")
    parser.add_argument(
        "--experiment-protocol",
        choices=("paper", "custom", "debug"),
        default="paper",
    )
    parser.add_argument("--config", nargs="+", default=None, help="YAML config file(s), merged left to right.")
    parser.add_argument("--override", nargs="+", default=None, help="Override config values, e.g. metrics.thresholds=[0.38,0.4].")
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
        help="Trained estimator pickle required by profile mode.",
    )
    parser.add_argument("--city", default="IM")
    parser.add_argument("--root-dir", default="data")
    parser.add_argument("--output-dir", default="artifacts/runs/comparisons/classical")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=list(MAIN_TABLE_METHODS),
        help="Fixed ML main-table methods: random_forest_full, xgboost_full.",
    )
    parser.add_argument("--train-years", nargs="+", type=int, default=list(DEFAULT_TRAIN_YEARS))
    parser.add_argument("--val-years", nargs="+", type=int, default=list(DEFAULT_VAL_YEARS))
    parser.add_argument("--test-years", nargs="+", type=int, default=list(DEFAULT_TEST_YEARS))
    parser.add_argument("--years", nargs="+", type=int, default=None, help="Evaluation years; defaults to val-years.")
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--climate-patch-size", type=int, default=PAPER_PROTOCOL.climate_patch_size)
    parser.add_argument("--stride", type=int, default=32)
    parser.add_argument("--merge-mode", choices=("gaussian", "center", "average"), default="gaussian")
    parser.add_argument("--merge-sigma-scale", type=float, default=0.25)
    parser.add_argument("--batch-size", type=int, default=PAPER_PROTOCOL.batch_size)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--train-batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--progress-interval", type=int, default=25)
    parser.add_argument("--boundary-threshold", type=float, default=0.3)
    parser.add_argument("--thresholds", nargs="+", type=float, default=None)
    parser.add_argument("--tolerance-radius", type=int, default=1)
    parser.add_argument("--min-contour-length-pixels", type=int, default=3)
    parser.add_argument("--small-component-pixels", type=int, default=9)
    parser.add_argument("--spatial-connectivity", type=int, choices=(4, 8), default=8)
    parser.add_argument("--model-selection-primary-metric", default="clean_score")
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
        "--train-patches",
        type=int,
        default=PAPER_PROTOCOL.classical_train_patches,
    )
    parser.add_argument(
        "--pixels-per-patch",
        type=int,
        default=PAPER_PROTOCOL.classical_pixels_per_patch,
    )
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=PAPER_PROTOCOL.classical_max_train_samples,
    )
    parser.add_argument("--high-label-threshold", type=float, default=0.5)
    parser.add_argument("--low-label-threshold", type=float, default=0.05)
    parser.add_argument("--rf-estimators", type=int, default=400)
    parser.add_argument("--rf-max-depth", type=int, default=24)
    parser.add_argument("--rf-min-samples-leaf", type=int, default=2)
    parser.add_argument("--xgb-estimators", type=int, default=600)
    parser.add_argument("--xgb-max-depth", type=int, default=6)
    parser.add_argument("--xgb-learning-rate", type=float, default=0.03)
    parser.add_argument("--xgb-subsample", type=float, default=0.8)
    parser.add_argument("--xgb-colsample-bytree", type=float, default=0.8)
    parser.add_argument("--prediction-chunk-size", type=int, default=200000)
    parser.add_argument("--profile-batch-size", type=int, default=1)
    parser.add_argument("--profile-warmup", type=int, default=5)
    parser.add_argument("--profile-iterations", type=int, default=20)
    parser.add_argument(
        "--profile-full-map",
        action="store_true",
        help="Also time end-to-end full-map inference with the same input adapter.",
    )
    parser.add_argument(
        "--save-geospatial-outputs",
        action="store_true",
        help=argparse.SUPPRESS,
    )

    raw_argv = sys.argv[1:]
    args = parser.parse_args()
    args = _apply_config_to_args(args, parser, raw_argv)
    args.mode = str(args.runner_mode)
    for dest, value in CONFIG_DEFAULTS.items():
        if not hasattr(args, dest):
            setattr(args, dest, value)

    # The paper comparison protocol is fixed here unless explicitly overridden.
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

    args.methods = _normalize_methods(args.methods)
    args.use_ecotone_prior = True
    if str(args.experiment_protocol).strip().lower() == "paper":
        args.use_ecotone_patch_filter = True
        if getattr(args, "stratified_index_stride", None) is None:
            args.stratified_index_stride = 16
    _validate_unified_comparison_protocol(args)
    return args


def _set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))


def _feature_names() -> list[str]:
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
    return [
        x.mean(dim=1),
        x.std(dim=1, unbiased=False),
        x.amin(dim=1),
        x.amax(dim=1),
        x[:, -1] - x[:, 0],
    ]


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


def _extract_full_features(
    vegetation: Tensor,
    climate: Tensor,
    landcover: Tensor,
) -> np.ndarray:
    """Return the LC-free [B,H,W,F] matrix for pixel-wise ML baselines."""
    vegetation = torch.nan_to_num(vegetation.float(), nan=0.0, posinf=0.0, neginf=0.0)
    climate = torch.nan_to_num(climate.float(), nan=0.0, posinf=0.0, neginf=0.0)
    _ = landcover  # Loader compatibility only; LC is forbidden as a main-table predictor.
    batch, _steps, _channels, height, width = vegetation.shape

    parts: list[Tensor] = []
    continuous = vegetation[:, :, :8]
    parts.extend(_temporal_stats(continuous))

    valid_obs = vegetation[:, :, 8:9]
    gap_length = vegetation[:, :, 10:11]
    fill_method = vegetation[:, :, 9]
    mask_reason = vegetation[:, :, 11]
    parts.append(valid_obs.mean(dim=1))
    parts.append(valid_obs.std(dim=1, unbiased=False))
    parts.append(gap_length.mean(dim=1))
    parts.append(gap_length.amax(dim=1))
    for value in (0.0, 1.0, 2.0, 255.0):
        parts.append((fill_method == value).float().mean(dim=1, keepdim=True))
    for value in (0.0, 1.0, 5.0, 255.0):
        parts.append((mask_reason == value).float().mean(dim=1, keepdim=True))

    ndvi_iqr = (vegetation[:, :, 3:4] - vegetation[:, :, 2:3]).clamp_min(0.0).mean(dim=1)
    evi_iqr = (vegetation[:, :, 6:7] - vegetation[:, :, 5:6]).clamp_min(0.0).mean(dim=1)
    parts.extend([ndvi_iqr, evi_iqr])

    ndvi_mean = vegetation[:, :, 0:1].mean(dim=1)
    evi_mean = vegetation[:, :, 1:2].mean(dim=1)
    parts.extend(
        [
            _gradient_magnitude(ndvi_mean),
            _gradient_magnitude(evi_mean),
            _local_std(ndvi_mean),
            _local_std(evi_mean),
        ]
    )

    climate_up = _upsample_climate(climate, size=(int(height), int(width)))
    parts.extend(_temporal_stats(climate_up))

    features = torch.cat(parts, dim=1)
    if features.shape[0] != batch or tuple(features.shape[-2:]) != (int(height), int(width)):
        raise ValueError(f"Unexpected feature shape {tuple(features.shape)}.")
    return features.permute(0, 2, 3, 1).contiguous().cpu().numpy().astype("float32", copy=False)


def _prepare_classical_model_inputs(
    *,
    vegetation: Tensor,
    climate_batch: dict[str, Any],
    landcover: Tensor,
) -> tuple[Tensor, Tensor, Tensor, np.ndarray]:
    """Apply the one model-input contract used by every classical data flow."""
    vegetation = vegetation.float()
    climate = _aligned_climate_for_model(climate_batch, vegetation)
    landcover = landcover.long()
    features = _extract_full_features(
        vegetation=vegetation,
        climate=climate,
        landcover=landcover,
    )
    return vegetation, climate, landcover, features


def _sample_patch_pixels(
    label: np.ndarray,
    mask: np.ndarray,
    *,
    samples_per_patch: int,
    high_threshold: float,
    low_threshold: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Uniformly subsample valid pixels from an already stratified window.

    The shared 30/30/25/15 window sampler controls ecological prevalence for
    every model family.  A second label-based 40/20/40 pixel sampler would
    change the classical training distribution, so the tree-specific memory
    cap is implemented as uniform within-window subsampling instead.
    """
    _ = high_threshold, low_threshold
    flat_label = np.asarray(label, dtype="float32").reshape(-1)
    flat_mask = np.asarray(mask, dtype=bool).reshape(-1) & np.isfinite(flat_label)
    valid_indices = np.flatnonzero(flat_mask)
    if valid_indices.size == 0:
        return np.empty((0,), dtype=np.int64)
    target = max(int(samples_per_patch), 1)
    count = min(target, int(valid_indices.size))
    return rng.choice(valid_indices, size=count, replace=False).astype(np.int64, copy=False)


def _append_sampled_pixels(
    x_parts: list[np.ndarray],
    y_parts: list[np.ndarray],
    reliability_parts: list[np.ndarray],
    features: np.ndarray,
    labels: Tensor,
    reliability: Tensor,
    train_mask: Tensor,
    args: argparse.Namespace,
    rng: np.random.Generator,
) -> int:
    added = 0
    labels_np = labels.detach().cpu().numpy().astype("float32", copy=False)
    reliability_np = reliability.detach().cpu().numpy().astype("float32", copy=False)
    mask_np = train_mask.detach().cpu().numpy().astype(bool, copy=False)
    for batch_index in range(features.shape[0]):
        indices = _sample_patch_pixels(
            labels_np[batch_index],
            mask_np[batch_index],
            samples_per_patch=int(args.pixels_per_patch),
            high_threshold=float(args.high_label_threshold),
            low_threshold=float(args.low_label_threshold),
            rng=rng,
        )
        if indices.size == 0:
            continue
        flat_features = features[batch_index].reshape(-1, features.shape[-1])
        flat_labels = labels_np[batch_index].reshape(-1)
        flat_reliability = reliability_np[batch_index].reshape(-1)
        x_parts.append(flat_features[indices])
        y_parts.append(flat_labels[indices].clip(0.0, 1.0).astype("float32", copy=False))
        reliability_parts.append(
            flat_reliability[indices].clip(0.0, 1.0).astype("float32", copy=False)
        )
        added += int(indices.size)
    return added


def reliability_balanced_sample_weights(
    labels: np.ndarray,
    reliability: np.ndarray,
) -> np.ndarray:
    """Approximate balanced soft BCE mass weighting for regressors."""
    target = np.clip(np.asarray(labels, dtype="float64"), 0.0, 1.0)
    confidence = np.clip(
        np.nan_to_num(np.asarray(reliability, dtype="float64"), nan=0.0),
        0.0,
        1.0,
    )
    if target.shape != confidence.shape:
        raise ValueError(
            f"labels and reliability must share shape, got {target.shape} and {confidence.shape}."
        )
    positive_mass = float(np.sum(confidence * target))
    negative_mass = float(np.sum(confidence * (1.0 - target)))
    if positive_mass <= 0.0 or negative_mass <= 0.0:
        raise ValueError(
            "Reliability-balanced regressor fitting requires non-zero positive and negative soft-label mass."
        )
    weights = 0.5 * confidence * (
        target / positive_mass + (1.0 - target) / negative_mass
    )
    weight_sum = float(np.sum(weights))
    if weight_sum <= 0.0:
        raise ValueError("Reliability-balanced sample weights have zero total mass.")
    weights *= float(weights.size) / weight_sum
    return weights.astype("float32", copy=False)


def reliability_sample_weights(reliability: np.ndarray) -> np.ndarray:
    """Reliability-only weights that preserve the L4 soft-label base rate."""
    confidence = np.clip(
        np.nan_to_num(np.asarray(reliability, dtype="float64"), nan=0.0),
        0.0,
        1.0,
    )
    weight_sum = float(np.sum(confidence))
    if weight_sum <= 0.0:
        raise ValueError("Reliability sample weights have zero total mass.")
    weights = confidence * (float(confidence.size) / weight_sum)
    return weights.astype("float32", copy=False)


def _training_windows(
    args: argparse.Namespace,
    grid: Any,
    rng: np.random.Generator,
    count: int,
    *,
    start_index: int,
    stratified_sampler: Any | None,
) -> list[dict[str, int]]:
    """Return the same seeded stratified-window prefix used by deep methods."""
    if stratified_sampler is None:
        return [_random_grid_window(grid, int(args.patch_size)) for _ in range(int(count))]
    steps_per_epoch = int(getattr(args, "steps_per_epoch", PAPER_PROTOCOL.steps_per_epoch))
    total_epochs = int(getattr(args, "epochs", PAPER_PROTOCOL.epochs))
    common_batch_size = int(getattr(args, "batch_size", PAPER_PROTOCOL.batch_size))
    windows_per_epoch = steps_per_epoch * common_batch_size
    windows: list[dict[str, int]] = []
    for global_index in range(int(start_index), int(start_index) + int(count)):
        epoch = global_index // windows_per_epoch + 1
        within_epoch = global_index % windows_per_epoch
        batch_id = within_epoch // common_batch_size + 1
        sampled, _prior, _diagnostics = stratified_sampler.sample_batch(
            batch_id=batch_id,
            epoch=epoch,
            total_epochs=total_epochs,
            batch_size=1,
        )
        windows.extend(sampled)
    return windows


def build_training_samples(
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, dict[str, float]], list[str]]:
    """Build a shared sampled training matrix for all classical ML methods."""
    rng = np.random.default_rng(int(args.seed))
    vegetation_probe = build_vegetation_dataloader(
        city=args.city,
        root_dir=args.root_dir,
        batch_size=1,
        patch_size=args.patch_size,
        num_workers=args.num_workers,
        shuffle=False,
        split="test",
        years=args.train_years,
    )
    vegetation_dataset = vegetation_probe.dataset
    stratified_sampler = _build_stratified_ecotone_sampler(args, vegetation_dataset.grid)
    climate_loader = build_climate_dataloader(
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
    climate_dataset = climate_loader.dataset
    climate_stats = climate_dataset.normalization_stats

    feature_names = _feature_names()
    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    reliability_parts: list[np.ndarray] = []
    patches_done = 0
    samples_done = 0
    start = time.perf_counter()
    max_samples = max(int(args.max_train_samples), 1)
    print(
        f"[{_timestamp()}] Building ML training samples: "
        f"target={args.training_target} train_years={list(args.train_years)} "
        f"patches={args.train_patches} pixels_per_patch={args.pixels_per_patch}",
        flush=True,
    )

    while patches_done < int(args.train_patches) and samples_done < max_samples:
        batch_count = min(int(args.train_batch_size), int(args.train_patches) - patches_done)
        windows = _training_windows(
            args,
            vegetation_dataset.grid,
            rng,
            batch_count,
            start_index=patches_done,
            stratified_sampler=stratified_sampler,
        )
        veg_batch = _vegetation_batch_for_windows(args, windows, years=args.train_years, dataset=vegetation_dataset)
        landcover_batch = _landcover_batch_for_windows(args, windows)
        climate_batch = _climate_batch_for_vegetation_windows(
            args=args,
            windows=windows,
            years=args.train_years,
            climate_stats=climate_stats,
            vegetation_grid=vegetation_dataset.grid,
            dataset=climate_dataset,
        )
        vegetation, climate, landcover, features = _prepare_classical_model_inputs(
            vegetation=veg_batch["veg"],
            climate_batch=climate_batch,
            landcover=landcover_batch["landcover"],
        )
        # The paper protocol has a single training target: the shared L4
        # continuous label. LC-derived boundaries are evaluation-only
        # diagnostics and must not enter the baseline training domain.
        prior = _ecotone_prior_batch_for_windows(args, windows)
        labels = prior["ecotone_label"][:, 0].float().clamp(0.0, 1.0)
        train_mask = _ecotone_training_mask(
            vegetation,
            climate_batch["aligned_valid_mask"],
            prior["ecotone_mask"],
        )
        train_mask = train_mask[:, 0]
        if "ecotone_reliability" not in prior:
            raise KeyError("Unified ML baseline training requires the L4 reliability map.")
        reliability = prior["ecotone_reliability"][:, 0].float().clamp(0.0, 1.0)

        added = _append_sampled_pixels(
            x_parts,
            y_parts,
            reliability_parts,
            features,
            labels,
            reliability,
            train_mask,
            args,
            rng,
        )
        samples_done += added
        patches_done += batch_count
        if (
            patches_done == batch_count
            or patches_done >= int(args.train_patches)
            or patches_done % max(int(args.progress_interval), 1) == 0
        ):
            elapsed = time.perf_counter() - start
            print(
                f"[{_timestamp()}] Training sample progress: "
                f"patches={patches_done}/{int(args.train_patches)} "
                f"samples={samples_done}/{max_samples} elapsed={_format_duration(elapsed)}",
                flush=True,
            )

    if not x_parts:
        raise RuntimeError("No training samples were collected.")
    x = np.concatenate(x_parts, axis=0).astype("float32", copy=False)
    y = np.concatenate(y_parts, axis=0).astype("float32", copy=False)
    reliability = np.concatenate(reliability_parts, axis=0).astype("float32", copy=False)
    if x.shape[0] > max_samples:
        keep = rng.choice(np.arange(x.shape[0]), size=max_samples, replace=False)
        x = x[keep]
        y = y[keep]
        reliability = reliability[keep]
    sample_weight = reliability_sample_weights(reliability)
    print(
        f"[{_timestamp()}] Training samples ready: X={x.shape} y={y.shape} "
        f"label_mean={float(np.mean(y)):.4f} reliability_mean={float(np.mean(reliability)):.4f} "
        f"sample_weight_mean={float(np.mean(sample_weight)):.4f} "
        f"elapsed={_format_duration(time.perf_counter() - start)}",
        flush=True,
    )
    return x, y, sample_weight, climate_stats, feature_names

def _make_estimator(method: str, args: argparse.Namespace):
    if method == "random_forest_full":
        from sklearn.ensemble import RandomForestRegressor

        max_depth = None if int(args.rf_max_depth) <= 0 else int(args.rf_max_depth)
        return RandomForestRegressor(
            n_estimators=int(args.rf_estimators),
            max_depth=max_depth,
            min_samples_leaf=int(args.rf_min_samples_leaf),
            max_features="sqrt",
            n_jobs=-1,
            random_state=int(args.seed),
            verbose=1,
        )
    if method == "xgboost_full":
        try:
            from xgboost import XGBRegressor
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "XGBoost-Full requires xgboost. Install it in the active environment, "
                "or run only --methods random_forest_full."
            ) from exc
        return XGBRegressor(
            n_estimators=int(args.xgb_estimators),
            max_depth=int(args.xgb_max_depth),
            learning_rate=float(args.xgb_learning_rate),
            subsample=float(args.xgb_subsample),
            colsample_bytree=float(args.xgb_colsample_bytree),
            objective="reg:squarederror",
            tree_method="hist",
            n_jobs=-1,
            random_state=int(args.seed),
            verbosity=1,
        )
    raise ValueError(f"Unsupported method {method!r}.")


def _predict_flat(estimator: Any, features: np.ndarray, chunk_size: int) -> np.ndarray:
    flat = features.reshape(-1, features.shape[-1])
    predictions = np.empty((flat.shape[0],), dtype="float32")
    chunk = max(int(chunk_size), 1)
    for start in range(0, flat.shape[0], chunk):
        end = min(start + chunk, flat.shape[0])
        predictions[start:end] = np.asarray(estimator.predict(flat[start:end]), dtype="float32")
    return np.nan_to_num(predictions, nan=0.0, posinf=1.0, neginf=0.0).clip(0.0, 1.0)


def _write_rows(
    output_paths: dict[str, Path],
    rows: list[dict[str, float]],
    stem: str = "threshold_sweep",
) -> tuple[Path, Path]:
    json_path = output_paths["metrics"] / f"{stem}.json"
    csv_path = output_paths["metrics"] / f"{stem}.csv"
    generated = created_at()
    publication_rows = [{"created_at": generated, **publication_metric_row(row)} for row in rows]
    json_path.write_text(json.dumps(_json_value(publication_rows), indent=2, sort_keys=True), encoding="utf-8")
    if publication_rows:
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(publication_rows[0].keys()))
            writer.writeheader()
            writer.writerows(publication_rows)
    else:
        csv_path.write_text("", encoding="utf-8")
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
    stem: str = "probability_quality",
) -> tuple[Path, Path]:
    json_path = output_paths["metrics"] / f"{stem}.json"
    csv_path = output_paths["metrics"] / f"{stem}.csv"
    payload = {"created_at": created_at(), **quality}
    json_path.write_text(json.dumps(_json_value(payload), indent=2, sort_keys=True), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(payload.keys()))
        writer.writeheader()
        writer.writerow(payload)
    return json_path, csv_path


def evaluate_estimator(
    estimator: Any,
    method: str,
    args: argparse.Namespace,
    climate_stats: dict[str, dict[str, float]],
    output_paths: dict[str, Path],
    thresholds: Sequence[float] | None = None,
    final_test: bool = False,
) -> dict[str, Any]:
    years = list(args.years or args.val_years or DEFAULT_VAL_YEARS)
    vegetation_loader, landcover_loader, climate_loader, windows, grid = _build_eval_loaders(
        args=args,
        years=years,
        climate_stats=climate_stats,
    )
    output_shape = (int(grid.height), int(grid.width))
    merger = StreamingMultiMapMerger(
        output_shape,
        merge_mode=str(args.merge_mode),
        merge_sigma_scale=float(args.merge_sigma_scale),
        seam_key="boundary_probability",
    )
    start = time.perf_counter()
    total_windows = len(windows)
    processed = 0
    print(
        f"[{_timestamp()}] Evaluating {METHOD_DISPLAY[method]}: years={years} "
        f"windows={total_windows} patch_size={args.patch_size} stride={args.stride}",
        flush=True,
    )
    climate_dataset = climate_loader.dataset
    for batch_index, (veg_batch, landcover_batch) in enumerate(zip(vegetation_loader, landcover_loader), 1):
        batch_windows = _windows_from_batch(veg_batch)
        climate_batch = _climate_batch_for_vegetation_windows(
            args=args,
            windows=batch_windows,
            years=years,
            climate_stats=climate_stats,
            vegetation_grid=vegetation_loader.dataset.grid,
            dataset=climate_dataset,
        )
        vegetation, climate, landcover, features = _prepare_classical_model_inputs(
            vegetation=veg_batch["veg"],
            climate_batch=climate_batch,
            landcover=landcover_batch["landcover"],
        )
        flat_predictions = _predict_flat(estimator, features, chunk_size=int(args.prediction_chunk_size))
        patch_predictions = flat_predictions.reshape(features.shape[0], features.shape[1], features.shape[2])
        weak_boundary, valid_mask = landcover_to_diagnostic_boundary(
            landcover,
            **_weak_boundary_kwargs(args, vegetation),
        )
        clean_reference = _build_clean_evaluation_patch(
            vegetation=vegetation,
            climate=climate,
            aligned_climate_validity=climate_batch["aligned_valid_mask"],
            landcover=landcover,
            climate_stats=climate_stats,
            args=args,
        )
        clean_valid_mask = clean_reference["clean_valid_mask"]
        veg_gradient_target = clean_reference["veg_gradient_target"]
        climate_reference_target = clean_reference["climate_gradient_target"]
        coupling_reference_target = clean_reference["veg_climate_coupling_target"]
        ndvi_mean = vegetation[:, :, 0].mean(dim=1, keepdim=True).cpu()
        evi_mean = vegetation[:, :, 1].mean(dim=1, keepdim=True).cpu()
        merger.update(
            {
                "boundary_probability": torch.from_numpy(patch_predictions).float(),
                "weak_boundary": weak_boundary.detach().cpu().float(),
                "lc_diagnostic_mask": valid_mask.detach().cpu().float(),
                "clean_valid_mask": clean_valid_mask.detach().cpu().float(),
                "veg_gradient_target": veg_gradient_target.detach().cpu().float(),
                "climate_gradient_target": climate_reference_target.detach().cpu().float(),
                "veg_climate_coupling_target": coupling_reference_target.detach().cpu().float(),
                "NDVI_mean": ndvi_mean.detach().cpu().float(),
                "EVI_mean": evi_mean.detach().cpu().float(),
            },
            batch_windows,
        )
        processed += len(batch_windows)
        if (
            batch_index == 1
            or processed >= total_windows
            or batch_index % max(int(args.progress_interval), 1) == 0
        ):
            elapsed = time.perf_counter() - start
            print(
                f"[{_timestamp()}] {METHOD_DISPLAY[method]} eval progress: "
                f"{processed}/{total_windows} windows elapsed={_format_duration(elapsed)}",
                flush=True,
            )

    merged_maps, overlap_disagreement_map, overlap_count_map = merger.finalize()
    if overlap_disagreement_map is None or overlap_count_map is None:
        raise RuntimeError("Baseline overlap diagnostics were not initialized.")
    merged_probability = merged_maps["boundary_probability"]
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
    merged_ndvi_mean = merged_maps["NDVI_mean"]
    merged_evi_mean = merged_maps["EVI_mean"]

    base_maps = {
        "weak_boundary": merged_weak,
        "clean_valid_mask": merged_clean_valid,
        "lc_diagnostic_mask": merged_lc_diagnostic,
        "ecological_target": merged_ecological,
        "veg_gradient_target": merged_ecological,
        "climate_gradient_target": merged_climate_reference,
        "veg_climate_coupling_target": merged_coupling_reference,
        "NDVI_mean": merged_ndvi_mean,
        "EVI_mean": merged_evi_mean,
        "crop_overlap_disagreement": overlap_disagreement_map,
        "crop_overlap_count": overlap_count_map,
    }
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
    rows = _threshold_sweep_rows_from_maps(args, merged_probability, base_maps, thresholds=thresholds)
    row_stem = "final_test_metrics" if final_test else "threshold_sweep"
    json_path, csv_path = _write_rows(output_paths, rows, stem=row_stem)
    quality = probability_quality_metrics(
        probability=merged_probability,
        ecological_target=merged_coupling_reference,
        valid_mask=merged_clean_valid,
    )
    quality_stem = "final_test_probability_quality" if final_test else "probability_quality"
    quality_json_path, quality_csv_path = _write_probability_quality(output_paths, quality, stem=quality_stem)
    if final_test:
        if len(rows) != 1:
            raise RuntimeError("Final test must evaluate exactly one frozen threshold.")
        best_f1 = best_tolerant = best_selection = rows[0]
        selected_path: str | Path = ""
    else:
        best_f1, best_tolerant, best_selection = _best_threshold_rows(rows)
        selected_path = _write_selected_thresholds(output_paths, best_f1, best_tolerant, best_selection)

    suffix = "_final_test" if final_test else ""
    prediction_base = output_paths["predictions"] / f"{args.city}_{method}_prob{suffix}"
    export_probability = _mask_probability_to_clean_domain(
        merged_probability,
        merged_clean_valid,
    )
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
    return {
        "method": METHOD_DISPLAY[method],
        "method_key": method,
        "category": METHOD_CATEGORY[method],
        "initialization": "scratch",
        "threshold_sweep_json": str(json_path),
        "threshold_sweep_csv": str(csv_path),
        "selected_thresholds": str(selected_path),
        "probability_quality_json": str(quality_json_path),
        "probability_quality_csv": str(quality_csv_path),
        "probability_quality": quality,
        "best_f1": best_f1,
        "best_tolerant_f1": best_tolerant,
        "best_selection": best_selection,
        "prediction_npy": str(prediction_base.with_suffix(".npy")),
        "prediction_tif": str(prediction_base.with_suffix(".tif")),
    }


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
    start = time.perf_counter()
    x_train, y_train, sample_weight, climate_stats, feature_names = build_training_samples(args)

    for method in args.methods:
        method_start = time.perf_counter()
        print(f"\n[{_timestamp()}] === Training {METHOD_DISPLAY[method]} ===", flush=True)
        method_paths = _mkdirs(root / method)
        _write_resolved_config(method_paths, args)
        (method_paths["root"] / "feature_names.json").write_text(
            json.dumps(feature_names, indent=2),
            encoding="utf-8",
        )
        estimator = _make_estimator(method, args)
        estimator.fit(x_train, y_train, sample_weight=sample_weight)
        model_path = method_paths["checkpoints"] / f"{method}.pkl"
        with model_path.open("wb") as handle:
            pickle.dump(
                {
                    "method": method,
                    "display_name": METHOD_DISPLAY[method],
                    "category": METHOD_CATEGORY[method],
                    "initialization": "scratch",
                    "estimator": estimator,
                    "feature_names": feature_names,
                    "sample_weight_protocol": "reliability_weighted_soft_label_probability",
                    "sample_weight_mean": float(np.mean(sample_weight)),
                    "sample_weight_std": float(np.std(sample_weight)),
                    "climate_stats": climate_stats,
                    "args": vars(args),
                },
                handle,
            )
        print(
            f"[{_timestamp()}] {METHOD_DISPLAY[method]} trained: "
            f"elapsed={_format_duration(time.perf_counter() - method_start)} model={model_path}",
            flush=True,
        )
        summary = evaluate_estimator(
            estimator=estimator,
            method=method,
            args=args,
            climate_stats=climate_stats,
            output_paths=method_paths,
        )
        summary["model_path"] = str(model_path)
        frozen_path = write_frozen_comparison_manifest(
            path=method_paths["metrics"] / "frozen_final_test.json",
            family="classical_ml_baseline",
            method=method,
            city=args.city,
            selection_years=years,
            val_years=args.val_years,
            test_years=args.test_years,
            best_selection=summary["best_selection"],
            evaluation=evaluation_settings(args, FROZEN_EVALUATION_KEYS),
            artifact_path=model_path,
            artifact_kind="pickle_estimator",
            metadata={
                "display_name": METHOD_DISPLAY[method],
                "category": METHOD_CATEGORY[method],
                "initialization": "scratch",
                "pretrained": False,
                "feature_names": feature_names,
                "sample_weight_protocol": "reliability_weighted_soft_label_probability",
            },
        )
        summary["frozen_final_test"] = str(frozen_path)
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
            f"{method_paths['landcover_diagnostics']}",
            flush=True,
        )

    print(
        f"\n[{_timestamp()}] ML baseline run finished: "
        f"total_elapsed={_format_duration(time.perf_counter() - start)}; "
        "method-local frozen manifests are the validation summary source.",
        flush=True,
    )


def run_final_test(args: argparse.Namespace) -> None:
    """Load one frozen estimator and evaluate it once on the final-test years."""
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
    manifest = load_frozen_comparison_manifest(manifest_path, expected_family="classical_ml_baseline")
    apply_frozen_comparison_args(args, manifest)
    _validate_unified_comparison_protocol(args)
    method = str(manifest["method"])
    artifact_path = Path(manifest["artifact"]["path"])
    with artifact_path.open("rb") as handle:
        payload = pickle.load(handle)
    if payload.get("method") != method:
        raise ValueError(
            f"Frozen estimator method mismatch: manifest={method!r}, artifact={payload.get('method')!r}."
        )
    estimator = payload["estimator"]
    climate_stats = payload["climate_stats"]
    output_paths = _mkdirs(final_test_output_dir(manifest_path))
    receipt_path, lock_path = acquire_final_test_lock(manifest_path)
    try:
        _write_resolved_config(output_paths, args)
        frozen_threshold = float(manifest["selection"]["threshold"])
        summary = evaluate_estimator(
            estimator=estimator,
            method=method,
            args=args,
            climate_stats=climate_stats,
            output_paths=output_paths,
            thresholds=[frozen_threshold],
            final_test=True,
        )
        result_path = Path(summary["threshold_sweep_json"])
        canonical_result = write_final_test_artifact(
            output_paths=output_paths,
            run={
                "family": "classical_ml",
                "method": method,
                "variant": method,
                "seed": int(args.seed),
                "city": str(args.city),
            },
            protocol={
                "name": "paper",
                "training_budget": training_budget_record(args, family="classical_ml"),
                "train_years": [int(year) for year in args.train_years],
                "validation_years": [int(year) for year in args.val_years],
                "test_years": [int(year) for year in args.test_years],
                "target": "L4",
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
            f"[{_timestamp()}] Frozen classical-ML final test complete: method={method} "
            f"years={args.test_years} threshold={frozen_threshold:.2f}; "
            f"canonical_result={canonical_result}",
            flush=True,
        )
    finally:
        lock_path.unlink(missing_ok=True)


def _representative_profile_inputs(
    args: argparse.Namespace,
    climate_stats: dict[str, dict[str, float]],
) -> tuple[Tensor, Tensor, Tensor, np.ndarray, list[int]]:
    """Load one real validation batch through the canonical feature adapter."""
    years = [int(year) for year in (args.years or args.val_years or DEFAULT_VAL_YEARS)]
    profile_args = argparse.Namespace(**vars(args))
    profile_args.eval_batch_size = max(int(args.profile_batch_size), 1)
    vegetation_loader, landcover_loader, climate_loader, _windows, _grid = _build_eval_loaders(
        args=profile_args,
        years=years,
        climate_stats=climate_stats,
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
    vegetation, climate, landcover, features = _prepare_classical_model_inputs(
        vegetation=veg_batch["veg"],
        climate_batch=climate_batch,
        landcover=landcover_batch["landcover"],
    )
    return vegetation, climate, landcover, features, years


def _classical_estimator_complexity(estimator: Any) -> dict[str, Any]:
    """Return honest tree-model complexity without inventing neural FLOPs."""
    result: dict[str, Any] = {
        "estimator_class": type(estimator).__name__,
        "parameter_count": None,
        "trainable_parameter_count": None,
        "tree_count": None,
        "tree_node_count": None,
        "tree_max_depth": None,
    }
    estimators = getattr(estimator, "estimators_", None)
    if estimators is not None:
        trees = [
            getattr(item, "tree_", None)
            for item in np.asarray(estimators, dtype=object).reshape(-1).tolist()
        ]
        trees = [tree for tree in trees if tree is not None]
        if trees:
            result.update(
                {
                    "tree_count": len(trees),
                    "tree_node_count": int(sum(int(tree.node_count) for tree in trees)),
                    "tree_max_depth": int(max(int(tree.max_depth) for tree in trees)),
                }
            )
            return result
    get_booster = getattr(estimator, "get_booster", None)
    if callable(get_booster):
        booster = get_booster()
        dumped = booster.get_dump()
        result["tree_count"] = int(len(dumped))
        rounds = getattr(booster, "num_boosted_rounds", None)
        result["boosted_rounds"] = int(rounds()) if callable(rounds) else None
    return result


def _profile_classical_patch(
    estimator: Any,
    features: np.ndarray,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Profile estimator prediction on one canonically prepared real batch."""
    warmup = max(int(args.profile_warmup), 0)
    iterations = int(args.profile_iterations)
    if iterations <= 0:
        raise ValueError("profile_iterations must be positive.")

    def predict_once() -> np.ndarray:
        return _predict_flat(
            estimator,
            features,
            chunk_size=int(args.prediction_chunk_size),
        )

    for _ in range(warmup):
        predict_once()
    latencies_ms: list[float] = []
    for _ in range(iterations):
        started = time.perf_counter()
        predict_once()
        latencies_ms.append((time.perf_counter() - started) * 1000.0)
    model_state_bytes = len(pickle.dumps(estimator, protocol=pickle.HIGHEST_PROTOCOL))
    return {
        "created_at": created_at(),
        **runtime_metadata(torch.device("cpu")),
        **_classical_estimator_complexity(estimator),
        "model_state_bytes": int(model_state_bytes),
        "model_state_megabytes": float(model_state_bytes / (1024.0**2)),
        "supported_operator_flops_per_forward": None,
        "flops_scope": "not_applicable_to_non_torch_tree_estimator",
        "latency_ms_mean": float(np.mean(latencies_ms)),
        "latency_ms_std": float(np.std(latencies_ms, ddof=1)) if len(latencies_ms) > 1 else 0.0,
        "latency_ms_median": float(np.median(latencies_ms)),
        "latency_ms_p95": float(np.percentile(latencies_ms, 95)),
        "warmup_iterations": warmup,
        "timed_iterations": iterations,
        "inference_peak_cuda_allocated_bytes": None,
        "inference_peak_cuda_reserved_bytes": None,
        "training_step_peak_cuda_allocated_bytes": None,
        "training_step_peak_cuda_reserved_bytes": None,
        "profiler_error": "not_applicable_to_non_torch_tree_estimator",
        "training_memory_error": "not_profiled_for_fitted_tree_estimator",
        "weights": "trained_checkpoint",
    }


def _time_full_map_inference(
    *,
    estimator: Any,
    args: argparse.Namespace,
    climate_stats: dict[str, dict[str, float]],
) -> dict[str, Any]:
    """Time real I/O, canonical adapter, prediction and sliding merge."""
    years = [int(year) for year in (args.years or args.val_years or DEFAULT_VAL_YEARS)]
    started = time.perf_counter()
    vegetation_loader, landcover_loader, climate_loader, _windows, grid = _build_eval_loaders(
        args=args,
        years=years,
        climate_stats=climate_stats,
    )
    probability_patches: list[Tensor] = []
    used_windows: list[dict[str, int]] = []
    for veg_batch, landcover_batch in zip(vegetation_loader, landcover_loader):
        batch_windows = _windows_from_batch(veg_batch)
        climate_batch = _climate_batch_for_vegetation_windows(
            args=args,
            windows=batch_windows,
            years=years,
            climate_stats=climate_stats,
            vegetation_grid=vegetation_loader.dataset.grid,
            dataset=climate_loader.dataset,
        )
        _vegetation, _climate, _landcover, features = _prepare_classical_model_inputs(
            vegetation=veg_batch["veg"],
            climate_batch=climate_batch,
            landcover=landcover_batch["landcover"],
        )
        flat_predictions = _predict_flat(
            estimator,
            features,
            chunk_size=int(args.prediction_chunk_size),
        )
        patch_predictions = flat_predictions.reshape(
            features.shape[0],
            features.shape[1],
            features.shape[2],
        )
        for index, window in enumerate(batch_windows):
            probability_patches.append(torch.from_numpy(patch_predictions[index]).float())
            used_windows.append(window)
    merged = merge_sliding_window_predictions(
        predictions=probability_patches,
        windows=used_windows,
        output_shape=(int(grid.height), int(grid.width)),
        merge_mode=str(args.merge_mode),
        merge_sigma_scale=float(args.merge_sigma_scale),
    )
    seconds = time.perf_counter() - started
    megapixels = max(float(merged.numel()) / 1.0e6, 1.0e-12)
    return {
        "full_map_years": years,
        "full_map_shape": list(merged.shape[-2:]),
        "full_map_windows": len(used_windows),
        "full_map_end_to_end_inference_seconds": float(seconds),
        "full_map_seconds_per_megapixel": float(seconds / megapixels),
        "full_map_timing_scope": "data_loading+shared_input_adapter+estimator_predict+sliding_merge",
        "full_map_peak_cuda_allocated_bytes": None,
        "full_map_peak_cuda_reserved_bytes": None,
        "full_map_peak_cuda_allocated_megabytes": None,
        "full_map_peak_cuda_reserved_megabytes": None,
    }


def run_efficiency_profile(args: argparse.Namespace) -> None:
    """Profile a trained classical baseline through the shared real-data path."""
    _validate_unified_comparison_protocol(args)
    if not args.checkpoint:
        raise ValueError("Classical profile mode requires --checkpoint.")
    if len(args.methods) != 1:
        raise ValueError("Classical profile mode accepts exactly one --methods value.")
    checkpoint_path = Path(args.checkpoint).resolve()
    with checkpoint_path.open("rb") as handle:
        payload = pickle.load(handle)
    method = str(payload.get("method", args.methods[0]))
    if method != args.methods[0]:
        raise ValueError(
            f"Checkpoint method mismatch: checkpoint={method!r}, requested={args.methods[0]!r}."
        )
    estimator = payload.get("estimator")
    climate_stats = payload.get("climate_stats")
    if estimator is None:
        raise KeyError("Classical checkpoint has no estimator.")
    if not isinstance(climate_stats, dict):
        raise KeyError("Classical checkpoint has no climate_stats.")

    output_paths = _mkdirs(Path(args.output_dir) / method)
    profile_paths = dict(output_paths)
    profile_paths["metadata"] = output_paths["efficiency"] / "metadata"
    profile_paths["metadata"].mkdir(parents=True, exist_ok=True)
    _write_resolved_config(
        {
            "root": output_paths["efficiency"],
            "metadata": profile_paths["metadata"],
        },
        args,
    )
    vegetation, climate, landcover, features, years = _representative_profile_inputs(
        args,
        climate_stats,
    )
    profile = _profile_classical_patch(estimator, features, args)
    profile["input"] = {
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
        "feature_count": int(features.shape[-1]),
        "input_kind": "pixelwise_temporal_statistics",
        "dtype": str(features.dtype),
        "years": years,
    }
    if args.profile_full_map:
        profile.update(
            _time_full_map_inference(
                estimator=estimator,
                args=args,
                climate_stats=climate_stats,
            )
        )
    canonical = write_efficiency_artifact(
        output_paths=profile_paths,
        run={
            "run_id": run_id(),
            "family": "classical_ml",
            "method": method,
            "variant": method,
            "seed": int(args.seed),
            "city": str(args.city),
        },
        protocol={
            "name": "paper",
            "training_budget": training_budget_record(args, family="classical_ml"),
            "input_kind": "pixelwise_temporal_statistics",
            "profile_patch_size": int(args.patch_size),
        },
        profile=profile,
    )
    print(
        f"[{_timestamp()}] Classical efficiency profile complete: method={method} "
        f"latency_ms={profile['latency_ms_mean']:.4f} artifact={canonical}",
        flush=True,
    )


def main() -> None:
    args = parse_args()
    if args.mode == "train-validate":
        run(args)
    elif args.mode == "final-test":
        run_final_test(args)
    elif args.mode == "profile":
        run_efficiency_profile(args)
    else:
        raise ValueError(f"Unsupported classical-ML mode {args.mode!r}.")


if __name__ == "__main__":
    main()
