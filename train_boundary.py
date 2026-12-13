"""Staged training entry point for ecological boundary detection."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import random
import sys
import time
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils import clip_grad_norm_
import yaml

from datasets.climate import build_climate_dataloader, climate_collate_fn
from datasets.landcover import build_landcover_dataloader
from datasets.ndvi_evi import FEATURE_ORDER as VEGETATION_FEATURE_ORDER
from datasets.ndvi_evi import build_vegetation_dataloader, vegetation_collate_fn
from diagnostics.landcover import landcover_to_diagnostic_boundary
from diagnostics.landcover.evaluation import (
    evaluate_landcover_boundary_diagnostics,
    landcover_diagnostic_row,
    publication_metric_row,
)
from diagnostics.landcover.patch_sampling import summarize_landcover_batch
from experiments.artifacts import (
    created_at,
    export_jsonl_table,
    run_id,
    write_artifact_manifest,
    write_final_test_artifact,
    write_table_bundle,
)
from experiments.ablation_registry import apply_ablation_group as _apply_registered_ablation_group
from experiments.efficiency import runtime_metadata, write_efficiency_artifact
from experiments.protocol import training_budget_record, validate_deep_training_budget
from losses.boundary_losses import EcologicalBoundaryLoss
from losses.consistency_losses import ecological_gradient_target, physics_gradient_target
from metrics.ecological_metrics import (
    boundary_contrast,
    pearson_corr_map,
    probability_decile_monotonicity,
    soft_boundary_contrast,
    spearman_corr_map,
    standardized_soft_boundary_contrast,
    topk_overlap,
)
from metrics.ecotone_metrics import (
    belt_component_metrics,
    ecotone_center_recall,
    ecotone_soft_iou,
    mean_belt_width,
    predicted_belt_ratio,
    stable_region_false_positive_rate,
)
from metrics.probability_quality_metrics import probability_quality_metrics
from metrics.spatial_quality_metrics import (
    boundary_spatial_quality_metrics,
    multiscale_boundary_spatial_quality_metrics,
)
from models.ecotone_pipeline import EcologicalBoundaryPipeline, NaiveFeatureFusion
from utils.sliding_window import (
    StreamingMultiMapMerger,
    generate_sliding_windows,
    merge_sliding_window_predictions,
)
from utils.stratified_sampler import StratifiedEcotoneSampler
from plot.tensorboard_logger import BoundaryTensorBoardLogger
from utils.hydrothermal import lagged_response_transition_torch
from utils.ecotone_prior import normalize_prior_variant
from plot.training_visualization import (
    save_boundary_overlay,
    save_boundary_heatmap,
    save_boundary_numpy,
    save_debug_visualization,
)
DEFAULT_TRAIN_YEARS = (2018, 2019, 2020, 2021, 2022, 2023)
DEFAULT_VAL_YEARS = (2024,)
DEFAULT_TEST_YEARS = (2025,)
DEFAULT_BOUNDARY_THRESHOLDS = tuple(round(index / 100.0, 2) for index in range(1, 100))
FROZEN_FINAL_TEST_SCHEMA_VERSION = 2
CLEAN_SCORE_VERSION = "generalized_ecotone_clean_frozen_2024_2025"
CLEAN_CLIMATE_MIN_VALID_FRACTION = 1.0
CLEAN_VEGETATION_MIN_ORIGINAL_FRACTION = 0.5
CHECKPOINT_SELECTION_PROTOCOL = "generalized_ecotone_continuous_process_consensus"
PROCESS_FUSION_VERSION = "co_registered_driverwise_harmonic"
MODEL_COMPONENTS = (
    "vegetation_encoder",
    "climate_encoder",
    "landcover_encoder",
    "veg_climate_fusion",
    "concat_fusion",
    "physics_alignment",
    "landcover_fusion",
    "boundary_head",
)


CONFIG_ALIASES = {
    "protocol.name": "experiment_protocol",
    "runtime.root_dir": "root_dir",
    "runtime.num_workers": "num_workers",
    "runtime.progress_interval": "progress_interval",
    "runtime.seed": "seed",
    "runtime.detect_anomaly": "detect_anomaly",
    "runtime.checkpoint": "checkpoint",
    "ablation.group": "ablation_group",
    "supervision.use_ecotone_prior": "use_ecotone_prior",
    "supervision.ecotone_prior_variant": "ecotone_prior_variant",
    "ecotone_prior.variant": "ecotone_prior_variant",
    "data.years": "years",
    "data.train_years": "train_years",
    "data.val_years": "val_years",
    "data.test_years": "test_years",
    "data.batch_size": "batch_size",
    "data.patch_size": "patch_size",
    "data.climate_patch_size": "climate_patch_size",
    "data.stride": "stride",
    "training.batch_size": "batch_size",
    "training.patch_size": "patch_size",
    "training.climate_patch_size": "climate_patch_size",
    "training.stride": "stride",
    "training.steps": "steps",
    "training.steps_per_epoch": "steps_per_epoch",
    "training.epochs": "epochs",
    "training.epoch_val_mode": "epoch_val_mode",
    "training.val_max_batches": "val_max_batches",
    "training.val_max_scan_batches": "val_max_scan_batches",
    "training.val_min_valid_ratio": "val_min_valid_ratio",
    "training.lr": "lr",
    "training.weight_decay": "weight_decay",
    "training.grad_max_norm": "grad_max_norm",
    "training.log_interval": "log_interval",
    "training.checkpoint_interval": "checkpoint_interval",
    "sampler.use_heterogeneous_patch_filter": "use_heterogeneous_patch_filter",
    "sampler.use_ecotone_patch_filter": "use_ecotone_patch_filter",
    "sampler.use_stratified_ecotone_sampler": "use_stratified_ecotone_sampler",
    "sampler.stratified_index_stride": "stratified_index_stride",
    "sampler.stratified_tile_rows": "stratified_tile_rows",
    "sampler.stratified_tile_cols": "stratified_tile_cols",
    "sampler.stratified_cache_dir": "stratified_cache_dir",
    "sampler.stratified_rebuild_index": "stratified_rebuild_index",
    "sampler.stratified_curriculum_mode": "stratified_curriculum_mode",
    "sampler.use_reliability_aware_sampling": "use_reliability_aware_sampling",
    "sampler.use_spatially_balanced_sampling": "use_spatially_balanced_sampling",
    "sampler.min_valid_ratio": "min_valid_ratio",
    "sampler.min_ecotone_label_mean": "min_ecotone_label_mean",
    "sampler.max_ecotone_label_mean": "max_ecotone_label_mean",
    "sampler.min_high_label_ratio": "min_high_label_ratio",
    "sampler.max_high_label_ratio": "max_high_label_ratio",
    "sampler.ecotone_high_threshold": "ecotone_high_threshold",
    "sampler.min_unique_landcover_classes": "min_unique_landcover_classes",
    "sampler.min_weak_boundary_ratio": "min_weak_boundary_ratio",
    "sampler.patch_filter_max_tries": "patch_filter_max_tries",
    "loss.ecotone_belt_weight": "ecotone_belt_weight",
    "loss.aux_landcover_weight": "aux_landcover_weight",
    "loss.weak_landcover_weight": "weak_landcover_weight",
    "loss.vegetation_gradient_weight": "vegetation_gradient_weight",
    "loss.embedding_gradient_weight": "embedding_gradient_weight",
    "loss.physics_gradient_weight": "physics_gradient_weight",
    "loss.smoothness_weight": "smoothness_weight",
    "loss.sparsity_weight": "sparsity_weight",
    "loss.probability_mass_weight": "probability_mass_weight",
    "loss.probability_mass_margin": "probability_mass_margin",
    "loss.probability_mass_under_margin": "probability_mass_under_margin",
    "loss.probability_mass_under_weight": "probability_mass_under_weight",
    "loss.multiscale_consistency_weight": "multiscale_consistency_weight",
    "loss.multiscale_consistency_scales": "multiscale_consistency_scales",
    "loss.weak_consistency_weight": "weak_consistency_weight",
    "loss.weak_consistency_month_dropout": "weak_consistency_month_dropout",
    "loss.weak_boundary_dilation": "weak_boundary_dilation",
    "loss.weak_boundary_ignore_buffer": "weak_boundary_ignore_buffer",
    "loss.weak_boundary_majority_kernel": "weak_boundary_majority_kernel",
    "loss.weak_boundary_min_patch_pixels": "weak_boundary_min_patch_pixels",
    "loss.weak_boundary_connectivity": "weak_boundary_connectivity",
    "loss.weak_boundary_ignore_ids": "weak_boundary_ignore_ids",
    "loss.weak_boundary_veg_gradient_quantile": "weak_boundary_veg_gradient_quantile",
    "loss.focal_gamma": "focal_gamma",
    "loss.weak_pos_weight": "weak_pos_weight",
    "loss.ecotone_loss_type": "ecotone_loss_type",
    "loss.consistency_loss_type": "consistency_loss_type",
    "loss.physics_broad_gradient_weight": "physics_broad_gradient_weight",
    "loss.physics_heterogeneity_weight": "physics_heterogeneity_weight",
    "loss.physics_local_kernel_size": "physics_local_kernel_size",
    "robustness.weak_label_shift_pixels": "weak_label_shift_pixels",
    "robustness.weak_label_mask_dropout": "weak_label_mask_dropout",
    "robustness.observation_month_dropout": "observation_month_dropout",
    "robustness.eval_seed": "robustness_eval_seed",
    "metrics.boundary_threshold": "boundary_threshold",
    "metrics.thresholds": "thresholds",
    "metrics.min_contour_length_pixels": "min_contour_length_pixels",
    "metrics.tolerance_radius": "tolerance_radius",
    "metrics.topk_percent": "topk_percent",
    "metrics.small_component_pixels": "small_component_pixels",
    "metrics.spatial_connectivity": "spatial_connectivity",
    "model_selection.primary_metric": "model_selection_primary_metric",
    "model_selection.rank_weight": "selection_rank_weight",
    "model_selection.topk_weight": "selection_topk_weight",
    "model_selection.monotonicity_weight": "selection_monotonicity_weight",
    "model_selection.contrast_weight": "selection_contrast_weight",
    "model_selection.probability_weight": "selection_probability_weight",
    "model_selection.morphology_weight": "selection_morphology_weight",
    "model_selection.source_min_weight": "selection_source_min_weight",
    "model_selection.probability_skill_weight": "selection_probability_skill_weight",
    "model_selection.min_boundary_ratio": "selection_min_boundary_ratio",
    "model_selection.max_boundary_ratio": "selection_max_boundary_ratio",
    "model_selection.max_overlap_disagreement": "selection_max_overlap_disagreement",
    "model_selection.max_small_component_ratio": "selection_max_small_component_ratio",
    "model_selection.min_mean_component_pixels": "selection_min_mean_component_pixels",
    "model_selection.max_mean_boundary_width": "selection_max_mean_boundary_width",
    "evaluation.boundary_threshold": "boundary_threshold",
    "evaluation.thresholds": "thresholds",
    "evaluation.stride": "stride",
    "evaluation.merge_mode": "merge_mode",
    "evaluation.merge_sigma_scale": "merge_sigma_scale",
    "evaluation.eval_batch_size": "eval_batch_size",
    "evaluation.full_map_eval_interval_epochs": "full_map_eval_interval_epochs",
    "evaluation.full_map_eval_patch_size": "full_map_eval_patch_size",
    "evaluation.full_map_eval_stride": "full_map_eval_stride",
    "evaluation.full_map_eval_merge_mode": "full_map_eval_merge_mode",
    "evaluation.clean_vegetation_min_original_fraction": "clean_vegetation_min_original_fraction",
    "evaluation.min_contour_length_pixels": "min_contour_length_pixels",
    "evaluation.save_geospatial_outputs": "save_geospatial_outputs",
    "evaluation.tolerance_radius": "tolerance_radius",
    "evaluation.topk_percent": "topk_percent",
    "evaluation.small_component_pixels": "small_component_pixels",
    "evaluation.spatial_connectivity": "spatial_connectivity",
    "logging.use_tensorboard": "use_tensorboard",
    "logging.tensorboard_dir": "tensorboard_dir",
    "logging.tensorboard_debug_images": "tensorboard_debug_images",
    "logging.tensorboard_image_interval": "tensorboard_image_interval",
    "logging.vis_interval": "vis_interval",
    "logging.save_debug_images": "save_debug_images",
    "logging.debug_image_dir": "debug_image_dir",
    "model.embed_dim": "embed_dim",
    "model.d_model": "d_model",
    "model.vegetation_depth": "vegetation_depth",
    "model.climate_depth": "climate_depth",
    "model.num_heads": "num_heads",
    "model.use_climate": "use_climate",
    "model.use_landcover": "use_landcover",
    "model.fusion_mode": "fusion_mode",
    "model.use_physics_alignment": "use_physics_alignment",
    "model.use_lagged_physics": "use_lagged_physics",
    "model.use_hydrothermal_balance_descriptor": "use_hydrothermal_balance_descriptor",
    "model.use_water_stress_descriptor": "use_water_stress_descriptor",
    "model.use_cumulative_water_memory_descriptor": "use_cumulative_water_memory_descriptor",
    "model.use_landcover_prior_fusion": "use_landcover_prior_fusion",
    "model.process_gate_initial_bias": "process_gate_initial_bias",
    "model.process_descriptor_anchor_scale": "process_descriptor_anchor_scale",
    "model.process_max_residual_ratio": "process_max_residual_ratio",
    "model.lag_response_prior_strength": "lag_response_prior_strength",
    "model.lag_attention_temperature": "lag_attention_temperature",
    "model.landcover_context_kernel_size": "landcover_context_kernel_size",
    "model.landcover_max_gate": "landcover_max_gate",
    "model.landcover_max_residual_ratio": "landcover_max_residual_ratio",
    "model.landcover_uncertainty_floor": "landcover_uncertainty_floor",
    "model.landcover_uncertainty_power": "landcover_uncertainty_power",
    "model.landcover_detach_dynamic_context": "landcover_detach_dynamic_context",
}

DISABLED_VALIDATION_CONFIG_KEYS = {
    "evaluation.default_validate_stride",
    "evaluation.fine_validate_stride",
    "evaluation.use_full_map_model_selection",
    "evaluation.full_map_val_interval_epochs",
    "evaluation.full_map_val_patch_size",
    "evaluation.full_map_val_stride",
    "evaluation.full_map_merge_mode",
}


CONFIG_DEFAULTS = {
    "experiment_protocol": "custom",
    "embed_dim": 48,
    "d_model": 32,
    "vegetation_depth": 2,
    "climate_depth": 1,
    "num_heads": 4,
    "ablation_group": None,
    "use_climate": True,
    "use_landcover": True,
    "fusion_mode": "full",
    "use_physics_alignment": True,
    "use_lagged_physics": True,
    "use_hydrothermal_balance_descriptor": True,
    "use_water_stress_descriptor": True,
    "use_cumulative_water_memory_descriptor": True,
    "use_landcover_prior_fusion": True,
    "ecotone_prior_variant": "L4",
    "use_ecotone_prior": False,
    "ecotone_belt_weight": 1.0,
    "aux_landcover_weight": 0.0,
    "weak_landcover_weight": 0.0,
    "vegetation_gradient_weight": 0.1,
    "embedding_gradient_weight": 0.0,
    "physics_gradient_weight": 0.1,
    "smoothness_weight": 0.03,
    "sparsity_weight": 0.0,
    "probability_mass_weight": 0.05,
    "probability_mass_margin": 0.02,
    "probability_mass_under_margin": 0.04,
    "probability_mass_under_weight": 0.35,
    "multiscale_consistency_weight": 0.05,
    "multiscale_consistency_scales": [1, 2, 4],
    "weak_consistency_weight": 0.1,
    "weak_consistency_month_dropout": 0.15,
    "focal_gamma": 2.0,
    "weak_pos_weight": None,
    "ecotone_loss_type": "reliability_weighted",
    "consistency_loss_type": "mse",
    "physics_broad_gradient_weight": 0.5,
    "physics_heterogeneity_weight": 1.0,
    "physics_local_kernel_size": 5,
    "weak_boundary_dilation": 0,
    "weak_boundary_ignore_buffer": 1,
    "weak_boundary_majority_kernel": 3,
    "weak_boundary_min_patch_pixels": 9,
    "weak_boundary_connectivity": 4,
    "weak_boundary_ignore_ids": [0, 5, 7, 8, 10, 12],
    "weak_boundary_veg_gradient_quantile": 0.6,
    "weak_label_shift_pixels": 0,
    "weak_label_mask_dropout": 0.0,
    "observation_month_dropout": 0.0,
    "robustness_eval_seed": 2027,
    "tolerance_radius": 1,
    "topk_percent": 10.0,
    "small_component_pixels": 9,
    "spatial_connectivity": 8,
    "model_selection_primary_metric": "generalized_ecotone_clean_score",
    "clean_score_version": CLEAN_SCORE_VERSION,
    "selection_min_boundary_ratio": 0.01,
    "selection_max_boundary_ratio": 0.20,
    "selection_max_small_component_ratio": 0.50,
    "selection_min_mean_component_pixels": 16.0,
    "selection_max_mean_boundary_width": 24.0,
    "selection_max_overlap_disagreement": 0.10,
    "selection_rank_weight": 0.35,
    "selection_topk_weight": 0.20,
    "selection_monotonicity_weight": 0.05,
    "selection_contrast_weight": 0.20,
    "selection_probability_weight": 0.15,
    "selection_morphology_weight": 0.05,
    "selection_source_min_weight": 0.30,
    "selection_probability_skill_weight": 1.0,
    "process_gate_initial_bias": 0.0,
    "process_descriptor_anchor_scale": 0.0,
    "process_max_residual_ratio": 0.25,
    "lag_response_prior_strength": 0.25,
    "lag_attention_temperature": 0.75,
    "landcover_context_kernel_size": 5,
    "landcover_max_gate": 0.20,
    "landcover_max_residual_ratio": 0.10,
    "landcover_uncertainty_floor": 0.0,
    "landcover_uncertainty_power": 2.0,
    "landcover_detach_dynamic_context": True,
    "use_ecotone_patch_filter": None,
    "min_ecotone_label_mean": 0.02,
    "max_ecotone_label_mean": 0.25,
    "min_high_label_ratio": 0.01,
    "max_high_label_ratio": 0.30,
    "ecotone_high_threshold": 0.5,
    "merge_mode": "gaussian",
    "merge_sigma_scale": 0.25,
    "eval_batch_size": None,
    "full_map_eval_interval_epochs": 3,
    "full_map_eval_patch_size": 64,
    "full_map_eval_stride": 48,
    "full_map_eval_merge_mode": "gaussian",
    "clean_vegetation_min_original_fraction": CLEAN_VEGETATION_MIN_ORIGINAL_FRACTION,
    "use_stratified_ecotone_sampler": True,
    "stratified_index_stride": None,
    "stratified_tile_rows": 4,
    "stratified_tile_cols": 4,
    "stratified_cache_dir": None,
    "stratified_rebuild_index": False,
    "stratified_curriculum_mode": "p85_to_p75",
    "use_reliability_aware_sampling": True,
    "use_spatially_balanced_sampling": True,
}

def _timestamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())

def _deep_update(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge update into base and return base."""
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def _load_yaml_file(path: str | Path) -> dict[str, Any]:
    """Load one YAML configuration file."""
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file must contain a mapping: {path}")
    return data


def _load_config(paths: Sequence[str] | None) -> dict[str, Any]:
    """Load and merge YAML config files in order."""
    merged: dict[str, Any] = {}
    for path in paths or []:
        _deep_update(merged, _load_yaml_file(path))
    return merged


def _explicit_cli_dests(parser: argparse.ArgumentParser, argv: Sequence[str]) -> set[str]:
    """Return argparse destination names explicitly supplied by CLI."""
    option_to_dest: dict[str, str] = {}
    for action in parser._actions:
        for option in action.option_strings:
            option_to_dest[option] = action.dest
    explicit: set[str] = set()
    for token in argv:
        if not token.startswith("--"):
            continue
        option = token.split("=", 1)[0]
        dest = option_to_dest.get(option)
        if dest is not None:
            explicit.add(dest)
    return explicit


def _config_key_to_dest(path: str) -> str:
    """Map a YAML key path to the corresponding argparse attribute."""
    normalized = path.replace("-", "_")
    if normalized in CONFIG_ALIASES:
        return CONFIG_ALIASES[normalized]
    if "." in normalized:
        raise KeyError(
            f"Unknown nested config key {path!r}. Add an explicit CONFIG_ALIASES entry or remove the inert field."
        )
    return normalized


def _iter_config_values(config: dict[str, Any], prefix: str = "") -> Iterable[tuple[str, Any]]:
    """Yield dotted config paths and scalar/list values."""
    for key, value in config.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            yield from _iter_config_values(value, path)
        else:
            yield path, value


def _parse_override_value(raw: str) -> Any:
    """Parse override values with YAML scalar/list semantics."""
    return yaml.safe_load(raw)


def _set_nested_config(config: dict[str, Any], path: str, value: Any) -> None:
    """Set a dotted path in the merged config dictionary."""
    keys = path.split(".")
    cursor = config
    for key in keys[:-1]:
        cursor = cursor.setdefault(key, {})
        if not isinstance(cursor, dict):
            raise ValueError(f"Cannot set override inside non-mapping path: {path}")
    cursor[keys[-1]] = value


def _apply_config_to_args(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    argv: Sequence[str],
) -> argparse.Namespace:
    """Apply YAML config and explicit overrides to parsed argparse values.

    Precedence:
    1. argparse defaults
    2. YAML config files, merged in order
    3. explicitly supplied CLI options
    4. --override key=value entries
    """
    explicit_cli = _explicit_cli_dests(parser, argv)
    config = _load_config(args.config)
    known_dests = (
        {action.dest for action in parser._actions}
        | set(CONFIG_DEFAULTS)
        | set(CONFIG_ALIASES.values())
    )

    for path, value in _iter_config_values(config):
        if path.replace("-", "_") in DISABLED_VALIDATION_CONFIG_KEYS:
            continue
        dest = _config_key_to_dest(path)
        if dest not in known_dests:
            raise KeyError(f"Unknown config key {path!r} (resolved destination {dest!r}).")
        if dest not in explicit_cli:
            setattr(args, dest, value)

    for override in args.override or []:
        if "=" not in override:
            raise ValueError(f"--override must use key=value syntax, got: {override}")
        path, raw_value = override.split("=", 1)
        value = _parse_override_value(raw_value)
        _set_nested_config(config, path, value)
        dest = _config_key_to_dest(path)
        if dest not in known_dests:
            raise KeyError(f"Unknown override key {path!r} (resolved destination {dest!r}).")
        setattr(args, dest, value)

    for dest, value in CONFIG_DEFAULTS.items():
        if not hasattr(args, dest):
            setattr(args, dest, value)

    _resolve_output_path_templates(args)
    args.loaded_config = config
    args.config_paths = list(args.config or [])
    args.explicit_cli_dests = sorted(explicit_cli)
    return args


def _resolve_output_path_templates(args: argparse.Namespace) -> None:
    """Resolve logging paths that are intentionally relative to --output-dir."""
    output_dir = str(args.output_dir)
    replacements = {
        "${output_dir}": output_dir,
        "{output_dir}": output_dir,
        "$output_dir": output_dir,
    }
    for attr in ("tensorboard_dir", "debug_image_dir"):
        value = getattr(args, attr, None)
        if not isinstance(value, str):
            continue
        resolved = value
        for token, replacement in replacements.items():
            resolved = resolved.replace(token, replacement)
        setattr(args, attr, resolved)


def _resolved_config_snapshot(args: argparse.Namespace) -> dict[str, Any]:
    """Return the effective training configuration stored with outputs/checkpoints."""
    excluded = {"loaded_config"}
    snapshot = {key: value for key, value in vars(args).items() if key not in excluded}
    snapshot["process_fusion_version"] = PROCESS_FUSION_VERSION
    snapshot["loaded_config"] = getattr(args, "loaded_config", {})
    return snapshot


def _apply_ablation_group(args: argparse.Namespace) -> None:
    """Compatibility wrapper for the centralized experiment ablation registry."""

    _apply_registered_ablation_group(args)


def _write_resolved_config(output_paths: dict[str, Path], args: argparse.Namespace) -> None:
    """Persist the effective config for reproducibility."""
    snapshot = _resolved_config_snapshot(args)
    files: dict[str, Path] = {}
    for filename in ("resolved_config.yaml", "config.yaml"):
        path = output_paths["root"] / filename
        with path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(snapshot, handle, sort_keys=True, allow_unicode=True)
        files[Path(filename).stem] = path
    write_artifact_manifest(
        output_paths["metadata"] / "config_artifacts.json",
        artifact_type="resolved_config_manifest",
        files=files,
        metadata={"created_at": created_at()},
    )


def _apply_config_mapping_to_args(args: argparse.Namespace, config: dict[str, Any]) -> None:
    """Apply a loaded config mapping without overriding explicit CLI options."""
    explicit_cli = set(getattr(args, "explicit_cli_dests", []))
    for path, value in _iter_config_values(config):
        if path.replace("-", "_") in DISABLED_VALIDATION_CONFIG_KEYS:
            continue
        dest = _config_key_to_dest(path)
        if dest not in explicit_cli:
            setattr(args, dest, value)


def _apply_resolved_snapshot_to_args(args: argparse.Namespace, snapshot: dict[str, Any]) -> None:
    """Apply a saved argparse snapshot without overriding explicit CLI options."""
    explicit_cli = set(getattr(args, "explicit_cli_dests", []))
    skip = {"loaded_config", "explicit_cli_dests"}
    for key, value in snapshot.items():
        if key in skip or key in explicit_cli:
            continue
        setattr(args, key, value)
    loaded_config = snapshot.get("loaded_config")
    if isinstance(loaded_config, dict) and loaded_config:
        _apply_config_mapping_to_args(args, loaded_config)
        args.loaded_config = loaded_config


def _load_validation_config_if_needed(args: argparse.Namespace) -> None:
    """Load validation config from output snapshots or checkpoint metadata when CLI omitted it."""
    if args.mode not in {
        "freeze-selection",
        "threshold-sweep",
        "final-test",
        "profile",
    } or args.config_paths:
        return
    if not args.checkpoint:
        return

    output_dir = infer_output_dir_from_checkpoint(args.checkpoint)
    for filename in ("config.yaml", "resolved_config.yaml", "run_config.yaml"):
        path = output_dir / filename
        if not path.exists():
            continue
        snapshot = _load_yaml_file(path)
        if "loaded_config" in snapshot or "mode" in snapshot or "output_dir" in snapshot:
            _apply_resolved_snapshot_to_args(args, snapshot)
            args.loaded_config = snapshot.get("loaded_config", snapshot)
        else:
            _apply_config_mapping_to_args(args, snapshot)
            args.loaded_config = snapshot
        _resolve_output_path_templates(args)
        print(f"[{_timestamp()}] Loaded validation config from {path}")
        return

    try:
        checkpoint = _torch_load(args.checkpoint, map_location=torch.device("cpu"))
    except Exception as exc:
        print(
            f"[{_timestamp()}] WARNING: no config loaded for validation; "
            f"checkpoint metadata could not be read ({type(exc).__name__}: {exc})."
        )
        return
    checkpoint_config = checkpoint.get("config")
    if isinstance(checkpoint_config, dict) and checkpoint_config:
        _apply_resolved_snapshot_to_args(args, checkpoint_config)
        args.loaded_config = checkpoint_config.get("loaded_config", checkpoint_config)
        _resolve_output_path_templates(args)
        print(f"[{_timestamp()}] Loaded validation config from checkpoint metadata.")
        return

    print(f"[{_timestamp()}] WARNING: no config loaded for validation; using CLI/default settings.")


def parse_args() -> argparse.Namespace:
    """Parse staged training arguments."""
    parser = argparse.ArgumentParser(description="Train ecological boundary detection stages.")
    parser.add_argument(
        "--experiment-protocol",
        choices=("paper", "custom", "debug"),
        default="custom",
        help="Paper enforces the shared 16x500 deep-model update budget; custom/debug do not.",
    )
    parser.add_argument("--config", nargs="+", default=None, help="YAML config file(s), merged left to right.")
    parser.add_argument("--override", nargs="+", default=None, help="Override config values, e.g. loss.weak_boundary_majority_kernel=5.")
    parser.add_argument(
        "--mode",
        choices=(
            "overfit",
            "train",
            "freeze-selection",
            "reselect-checkpoint",
            "threshold-sweep",
            "final-test",
            "profile",
        ),
        required=True,
    )
    parser.add_argument(
        "--ablation-group",
        default=None,
        help=(
            "Paper group: M0-M3, WS-Soft/WS-Reliability/WS-Full, or "
            "ROBUST-Shift/ROBUST-Mask/ROBUST-Missing. Retired groups are rejected."
        ),
    )
    parser.add_argument("--city", default="IM")
    parser.add_argument("--root-dir", default="data")
    parser.add_argument("--output-dir", default="artifacts/runs/main/default")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--patch-size", type=int, default=32)
    parser.add_argument("--climate-patch-size", type=int, default=16)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--merge-mode", choices=("gaussian", "center", "average"), default="gaussian")
    parser.add_argument("--merge-sigma-scale", type=float, default=0.25)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--full-map-eval-interval-epochs", type=int, default=3)
    parser.add_argument("--full-map-eval-patch-size", type=int, default=64)
    parser.add_argument("--full-map-eval-stride", type=int, default=48)
    parser.add_argument("--full-map-eval-merge-mode", choices=("gaussian", "center", "average"), default="gaussian")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--years", nargs="+", type=int, default=None)
    parser.add_argument("--train-years", nargs="+", type=int, default=list(DEFAULT_TRAIN_YEARS))
    parser.add_argument("--val-years", nargs="+", type=int, default=list(DEFAULT_VAL_YEARS))
    parser.add_argument("--test-years", nargs="+", type=int, default=list(DEFAULT_TEST_YEARS))
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--steps-per-epoch", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--epoch-val-mode", choices=("patch", "sliding", "none"), default="patch")
    parser.add_argument("--val-max-batches", type=int, default=20)
    parser.add_argument("--val-max-scan-batches", type=int, default=500)
    parser.add_argument("--val-min-valid-ratio", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--grad-max-norm", type=float, default=1.0)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--checkpoint-interval", type=int, default=100)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument(
        "--checkpoint-dir",
        default=None,
        help="Directory containing epoch checkpoints for 2024 full-map reselection.",
    )
    parser.add_argument(
        "--checkpoint-glob",
        default="epoch_*.pt",
        help="Filename pattern inside --checkpoint-dir; defaults to epoch_*.pt.",
    )
    parser.add_argument("--profile-batch-size", type=int, default=1)
    parser.add_argument("--profile-time-steps", type=int, default=None)
    parser.add_argument("--profile-warmup", type=int, default=5)
    parser.add_argument("--profile-iterations", type=int, default=20)
    parser.add_argument(
        "--profile-full-map",
        action="store_true",
        help="Also time one end-to-end sliding-window map inference; requires --checkpoint.",
    )
    parser.add_argument(
        "--frozen-evaluation",
        default=None,
        help="Frozen validation-selection manifest required by final-test mode.",
    )
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--detect-anomaly", action="store_true")
    parser.add_argument("--use-tensorboard", action="store_true")
    parser.add_argument("--tensorboard-dir", default="${output_dir}/tensorboard")
    parser.add_argument("--tensorboard-debug-images", action="store_true")
    parser.add_argument("--tensorboard-image-interval", type=int, default=200)
    parser.add_argument("--vis-interval", type=int, default=50)
    parser.add_argument("--save-debug-images", action="store_true")
    parser.add_argument("--debug-image-dir", default="${output_dir}/debug_images")
    parser.add_argument(
        "--use-heterogeneous-patch-filter",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--use-ecotone-patch-filter", action="store_true", default=None)
    parser.add_argument("--min-valid-ratio", type=float, default=0.5)
    parser.add_argument("--min-ecotone-label-mean", type=float, default=0.02)
    parser.add_argument("--max-ecotone-label-mean", type=float, default=0.25)
    parser.add_argument("--min-high-label-ratio", type=float, default=0.01)
    parser.add_argument("--max-high-label-ratio", type=float, default=0.30)
    parser.add_argument("--ecotone-high-threshold", type=float, default=0.5)
    parser.add_argument(
        "--min-unique-landcover-classes",
        type=int,
        default=2,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--min-weak-boundary-ratio",
        type=float,
        default=0.01,
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--patch-filter-max-tries", type=int, default=50)
    parser.add_argument("--use-stratified-ecotone-sampler", action="store_true", default=None)
    parser.add_argument("--disable-stratified-ecotone-sampler", action="store_false", dest="use_stratified_ecotone_sampler", default=None)
    parser.add_argument("--stratified-index-stride", type=int, default=None)
    parser.add_argument("--stratified-tile-rows", type=int, default=4)
    parser.add_argument("--stratified-tile-cols", type=int, default=4)
    parser.add_argument("--stratified-cache-dir", default=None)
    parser.add_argument("--stratified-rebuild-index", action="store_true")
    parser.add_argument(
        "--use-reliability-aware-sampling",
        action="store_true",
        default=False,
        help="Filter non-uniform sampler strata by weak-label reliability (WS-Full).",
    )
    parser.add_argument(
        "--disable-reliability-aware-sampling",
        action="store_false",
        dest="use_reliability_aware_sampling",
    )
    parser.add_argument(
        "--use-spatially-balanced-sampling",
        action="store_true",
        default=True,
        help="Choose each continuous-prior stratum from the least-used spatial tile in the epoch.",
    )
    parser.add_argument(
        "--disable-spatially-balanced-sampling",
        action="store_false",
        dest="use_spatially_balanced_sampling",
    )
    parser.add_argument(
        "--stratified-curriculum-mode",
        choices=("p85_to_p75", "fixed_p85"),
        default="p85_to_p75",
    )
    parser.add_argument(
        "--save-geospatial-outputs",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--use-ecotone-prior", action="store_true")
    parser.add_argument("--ecotone-prior-variant", type=str.upper, choices=("L4",), default="L4")
    parser.add_argument("--ecotone-belt-weight", type=float, default=1.0)
    parser.add_argument(
        "--ecotone-loss-type",
        choices=("soft_bce", "reliability_weighted", "reliability_balanced"),
        default="reliability_weighted",
    )
    parser.add_argument("--probability-mass-weight", type=float, default=0.05)
    parser.add_argument("--probability-mass-margin", type=float, default=0.02)
    parser.add_argument("--probability-mass-under-margin", type=float, default=0.04)
    parser.add_argument("--probability-mass-under-weight", type=float, default=0.35)
    parser.add_argument("--multiscale-consistency-weight", type=float, default=0.05)
    parser.add_argument(
        "--multiscale-consistency-scales",
        nargs="+",
        type=int,
        default=[1, 2, 4],
    )
    parser.add_argument("--weak-consistency-weight", type=float, default=0.1)
    parser.add_argument("--weak-consistency-month-dropout", type=float, default=0.15)
    parser.add_argument(
        "--aux-landcover-weight",
        type=float,
        default=0.0,
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--boundary-threshold", type=float, default=0.3)
    parser.add_argument("--thresholds", nargs="+", type=float, default=None)
    parser.add_argument("--min-contour-length-pixels", type=int, default=3)
    parser.add_argument("--tolerance-radius", type=int, default=1)
    parser.add_argument("--topk-percent", type=float, default=10.0)
    parser.add_argument("--small-component-pixels", type=int, default=9)
    parser.add_argument("--spatial-connectivity", type=int, choices=(4, 8), default=8)
    parser.add_argument("--model-selection-primary-metric", default="clean_score")
    parser.add_argument("--selection-min-boundary-ratio", type=float, default=0.01)
    parser.add_argument("--selection-max-boundary-ratio", type=float, default=0.20)
    parser.add_argument("--selection-max-small-component-ratio", type=float, default=0.50)
    parser.add_argument("--selection-min-mean-component-pixels", type=float, default=16.0)
    parser.add_argument("--selection-max-mean-boundary-width", type=float, default=24.0)
    parser.add_argument("--selection-max-overlap-disagreement", type=float, default=0.10)
    parser.add_argument("--selection-rank-weight", type=float, default=0.35)
    parser.add_argument("--selection-topk-weight", type=float, default=0.20)
    parser.add_argument("--selection-monotonicity-weight", type=float, default=0.05)
    parser.add_argument("--selection-contrast-weight", type=float, default=0.20)
    parser.add_argument("--selection-probability-weight", type=float, default=0.15)
    parser.add_argument("--selection-morphology-weight", type=float, default=0.05)
    parser.add_argument("--selection-source-min-weight", type=float, default=0.30)
    parser.add_argument("--selection-probability-skill-weight", type=float, default=1.0)
    parser.add_argument(
        "--clean-vegetation-min-original-fraction",
        type=float,
        default=CLEAN_VEGETATION_MIN_ORIGINAL_FRACTION,
    )
    parser.add_argument("--progress-interval", type=int, default=25)
    parser.add_argument("--weak-boundary-dilation", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--weak-boundary-ignore-buffer", type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument("--weak-boundary-majority-kernel", type=int, default=3, help=argparse.SUPPRESS)
    parser.add_argument("--weak-boundary-min-patch-pixels", type=int, default=9, help=argparse.SUPPRESS)
    parser.add_argument(
        "--weak-boundary-connectivity",
        type=int,
        choices=(4, 8),
        default=4,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--weak-boundary-ignore-ids",
        nargs="+",
        type=int,
        default=[0, 5, 7, 8, 10, 12],
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--weak-boundary-veg-gradient-quantile",
        type=float,
        default=0.6,
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--weak-label-shift-pixels", type=int, default=0)
    parser.add_argument("--weak-label-mask-dropout", type=float, default=0.0)
    parser.add_argument("--observation-month-dropout", type=float, default=0.0)
    parser.add_argument(
        "--robustness-eval-seed",
        type=int,
        default=2027,
        help="Fixed validation corruption seed shared across training seeds.",
    )
    parser.add_argument("--use-climate", action="store_true", default=True)
    parser.add_argument("--disable-climate", action="store_false", dest="use_climate")
    parser.add_argument("--use-landcover", action="store_true", default=True)
    parser.add_argument("--disable-landcover", action="store_false", dest="use_landcover")
    parser.add_argument(
        "--fusion-mode",
        choices=("full", "concat", "none", "landcover_only"),
        default="full",
    )
    parser.add_argument("--use-physics-alignment", action="store_true", default=True)
    parser.add_argument("--disable-physics-alignment", action="store_false", dest="use_physics_alignment")
    parser.add_argument("--use-lagged-physics", action="store_true", default=True)
    parser.add_argument("--disable-lagged-physics", action="store_false", dest="use_lagged_physics")
    parser.add_argument("--use-hydrothermal-balance-descriptor", action="store_true", default=True)
    parser.add_argument(
        "--disable-hydrothermal-balance-descriptor",
        action="store_false",
        dest="use_hydrothermal_balance_descriptor",
    )
    parser.add_argument("--use-water-stress-descriptor", action="store_true", default=True)
    parser.add_argument(
        "--disable-water-stress-descriptor",
        action="store_false",
        dest="use_water_stress_descriptor",
    )
    parser.add_argument("--use-cumulative-water-memory-descriptor", action="store_true", default=True)
    parser.add_argument(
        "--disable-cumulative-water-memory-descriptor",
        action="store_false",
        dest="use_cumulative_water_memory_descriptor",
    )
    parser.add_argument("--use-landcover-prior-fusion", action="store_true", default=True)
    parser.add_argument("--disable-landcover-prior-fusion", action="store_false", dest="use_landcover_prior_fusion")
    parser.add_argument("--process-gate-initial-bias", type=float, default=0.0)
    parser.add_argument(
        "--process-descriptor-anchor-scale",
        type=float,
        default=CONFIG_DEFAULTS["process_descriptor_anchor_scale"],
        help=(
            "Optional process-conditioned residual adapter scale; disabled by "
            "default and forced to 0 for every registered paper experiment."
        ),
    )
    parser.add_argument("--process-max-residual-ratio", type=float, default=0.25)
    parser.add_argument("--lag-response-prior-strength", type=float, default=0.25)
    parser.add_argument("--lag-attention-temperature", type=float, default=0.75)
    parser.add_argument("--landcover-context-kernel-size", type=int, default=5)
    parser.add_argument("--landcover-max-gate", type=float, default=0.20)
    parser.add_argument("--landcover-max-residual-ratio", type=float, default=0.10)
    parser.add_argument("--landcover-uncertainty-floor", type=float, default=0.0)
    parser.add_argument("--landcover-uncertainty-power", type=float, default=2.0)
    parser.add_argument(
        "--landcover-detach-dynamic-context",
        action="store_true",
        default=True,
    )
    parser.add_argument(
        "--allow-landcover-gradient-to-dynamic-context",
        action="store_false",
        dest="landcover_detach_dynamic_context",
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args()
    args = _apply_config_to_args(args, parser, sys.argv[1:])
    _apply_ablation_group(args)
    if args.use_ecotone_patch_filter is None:
        args.use_ecotone_patch_filter = bool(args.use_ecotone_prior)
    if args.use_stratified_ecotone_sampler is None:
        args.use_stratified_ecotone_sampler = bool(CONFIG_DEFAULTS["use_stratified_ecotone_sampler"])
    return args


def _resolve_device(device: str) -> torch.device:
    """Resolve an available torch device."""
    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        print(f"[{_timestamp()}] CUDA is unavailable; using CPU.")
        return torch.device("cpu")
    return target


def _set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch random generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _mkdirs(output_dir: str | Path) -> dict[str, Path]:
    """Create training output directories."""
    root = Path(output_dir)
    paths = {
        "root": root,
        "debug": root / "debug",
        "checkpoints": root / "checkpoints",
        "logs": root / "logs",
        "predictions": root / "predictions",
        "metrics": root / "metrics",
        "tables": root / "tables",
        "metadata": root / "metadata",
        "efficiency": root / "efficiency",
        "diagnostics": root / "diagnostics",
        "landcover_diagnostics": root / "diagnostics" / "landcover",
        "debug_images": root / "debug_images",
        "tensorboard": root / "tensorboard",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def _threshold_sweep_paths(output_dir: str | Path, flat_predictions: bool = False) -> dict[str, Path]:
    """Create output directories for a standalone threshold sweep."""
    if not flat_predictions:
        return _mkdirs(output_dir)

    root = Path(output_dir)
    paths = {
        "root": root,
        "predictions": root,
        "metrics": root / "metrics",
        "tables": root / "tables",
        "metadata": root / "metadata",
        "diagnostics": root / "diagnostics",
        "landcover_diagnostics": root / "diagnostics" / "landcover",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def _normalized_years(values: Sequence[int] | None, *, name: str) -> list[int]:
    """Return a non-empty, sorted, duplicate-free year list."""
    years = sorted({int(value) for value in values or []})
    if not years:
        raise ValueError(f"{name} must contain at least one year.")
    return years


def _is_validation_threshold_selection(args: argparse.Namespace, years: Sequence[int]) -> bool:
    """Validate sweep isolation and report whether this is the configured validation split."""
    sweep_years = _normalized_years(years, name="threshold-sweep years")
    val_years = _normalized_years(args.val_years, name="val_years")
    test_years = _normalized_years(args.test_years, name="test_years")
    split_overlap = sorted(set(val_years) & set(test_years))
    if split_overlap:
        raise ValueError(f"Validation and final-test years overlap: {split_overlap}.")
    test_overlap = sorted(set(sweep_years) & set(test_years))
    if test_overlap:
        raise ValueError(
            "Threshold sweeping on configured final-test years is forbidden "
            f"({test_overlap}). Select checkpoint/threshold on val_years, then use --mode final-test."
        )
    return sweep_years == val_years


def _sha256_file(path: str | Path) -> str:
    """Return the SHA-256 digest of a frozen evaluation input."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _frozen_final_test_path(output_paths: dict[str, Path]) -> Path:
    """Return the validation-selection manifest path."""
    return output_paths["metrics"] / "frozen_final_test.json"


def _checkpoint_val_years(checkpoint: dict[str, Any]) -> list[int] | None:
    """Read the validation years saved in a checkpoint configuration."""
    config = checkpoint.get("config")
    if not isinstance(config, dict):
        return None
    values = config.get("val_years")
    if values is None:
        loaded = config.get("loaded_config")
        if isinstance(loaded, dict):
            data_config = loaded.get("data")
            if isinstance(data_config, dict):
                values = data_config.get("val_years")
    if values is None:
        return None
    return _normalized_years(values, name="checkpoint val_years")


def _require_current_process_fusion_checkpoint(
    checkpoint: dict[str, Any],
    *,
    context: str,
) -> None:
    """Reject formal evaluation of checkpoints from another process implementation."""
    config = checkpoint.get("config")
    stored = config.get("process_fusion_version") if isinstance(config, dict) else None
    if stored != PROCESS_FUSION_VERSION:
        raise ValueError(
            f"{context} requires process_fusion_version={PROCESS_FUSION_VERSION!r}; "
            f"the checkpoint stores {stored!r}. Retrain this registered group with the "
            "current co-registered driver-wise process implementation."
        )


def _frozen_evaluation_settings(args: argparse.Namespace) -> dict[str, Any]:
    """Capture inference and metric settings that must not change on the final test."""
    return {
        "patch_size": int(args.patch_size),
        "stride": int(args.stride),
        "merge_mode": str(args.merge_mode),
        "merge_sigma_scale": float(args.merge_sigma_scale),
        "eval_batch_size": None if args.eval_batch_size is None else int(args.eval_batch_size),
        "tolerance_radius": int(args.tolerance_radius),
        "topk_percent": float(args.topk_percent),
        "small_component_pixels": int(args.small_component_pixels),
        "spatial_connectivity": int(args.spatial_connectivity),
        "selection_min_boundary_ratio": float(args.selection_min_boundary_ratio),
        "selection_max_boundary_ratio": float(args.selection_max_boundary_ratio),
        "selection_max_small_component_ratio": float(
            args.selection_max_small_component_ratio
        ),
        "selection_min_mean_component_pixels": float(
            args.selection_min_mean_component_pixels
        ),
        "selection_max_mean_boundary_width": float(
            args.selection_max_mean_boundary_width
        ),
        "selection_max_overlap_disagreement": float(
            args.selection_max_overlap_disagreement
        ),
        "selection_rank_weight": float(args.selection_rank_weight),
        "selection_topk_weight": float(args.selection_topk_weight),
        "selection_monotonicity_weight": float(
            args.selection_monotonicity_weight
        ),
        "selection_contrast_weight": float(args.selection_contrast_weight),
        "selection_probability_weight": float(args.selection_probability_weight),
        "selection_morphology_weight": float(args.selection_morphology_weight),
        "selection_source_min_weight": float(args.selection_source_min_weight),
        "selection_probability_skill_weight": float(
            args.selection_probability_skill_weight
        ),
        "clean_score_version": CLEAN_SCORE_VERSION,
    }


def _write_frozen_final_test_manifest(
    *,
    path: Path,
    args: argparse.Namespace,
    checkpoint_path: str | Path,
    checkpoint: dict[str, Any],
    selection_years: Sequence[int],
    best_selection: dict[str, float],
    selection_source: str = "validation_full_map_evaluation",
    full_map_inference_performed: bool = True,
) -> Path:
    """Freeze validation-selected checkpoint, threshold, split, and evaluation settings."""
    if path.exists():
        raise FileExistsError(
            f"Frozen final-test manifest already exists: {path}. "
            "Do not re-select after freezing; use a new output directory for a new experiment."
        )
    selected_years = _normalized_years(selection_years, name="selection_years")
    val_years = _normalized_years(args.val_years, name="val_years")
    test_years = _normalized_years(args.test_years, name="test_years")
    if selected_years != val_years:
        raise ValueError(
            f"A final-test manifest can only be frozen from val_years={val_years}, got {selected_years}."
        )
    if set(selected_years) & set(test_years):
        raise ValueError("Validation selection years and final-test years must be disjoint.")

    _require_current_process_fusion_checkpoint(
        checkpoint,
        context="Freezing final-test metadata",
    )

    validation_metadata = checkpoint.get("validation_metadata")
    if not isinstance(validation_metadata, dict):
        raise ValueError(
            "The checkpoint has no full-map validation selection metadata. "
            "Freeze final testing from the validation-selected best.pt checkpoint."
        )
    checkpoint_years = _checkpoint_val_years(checkpoint)
    if checkpoint_years is not None and checkpoint_years != selected_years:
        raise ValueError(
            f"Checkpoint val_years={checkpoint_years} do not match threshold-selection years={selected_years}."
        )
    checkpoint_config = checkpoint.get("config") if isinstance(checkpoint.get("config"), dict) else {}
    requested_protocol = str(getattr(args, "experiment_protocol", "custom")).strip().lower()
    training_completion: dict[str, Any] | None = None
    resolved_checkpoint = Path(checkpoint_path).resolve()
    if requested_protocol == "paper":
        checkpoint_protocol = str(checkpoint_config.get("experiment_protocol", "custom")).strip().lower()
        if checkpoint_protocol != "paper":
            raise ValueError(
                "A paper final-test manifest requires a checkpoint trained with "
                "experiment_protocol=paper."
            )
        validate_deep_training_budget(
            epochs=int(checkpoint_config.get("epochs", 0)),
            steps_per_epoch=checkpoint_config.get("steps_per_epoch"),
            protocol_name="paper",
            context="Frozen proposed-model checkpoint",
        )
        completion_path = resolved_checkpoint.parent.parent / "metadata" / "training_completion.json"
        if not completion_path.is_file():
            raise FileNotFoundError(
                "Formal paper freezing requires the completed training proof written by the current "
                f"trainer: {completion_path}"
            )
        training_completion = json.loads(completion_path.read_text(encoding="utf-8"))
        completion_budget = training_completion.get("training_budget", {})
        if (
            training_completion.get("status") != "complete"
            or completion_budget.get("completed_as_planned") is not True
            or int(completion_budget.get("actual_optimizer_steps", -1))
            != int(args.epochs) * int(args.steps_per_epoch)
        ):
            raise ValueError(f"Training completion proof is invalid: {completion_path}")
        training_completion = {
            **training_completion,
            "path": str(completion_path.resolve()),
            "sha256": _sha256_file(completion_path),
        }
    primary_metric = str(checkpoint_config.get("model_selection_primary_metric", "clean_score")).strip().lower()
    if primary_metric not in {"clean_score", "generalized_ecotone_clean_score"}:
        raise ValueError(
            "The checkpoint was not selected with the process-clean score inside the predefined non-built domain."
        )

    payload = {
        "schema_version": FROZEN_FINAL_TEST_SCHEMA_VERSION,
        "status": "frozen",
        "created_at": _timestamp(),
        "freeze": {
            "selection_source": str(selection_source),
            "full_map_inference_performed": bool(full_map_inference_performed),
        },
        "city": str(args.city),
        "checkpoint": {
            "path": str(resolved_checkpoint),
            "sha256": _sha256_file(resolved_checkpoint),
            "epoch": checkpoint.get("epoch"),
            "global_step": checkpoint.get("global_step"),
            "process_fusion_version": PROCESS_FUSION_VERSION,
            "validation_metadata": _json_value(validation_metadata),
        },
        "selection": {
            "split": "validation",
            "years": selected_years,
            "primary_metric": "generalized_ecotone_clean_score",
            "clean_score_version": CLEAN_SCORE_VERSION,
            "threshold": float(best_selection["threshold"]),
            "threshold_role": "display_only_not_boundary_accuracy",
            "threshold_criterion": "predefined_boundary_threshold",
            "score": float(best_selection["model_selection_score"]),
            "metrics": _json_value(best_selection),
        },
        "final_test": {
            "split": "test",
            "years": test_years,
            "single_threshold_only": True,
        },
        "evaluation": _frozen_evaluation_settings(args),
    }
    if training_completion is not None:
        payload["training_completion"] = training_completion
    completion_city = (
        training_completion.get("city")
        if isinstance(training_completion, dict)
        else None
    )
    source_city = str(
        args.city if completion_city in (None, "") else completion_city
    )
    target_city = str(args.city)
    payload["domain_transfer"] = {
        "source_city": source_city,
        "target_city": target_city,
        "evaluation_type": (
            "within_region" if source_city == target_city else "cross_region_transfer"
        ),
    }
    reselection_path_value = getattr(args, "checkpoint_reselection_path", None)
    if reselection_path_value:
        reselection_path = Path(reselection_path_value).resolve()
        if not reselection_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint reselection artifact is missing: {reselection_path}"
            )
        payload["selection"]["checkpoint_reselection"] = {
            "path": str(reselection_path),
            "sha256": _sha256_file(reselection_path),
        }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def _checkpoint_full_map_selection(
    checkpoint: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Read and validate the full-map selection embedded in a best checkpoint."""
    validation_metadata = checkpoint.get("validation_metadata")
    if not isinstance(validation_metadata, dict):
        raise ValueError(
            "The checkpoint has no validation_metadata; use the newly trained "
            "best_full_map_selection.pt or reselect legacy epoch checkpoints on 2024."
        )
    if isinstance(validation_metadata.get("full_map_selection"), dict):
        validation_metadata = validation_metadata["full_map_selection"]
    if validation_metadata.get("criterion") != "model_selection_score":
        raise ValueError(
            "Metadata-only freezing requires a checkpoint selected by full-map "
            "model_selection_score."
        )

    best_selection = validation_metadata.get("best_row")
    if not isinstance(best_selection, dict):
        raise ValueError("Full-map validation metadata has no best_row selection metrics.")
    eval_config = validation_metadata.get("eval_config")
    if not isinstance(eval_config, dict):
        raise ValueError("Full-map validation metadata has no eval_config.")

    checkpoint_config = checkpoint.get("config")
    if not isinstance(checkpoint_config, dict):
        checkpoint_config = {}
    _require_current_process_fusion_checkpoint(
        checkpoint,
        context="Metadata-only freezing",
    )
    clean_score_version = str(
        best_selection.get(
            "clean_score_version",
            checkpoint_config.get("clean_score_version", ""),
        )
    )
    if not clean_score_version:
        legacy_signature = {
            "selection_min_boundary_ratio": 0.01,
            "selection_max_boundary_ratio": 0.20,
            "selection_max_small_component_ratio": 0.50,
            "selection_min_mean_component_pixels": 16.0,
            "selection_max_mean_boundary_width": 24.0,
            "selection_max_overlap_disagreement": 0.10,
            "selection_rank_weight": 0.35,
            "selection_topk_weight": 0.20,
            "selection_monotonicity_weight": 0.05,
            "selection_contrast_weight": 0.20,
            "selection_probability_weight": 0.15,
            "selection_morphology_weight": 0.05,
            "selection_source_min_weight": 0.30,
            "selection_probability_skill_weight": 1.0,
        }
        signature_matches = all(
            key in checkpoint_config
            and math.isclose(
                float(checkpoint_config[key]),
                expected,
                rel_tol=0.0,
                abs_tol=1.0e-8,
            )
            for key, expected in legacy_signature.items()
        )
        old_morphology_fields = {
            "morphology_ratio_score",
            "morphology_fragmentation_score",
            "morphology_width_score",
            "morphology_shape_score",
            "morphology_quality_score",
        }
        if signature_matches and old_morphology_fields.issubset(best_selection):
            clean_score_version = CLEAN_SCORE_VERSION
    if clean_score_version != CLEAN_SCORE_VERSION:
        raise ValueError(
            "Metadata-only freezing is allowed only for checkpoints selected with "
            f"{CLEAN_SCORE_VERSION!r}; got {clean_score_version!r}. Re-evaluate legacy "
            "epoch checkpoints on 2024 with --mode reselect-checkpoint."
        )
    if checkpoint.get("selection_metric") != "generalized_ecotone_clean_score":
        raise ValueError(
            "Checkpoint selection_metric is not generalized_ecotone_clean_score."
        )

    selected_score = float(
        best_selection.get(
            "generalized_ecotone_clean_score",
            best_selection.get("model_selection_score", float("nan")),
        )
    )
    row_score = float(best_selection.get("model_selection_score", float("nan")))
    stored_best_score = float(
        checkpoint.get("best_full_map_selection_score", float("nan"))
    )
    if not all(math.isfinite(value) for value in (selected_score, row_score, stored_best_score)):
        raise ValueError("Checkpoint full-map selection scores are incomplete or non-finite.")
    if not math.isclose(selected_score, row_score, rel_tol=0.0, abs_tol=1.0e-8):
        raise ValueError("Full-map best_row clean score does not match model_selection_score.")
    if not math.isclose(selected_score, stored_best_score, rel_tol=0.0, abs_tol=1.0e-8):
        raise ValueError(
            "Checkpoint metadata does not represent the stored best full-map selection."
        )

    selected_threshold = float(best_selection.get("threshold", float("nan")))
    metadata_threshold = float(validation_metadata.get("threshold", float("nan")))
    if not math.isfinite(selected_threshold) or not 0.0 <= selected_threshold <= 1.0:
        raise ValueError("Full-map best_row threshold must lie in [0, 1].")
    if not math.isclose(selected_threshold, metadata_threshold, rel_tol=0.0, abs_tol=1.0e-8):
        raise ValueError("Full-map threshold does not match validation metadata.")

    for key in (
        "patch_size",
        "stride",
        "merge_mode",
        "merge_sigma_scale",
        "tolerance_radius",
        "topk_percent",
        "small_component_pixels",
        "spatial_connectivity",
    ):
        if key not in eval_config:
            raise ValueError(f"Full-map eval_config is missing {key!r}.")
    return validation_metadata, dict(best_selection), dict(eval_config)


def _apply_checkpoint_full_map_eval_config(
    args: argparse.Namespace,
    eval_config: dict[str, Any],
) -> None:
    """Bind final-test inference settings to the training-time full-map validation."""
    args.patch_size = int(eval_config["patch_size"])
    args.stride = int(eval_config["stride"])
    args.merge_mode = str(eval_config["merge_mode"])
    args.merge_sigma_scale = float(eval_config["merge_sigma_scale"])
    args.tolerance_radius = int(eval_config["tolerance_radius"])
    args.topk_percent = float(eval_config["topk_percent"])
    args.small_component_pixels = int(eval_config["small_component_pixels"])
    args.spatial_connectivity = int(eval_config["spatial_connectivity"])


def run_freeze_selection(args: argparse.Namespace) -> None:
    """Freeze a completed training selection using checkpoint metadata only."""
    if not args.checkpoint:
        raise ValueError("--checkpoint is required for freeze-selection mode.")
    checkpoint_path = Path(args.checkpoint).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")

    checkpoint = _torch_load(checkpoint_path, map_location=torch.device("cpu"))
    _metadata, best_selection, eval_config = _checkpoint_full_map_selection(checkpoint)
    selection_years = _checkpoint_val_years(checkpoint)
    if selection_years is None:
        raise ValueError("Checkpoint configuration has no validation years.")
    requested_years = getattr(args, "years", None)
    if requested_years is not None and _normalized_years(
        requested_years,
        name="freeze-selection years",
    ) != selection_years:
        raise ValueError(
            "freeze-selection years must exactly match the checkpoint validation years."
        )

    _apply_checkpoint_full_map_eval_config(args, eval_config)
    args.boundary_threshold = float(best_selection["threshold"])
    args.thresholds = None
    args.years = list(selection_years)
    output_paths = _mkdirs(args.output_dir)
    frozen_path = _frozen_final_test_path(output_paths)
    manifest_path = _write_frozen_final_test_manifest(
        path=frozen_path,
        args=args,
        checkpoint_path=checkpoint_path,
        checkpoint=checkpoint,
        selection_years=selection_years,
        best_selection=best_selection,
        selection_source="checkpoint_validation_metadata",
        full_map_inference_performed=False,
    )
    print(
        f"[{_timestamp()}] Frozen final-test manifest from checkpoint metadata: "
        f"{manifest_path}"
    )
    print(
        f"[{_timestamp()}] No 2024 full-map inference was executed; "
        f"epoch={checkpoint.get('epoch')} "
        f"clean={best_selection['model_selection_score']:.6f} "
        f"threshold={best_selection['threshold']:.2f}"
    )


def _read_frozen_final_test_manifest(path: str | Path) -> dict[str, Any]:
    """Load and minimally validate a frozen final-test manifest."""
    manifest_path = Path(path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Frozen final-test manifest does not exist: {manifest_path}")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if int(payload.get("schema_version", -1)) != FROZEN_FINAL_TEST_SCHEMA_VERSION:
        raise ValueError(f"Unsupported frozen final-test schema in {manifest_path}.")
    if payload.get("status") != "frozen":
        raise ValueError(f"Final-test manifest is not frozen: {manifest_path}")
    for key in ("checkpoint", "selection", "final_test", "evaluation", "city"):
        if key not in payload:
            raise KeyError(f"Frozen final-test manifest is missing {key!r}: {manifest_path}")
    completion = payload.get("training_completion")
    if isinstance(completion, dict):
        completion_path = Path(str(completion.get("path", "")))
        if not completion_path.is_file():
            raise FileNotFoundError(f"Frozen training completion proof is missing: {completion_path}")
        expected_completion_hash = str(completion.get("sha256", ""))
        if _sha256_file(completion_path) != expected_completion_hash:
            raise ValueError(f"Frozen training completion proof hash mismatch: {completion_path}")
    return payload


def _manifest_checkpoint_path(manifest: dict[str, Any]) -> Path:
    """Resolve and verify the checkpoint bound to a frozen manifest."""
    checkpoint_info = manifest["checkpoint"]
    checkpoint_path = Path(checkpoint_info["path"])
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Frozen checkpoint does not exist: {checkpoint_path}")
    actual_digest = _sha256_file(checkpoint_path)
    expected_digest = str(checkpoint_info.get("sha256", ""))
    if actual_digest != expected_digest:
        raise ValueError(
            f"Frozen checkpoint hash mismatch for {checkpoint_path}; expected {expected_digest}, got {actual_digest}."
        )
    return checkpoint_path


def _prime_final_test_checkpoint(args: argparse.Namespace) -> None:
    """Bind final-test config loading to the checkpoint named by the frozen manifest."""
    if args.mode != "final-test":
        return
    if not args.frozen_evaluation:
        raise ValueError("--frozen-evaluation is required for final-test mode.")
    explicit = set(getattr(args, "explicit_cli_dests", []))
    forbidden = sorted(explicit & {"checkpoint", "years", "thresholds", "boundary_threshold"})
    if forbidden:
        raise ValueError(
            "final-test takes checkpoint, years, and threshold only from the frozen manifest; "
            f"remove CLI overrides for: {forbidden}."
        )
    manifest = _read_frozen_final_test_manifest(args.frozen_evaluation)
    args.checkpoint = str(_manifest_checkpoint_path(manifest))


def _apply_frozen_final_test_args(args: argparse.Namespace) -> dict[str, Any]:
    """Apply the immutable final-test split, threshold, and evaluation settings."""
    manifest = _read_frozen_final_test_manifest(args.frozen_evaluation)
    checkpoint_path = _manifest_checkpoint_path(manifest)
    selection_years = _normalized_years(manifest["selection"].get("years"), name="selection years")
    test_years = _normalized_years(manifest["final_test"].get("years"), name="final-test years")
    if set(selection_years) & set(test_years):
        raise ValueError("Frozen validation and final-test years overlap.")
    if manifest["selection"].get("split") != "validation" or manifest["final_test"].get("split") != "test":
        raise ValueError("Frozen manifest must bind validation selection to a separate test split.")
    if not bool(manifest["final_test"].get("single_threshold_only")):
        raise ValueError("Frozen manifest does not enforce single-threshold final testing.")
    primary_metric = str(manifest["selection"].get("primary_metric", "")).strip().lower()
    if primary_metric not in {"clean_score", "generalized_ecotone_clean_score"}:
        raise ValueError("Frozen final testing requires the process-clean non-built-domain selection metric.")
    score_version = str(manifest["selection"].get("clean_score_version", ""))
    if score_version != CLEAN_SCORE_VERSION:
        raise ValueError(
            f"Frozen manifest clean-score version {score_version!r} does not match "
            f"the current evaluator {CLEAN_SCORE_VERSION!r}."
        )
    process_fusion_version = str(
        manifest["checkpoint"].get("process_fusion_version", "")
    )
    if process_fusion_version != PROCESS_FUSION_VERSION:
        raise ValueError(
            f"Frozen manifest process-fusion version {process_fusion_version!r} does not "
            f"match the current implementation {PROCESS_FUSION_VERSION!r}."
        )
    frozen_threshold = float(manifest["selection"]["threshold"])
    if not 0.0 <= frozen_threshold <= 1.0:
        raise ValueError(f"Frozen threshold must be in [0, 1], got {frozen_threshold}.")

    args.checkpoint = str(checkpoint_path)
    args.city = str(manifest["city"])
    args.val_years = selection_years
    args.test_years = test_years
    args.years = test_years
    args.boundary_threshold = frozen_threshold
    args.thresholds = None
    for key, value in manifest["evaluation"].items():
        setattr(args, key, value)

    # The final-test command intentionally receives its checkpoint and split
    # from the frozen manifest.  Bind the paper-facing run identity to the
    # same immutable training proof as well; otherwise parser defaults (most
    # notably seed=17) can leak into the canonical result for seed 29/43 runs.
    completion = manifest.get("training_completion")
    if isinstance(completion, dict):
        completion_seed = completion.get("seed")
        if completion_seed not in (None, ""):
            try:
                args.seed = int(completion_seed)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Frozen training identity has an invalid seed: {completion_seed!r}."
                ) from exc
        completion_variant = completion.get("variant")
        if completion_variant not in (None, ""):
            args.ablation_group = str(completion_variant)

    # A frozen checkpoint may be evaluated either in its training region or in
    # a distinct transfer region. Older schema-v2 manifests already preserve
    # both identities: training_completion.city is the source and the
    # top-level city is the evaluation target. New manifests also record the
    # distinction explicitly so already-frozen cross-region tests stay valid.
    target_city = str(manifest["city"])
    completion_city = (
        completion.get("city") if isinstance(completion, dict) else None
    )
    default_source_city = (
        target_city if completion_city in (None, "") else str(completion_city)
    )
    domain_transfer = manifest.get("domain_transfer")
    if isinstance(domain_transfer, dict):
        source_city = str(domain_transfer.get("source_city", default_source_city))
        declared_target_city = str(domain_transfer.get("target_city", target_city))
        if declared_target_city != target_city:
            raise ValueError(
                "Frozen domain-transfer target city does not match the final-test "
                f"manifest: {declared_target_city!r} != {target_city!r}."
            )
        if completion_city not in (None, "") and source_city != str(completion_city):
            raise ValueError(
                "Frozen domain-transfer source city does not match the training "
                f"identity: {source_city!r} != {completion_city!r}."
            )
        expected_type = (
            "within_region" if source_city == target_city else "cross_region_transfer"
        )
        evaluation_type = str(
            domain_transfer.get("evaluation_type", expected_type)
        )
        if evaluation_type != expected_type:
            raise ValueError(
                "Frozen domain-transfer evaluation type is inconsistent with its "
                f"source/target cities: {evaluation_type!r} != {expected_type!r}."
            )
    else:
        source_city = default_source_city
    args.source_city = source_city
    args.target_city = target_city
    args.is_cross_region = source_city != target_city
    return manifest


def _final_test_receipt_paths(manifest_path: str | Path) -> tuple[Path, Path]:
    """Return immutable completion-receipt and in-progress lock paths."""
    parent = Path(manifest_path).parent
    return parent / "final_test_receipt.json", parent / "final_test_running.lock"


def _acquire_final_test_lock(manifest_path: str | Path) -> tuple[Path, Path]:
    """Prevent a completed or concurrent final test from running again."""
    receipt_path, lock_path = _final_test_receipt_paths(manifest_path)
    if receipt_path.exists():
        raise FileExistsError(
            f"Final test is already complete according to {receipt_path}; "
            "the frozen test split must not be evaluated again."
        )
    try:
        with lock_path.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps({"status": "running", "started_at": _timestamp()}, indent=2))
    except FileExistsError as exc:
        raise RuntimeError(
            f"A final test is already running, or a stale lock remains: {lock_path}"
        ) from exc
    return receipt_path, lock_path


def infer_output_dir_from_checkpoint(checkpoint_path: str | Path) -> Path:
    """Infer an experiment output directory from a checkpoint path."""
    path = Path(checkpoint_path)
    if path.parent.name == "checkpoints":
        return path.parent.parent
    return Path("artifacts/runs/main/default")


def _checkpoint_sweep_name(checkpoint_path: str | Path) -> str:
    """Return a filesystem-safe name for checkpoint-specific sweep outputs."""
    name = Path(checkpoint_path).stem or "checkpoint"
    safe = "".join(
        char if char.isalnum() or char in {"_", "-", "."} else "_"
        for char in name
    ).strip("._")
    return safe or "checkpoint"


def _output_dir_was_explicit(args: argparse.Namespace) -> bool:
    """Return whether --output-dir was explicitly supplied on the CLI."""
    return "output_dir" in set(getattr(args, "explicit_cli_dests", []))


def _prepare_validation_output_args(args: argparse.Namespace) -> None:
    """Resolve validation/sweep output directory and original-grid sliding stride."""
    if args.checkpoint and not _output_dir_was_explicit(args):
        old_output_dir = str(args.output_dir)
        experiment_dir = infer_output_dir_from_checkpoint(args.checkpoint)
        if args.mode == "final-test":
            args.output_dir = str(experiment_dir / "final_test")
        else:
            args.output_dir = str(experiment_dir / "predictions" / _checkpoint_sweep_name(args.checkpoint))
        for attr, dirname in (("debug_image_dir", "debug_images"), ("tensorboard_dir", "tensorboard")):
            value = getattr(args, attr, None)
            if isinstance(value, str) and Path(value) == Path(old_output_dir) / dirname:
                setattr(args, attr, str(Path(args.output_dir) / dirname))
        _resolve_output_path_templates(args)
    if args.stride is None:
        args.stride = max(int(args.patch_size) // 2, 1)
    elif int(args.stride) >= int(args.patch_size):
        print(
            f"[{_timestamp()}] WARNING: validation stride is greater than or equal to patch_size; "
            "non-overlapping inference can create grid artifacts. "
            f"Recommended stride for original-grid threshold sweep: {max(int(args.patch_size) // 2, 1)}.",
            flush=True,
        )
    output_role = "Final-test" if args.mode == "final-test" else "Validation"
    print(f"[{_timestamp()}] {output_role} outputs will be saved to: {args.output_dir}")


def _debug_image_dir(args: argparse.Namespace) -> Path:
    """Create and return the configured debug-image directory."""
    path = Path(args.debug_image_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _eval_batch_size(args: argparse.Namespace) -> int:
    """Return the batch size used by deterministic validation/inference."""
    value = getattr(args, "eval_batch_size", None)
    return max(int(value if value is not None else args.batch_size), 1)


def _make_tensorboard_logger(args: argparse.Namespace) -> BoundaryTensorBoardLogger | None:
    """Create an optional TensorBoard logger."""
    if not args.use_tensorboard:
        return None
    logger = BoundaryTensorBoardLogger(args.tensorboard_dir)
    if logger.enabled:
        print(f"[{_timestamp()}] tensorboard --logdir {args.tensorboard_dir}")
    return logger


def _landcover_filter_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    """Return landcover patch-filter parameters from CLI args."""
    return {
        "min_valid_ratio": float(args.min_valid_ratio),
        "min_unique_landcover_classes": int(args.min_unique_landcover_classes),
        "min_weak_boundary_ratio": float(args.min_weak_boundary_ratio),
        "patch_filter_max_tries": int(args.patch_filter_max_tries),
        "use_heterogeneous_patch_filter": bool(args.use_heterogeneous_patch_filter),
    }


def _weak_boundary_kwargs(args: argparse.Namespace, veg_features: Tensor | None = None) -> dict[str, Any]:
    """Return configured weak-boundary generation parameters."""
    quantile = float(args.weak_boundary_veg_gradient_quantile)
    return {
        "dilation": int(args.weak_boundary_dilation),
        "ignore_ids": tuple(int(value) for value in args.weak_boundary_ignore_ids),
        "majority_kernel": int(args.weak_boundary_majority_kernel),
        "min_patch_pixels": int(args.weak_boundary_min_patch_pixels),
        "connectivity": int(args.weak_boundary_connectivity),
        "ignore_buffer": int(args.weak_boundary_ignore_buffer),
        "veg_features": veg_features,
        "veg_gradient_quantile": None if veg_features is None or quantile < 0.0 else quantile,
    }


def _dataset_samples_for_optimizer_steps(args: argparse.Namespace) -> int | None:
    """Convert requested optimizer steps to map-style Dataset samples.

    DataLoader length is ceil(len(dataset) / batch_size). The CLI argument
    --steps-per-epoch is intended to mean optimizer steps, so the underlying
    random-crop Dataset must expose batch_size * steps_per_epoch samples.
    """
    if args.steps_per_epoch is None:
        return None
    return int(args.steps_per_epoch) * int(args.batch_size)


def _landcover_batch_stats(landcover: Tensor) -> dict[str, float]:
    """Return compact patch diagnostics for training logs."""
    return summarize_landcover_batch(landcover.detach().cpu())


def _physics_target_stats(
    climate: Tensor,
    climate_stats: dict[str, dict[str, float]] | None,
) -> dict[str, float]:
    """Summarize the current native-grid physics target."""
    target = physics_gradient_target(
        x_climate=climate.detach(),
        climate_stats=climate_stats,
    )
    return {
        "physics_target_mean": float(target.mean().detach().cpu().item()),
        "physics_target_max": float(target.max().detach().cpu().item()),
        "physics_target_nonzero_ratio": float((target > 1.0e-6).float().mean().detach().cpu().item()),
    }


def _cleanup_memory() -> None:
    """Release Python and CUDA caches after heavy logging/validation steps."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _maybe_log_debug_visuals(
    args: argparse.Namespace,
    tb_logger: BoundaryTensorBoardLogger | None,
    prefix: str,
    step: int,
    outputs: dict[str, Tensor],
    landcover: Tensor,
    vegetation: Tensor | None,
    climate: Tensor | None,
    climate_stats: dict[str, dict[str, float]] | None,
    image_name: str,
    overlay_name: str | None = None,
    save_numpy: bool = False,
    valid_mask: Tensor | None = None,
) -> None:
    """Save optional PNG/NumPy debug outputs and TensorBoard figures."""
    display_outputs = outputs
    display_title = f"{prefix} step {step}"
    if valid_mask is not None:
        logits = outputs["boundary_logits"]
        valid = valid_mask.detach().to(device=logits.device).bool()
        if valid.dim() == 3:
            valid = valid.unsqueeze(1)
        if valid.dim() != 4 or valid.shape[1] != 1:
            raise ValueError("Debug valid_mask must have shape [B,H,W] or [B,1,H,W].")
        if tuple(valid.shape[-2:]) != tuple(logits.shape[-2:]):
            valid = F.interpolate(valid.float(), size=logits.shape[-2:], mode="nearest").bool()
        if valid.shape[0] != logits.shape[0]:
            raise ValueError("Debug valid_mask and boundary logits must share a batch size.")
        display_outputs = dict(outputs)
        display_outputs["boundary_logits"] = torch.where(
            valid,
            logits,
            torch.full_like(logits, -20.0),
        )
        display_title += f" | clean_valid={float(valid.float().mean().item()):.3f}"
    debug_dir = _debug_image_dir(args) if (args.save_debug_images or save_numpy) else None
    if args.save_debug_images:
        if debug_dir is None:
            raise RuntimeError("Debug image directory was not initialized.")
        image_path = debug_dir / image_name
        save_debug_visualization(
            output_path=image_path,
            boundary_logits=display_outputs["boundary_logits"],
            landcover=landcover,
            veg_features=vegetation,
            z_all=display_outputs.get("z_all"),
            x_climate=climate,
            climate_stats=climate_stats,
            title=display_title,
        )
        if overlay_name is not None and vegetation is not None:
            save_boundary_overlay(
                output_path=debug_dir / overlay_name,
                boundary_logits=display_outputs["boundary_logits"],
                veg_features=vegetation,
                landcover=landcover,
                title=display_title,
            )
    if save_numpy:
        if debug_dir is None:
            raise RuntimeError("Debug NumPy directory was not initialized.")
        image_path = debug_dir / image_name
        save_boundary_numpy(
            output_path=image_path.with_suffix(".npy"),
            boundary_logits=display_outputs["boundary_logits"],
        )
    should_log_tensorboard_images = (
        tb_logger is not None
        and tb_logger.enabled
        and bool(getattr(args, "tensorboard_debug_images", False))
        and step % max(int(getattr(args, "tensorboard_image_interval", 200)), 1) == 0
    )
    if should_log_tensorboard_images:
        tb_logger.log_debug_images(
            step=step,
            boundary_logits=display_outputs["boundary_logits"],
            landcover=landcover,
            veg_features=vegetation,
            z_all=display_outputs.get("z_all"),
            x_climate=climate,
            climate_stats=climate_stats,
            prefix=prefix,
        )


def _json_value(value: Any) -> Any:
    """Convert tensors and paths to JSON-safe scalar values."""
    if isinstance(value, Tensor):
        if value.numel() != 1:
            return value.detach().cpu().tolist()
        return float(value.detach().cpu().item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_value(item) for item in value]
    return value


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    """Append one JSON row to a JSONL log."""
    stamped = dict(row)
    stamped.setdefault("created_at", created_at())
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_json_value(stamped), ensure_ascii=True) + "\n")


def _export_training_plot_tables(
    output_paths: dict[str, Path],
    *,
    run_identifier: str | None = None,
) -> None:
    """Materialize append-only logs as CSV/JSON tables for scientific plots."""
    specifications = (
        (output_paths["logs"] / "train_log.jsonl", output_paths["tables"], "training_curve"),
        (output_paths["logs"] / "patch_val_metrics.jsonl", output_paths["tables"], "patch_validation_curve"),
        (output_paths["logs"] / "full_map_val_metrics.jsonl", output_paths["tables"], "full_map_validation_curve"),
        (output_paths["logs"] / "sampler_log.jsonl", output_paths["tables"], "sampler_curve"),
        (
            output_paths["landcover_diagnostics"] / "patch_val_metrics.jsonl",
            output_paths["landcover_diagnostics"],
            "patch_validation_lc_diagnostics",
        ),
    )
    files: dict[str, Path] = {}
    for source, destination, stem in specifications:
        result = export_jsonl_table(
            source=source,
            output_dir=destination,
            stem=stem,
            artifact_type=stem,
            metadata={"run_id": run_identifier} if run_identifier else None,
        )
        if result is not None:
            json_path, csv_path = result
            files[f"{stem}_json"] = json_path
            files[f"{stem}_csv"] = csv_path
    if files:
        write_artifact_manifest(
            output_paths["metadata"] / "training_plot_tables.json",
            artifact_type="training_plot_table_manifest",
            files=files,
            metadata={
                "lc_diagnostics_separated": True,
                **({"run_id": run_identifier} if run_identifier else {}),
            },
        )


def _write_training_completion(
    output_paths: dict[str, Path],
    args: argparse.Namespace,
    *,
    global_step: int,
) -> Path:
    """Write a completion proof used before freezing a formal final test."""
    budget = training_budget_record(
        args,
        family="proposed",
        actual_optimizer_steps=int(global_step),
    )
    payload = {
        "schema_version": "ecoregion.training_completion/v1",
        "artifact_type": "training_completion",
        "created_at": created_at(),
        "status": "complete",
        "run_id": str(getattr(args, "run_id", "")),
        "family": "proposed",
        "method": "ecological_boundary_pipeline",
        "variant": str(getattr(args, "ablation_group", None) or "full"),
        "seed": int(args.seed),
        "city": str(args.city),
        "protocol": str(getattr(args, "experiment_protocol", "custom")),
        "training_budget": budget,
    }
    path = output_paths["metadata"] / "training_completion.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def _write_epoch_validation_metrics(
    output_paths: dict[str, Path],
    epoch: int,
    val_row: dict[str, Any],
    is_best: bool = False,
    prefix: str = "patch_val",
    best_filename: str | None = None,
) -> None:
    """Persist epoch validation metrics under output_dir/metrics."""
    metrics_dir = output_paths["metrics"]
    epoch_path = metrics_dir / f"{prefix}_epoch_{int(epoch):03d}.json"
    epoch_path.write_text(json.dumps(_json_value(val_row), indent=2, sort_keys=True), encoding="utf-8")
    _append_jsonl(metrics_dir / f"{prefix}_metrics.jsonl", val_row)
    if is_best and best_filename:
        (metrics_dir / best_filename).write_text(
            json.dumps(_json_value(val_row), indent=2, sort_keys=True),
            encoding="utf-8",
        )


def _assert_finite(name: str, tensor: Tensor) -> None:
    """Stop when a tensor has non-finite values."""
    if not torch.isfinite(tensor).all():
        raise FloatingPointError(f"{name} contains NaN or inf values.")


def _assert_loss_finite(loss: Tensor) -> None:
    """Stop on non-finite scalar loss."""
    if loss.numel() != 1 or not torch.isfinite(loss):
        raise FloatingPointError(f"Boundary loss is non-finite: {loss.detach().cpu()!r}")


def _model_outputs_finite(outputs: dict[str, Tensor]) -> None:
    """Check named model outputs for finite values."""
    for name, tensor in outputs.items():
        _assert_finite(name, tensor)


def _assert_gradients_finite(model: nn.Module) -> None:
    """Stop when any materialized parameter gradient is non-finite."""
    for name, parameter in model.named_parameters():
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
            raise FloatingPointError(f"Gradient for {name} contains NaN or inf values.")


def _probability_stats(boundary_logits: Tensor) -> dict[str, float]:
    """Return scalar sigmoid boundary probability summary."""
    probability = torch.sigmoid(boundary_logits.detach())
    return {
        "boundary_prob_mean": float(probability.mean().cpu().item()),
        "boundary_prob_min": float(probability.min().cpu().item()),
        "boundary_prob_max": float(probability.max().cpu().item()),
    }


def _process_fusion_stats(outputs: dict[str, Tensor]) -> dict[str, float]:
    """Summarize whether process and optional LC residual branches are active."""
    stats: dict[str, float] = {}

    def add_distribution(prefix: str, tensor: Tensor) -> None:
        values = tensor.detach().float().flatten()
        if values.numel() == 0:
            return
        quantiles = torch.quantile(
            values,
            torch.tensor(
                [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99],
                device=values.device,
            ),
        )
        stats.update(
            {
                f"{prefix}_mean": float(values.mean().cpu().item()),
                f"{prefix}_std": float(values.std(unbiased=False).cpu().item()),
                f"{prefix}_min": float(values.min().cpu().item()),
                f"{prefix}_p01": float(quantiles[0].cpu().item()),
                f"{prefix}_p05": float(quantiles[1].cpu().item()),
                f"{prefix}_p25": float(quantiles[2].cpu().item()),
                f"{prefix}_p50": float(quantiles[3].cpu().item()),
                f"{prefix}_p75": float(quantiles[4].cpu().item()),
                f"{prefix}_p95": float(quantiles[5].cpu().item()),
                f"{prefix}_p99": float(quantiles[6].cpu().item()),
                f"{prefix}_max": float(values.max().cpu().item()),
            }
        )

    state = outputs.get("process_base_state")
    if not isinstance(state, Tensor):
        state = outputs.get("z_vc")

    def add_delta_ratio(output_name: str, metric_name: str) -> None:
        delta_tensor = outputs.get(output_name)
        if not isinstance(delta_tensor, Tensor) or not isinstance(state, Tensor):
            return
        delta_norm = delta_tensor.detach().float().square().mean().sqrt()
        state_norm = state.detach().float().square().mean().sqrt()
        stats[metric_name] = float(
            (delta_norm / state_norm.clamp_min(1.0e-6)).cpu().item()
        )

    raw_gate = outputs.get("process_raw_gate")
    if isinstance(raw_gate, Tensor):
        add_distribution("process_raw_gate", raw_gate)
        raw_values = raw_gate.detach().float()
        stats["process_raw_gate_low_saturation_ratio"] = float(
            (raw_values <= 0.05).float().mean().cpu().item()
        )
        stats["process_raw_gate_high_saturation_ratio"] = float(
            (raw_values >= 0.95).float().mean().cpu().item()
        )
    gate = outputs.get("process_gate")
    if isinstance(gate, Tensor):
        add_distribution("process_gate", gate)
        gate_values = gate.detach().float()
        stats["process_gate_low_saturation_ratio"] = float(
            (gate_values <= 0.05).float().mean().cpu().item()
        )
        stats["process_gate_high_saturation_ratio"] = float(
            (gate_values >= 0.95).float().mean().cpu().item()
        )
        stats["process_gate_closed_ratio"] = float(
            (gate_values <= 1.0e-3).float().mean().cpu().item()
        )
    add_delta_ratio("process_delta", "process_delta_to_state_norm_ratio")
    add_delta_ratio(
        "process_attention_delta",
        "process_attention_delta_to_state_norm_ratio",
    )
    add_delta_ratio(
        "process_descriptor_delta",
        "process_descriptor_delta_to_state_norm_ratio",
    )
    add_delta_ratio(
        "process_gated_delta",
        "process_gated_delta_to_state_norm_ratio",
    )
    add_delta_ratio(
        "process_effective_delta",
        "process_effective_delta_to_state_norm_ratio",
    )
    cap_scale = outputs.get("process_residual_cap_scale")
    if isinstance(cap_scale, Tensor):
        add_distribution("process_residual_cap_scale", cap_scale)
        stats["process_delta_cap_hit_ratio"] = float(
            (cap_scale.detach().float() < (1.0 - 1.0e-6)).float().mean().cpu().item()
        )
    process_reliability = outputs.get("process_reliability")
    if isinstance(process_reliability, Tensor):
        stats["process_reliability_mean"] = float(
            process_reliability.detach().float().mean().cpu().item()
        )
    lag_weights = outputs.get("process_lag_weights")
    if isinstance(lag_weights, Tensor) and lag_weights.shape[1] > 1:
        weights = lag_weights.detach().float().clamp_min(1.0e-8)
        entropy = -(weights * weights.log()).sum(dim=1) / math.log(float(weights.shape[1]))
        stats["process_lag_entropy"] = float(entropy.mean().cpu().item())
        if weights.dim() == 5 and weights.shape[-1] == 4:
            driver_names = ("ppt", "water_balance", "soil", "neg_vpd")
            selected = weights.argmax(dim=1)
            for driver_index, driver_name in enumerate(driver_names):
                for lag_index in range(weights.shape[1]):
                    stats[f"process_lag_{driver_name}_{lag_index}_mean_weight"] = float(
                        weights[:, lag_index, ..., driver_index].mean().cpu().item()
                    )
                    stats[f"process_lag_{driver_name}_{lag_index}_selected_ratio"] = float(
                        (selected[..., driver_index] == lag_index).float().mean().cpu().item()
                    )
                lag_axis = torch.arange(
                    weights.shape[1],
                    device=weights.device,
                    dtype=weights.dtype,
                ).view(1, -1, 1, 1)
                driver_weights = weights[..., driver_index]
                stats[f"process_lag_{driver_name}_mean_month"] = float(
                    (driver_weights * lag_axis).sum(dim=1).mean().cpu().item()
                )
    landcover_gate = outputs.get("landcover_gate")
    if isinstance(landcover_gate, Tensor):
        values = landcover_gate.detach().float().flatten()
        stats.update(
            {
                "landcover_gate_mean": float(values.mean().cpu().item()),
                "landcover_gate_p05": float(torch.quantile(values, 0.05).cpu().item()),
                "landcover_gate_p50": float(torch.quantile(values, 0.50).cpu().item()),
                "landcover_gate_p95": float(torch.quantile(values, 0.95).cpu().item()),
            }
        )
    landcover_delta = outputs.get("landcover_delta")
    state = outputs.get("z_vc")
    if isinstance(landcover_delta, Tensor) and isinstance(state, Tensor):
        delta_norm = landcover_delta.detach().float().square().mean().sqrt()
        state_norm = state.detach().float().square().mean().sqrt()
        stats["landcover_delta_to_state_norm_ratio"] = float(
            (delta_norm / state_norm.clamp_min(1.0e-6)).cpu().item()
        )
    landcover_normalized_delta = outputs.get("landcover_normalized_delta")
    if isinstance(landcover_normalized_delta, Tensor) and isinstance(state, Tensor):
        normalized_norm = landcover_normalized_delta.detach().float().square().mean().sqrt()
        state_norm = state.detach().float().square().mean().sqrt()
        stats["landcover_normalized_delta_to_state_norm_ratio"] = float(
            (normalized_norm / state_norm.clamp_min(1.0e-6)).cpu().item()
        )
    landcover_effective_delta = outputs.get("landcover_effective_delta")
    if isinstance(landcover_effective_delta, Tensor) and isinstance(state, Tensor):
        effective_norm = landcover_effective_delta.detach().float().square().mean().sqrt()
        state_norm = state.detach().float().square().mean().sqrt()
        stats["landcover_effective_delta_to_state_norm_ratio"] = float(
            (effective_norm / state_norm.clamp_min(1.0e-6)).cpu().item()
        )
    return stats


def _module_grad_norm(module: nn.Module) -> float:
    """Return the finite L2 norm of all materialized gradients in one module."""
    squared = 0.0
    for parameter in module.parameters():
        if parameter.grad is not None:
            squared += float(parameter.grad.detach().float().square().sum().cpu().item())
    return float(math.sqrt(squared))


def _diagnostic_row(
    diagnostics: dict[str, Tensor],
    loss: Tensor,
    epoch: int,
    step: int,
    lr: float,
    boundary_logits: Tensor,
) -> dict[str, Any]:
    """Build one scalar training log row."""
    row: dict[str, Any] = {
        "epoch": int(epoch),
        "step": int(step),
        "total_loss": loss.detach(),
        "lr": float(lr),
        **_probability_stats(boundary_logits),
    }
    for name in (
        "ecotone_belt_loss",
        "vegetation_gradient_loss",
        "embedding_gradient_loss",
        "physics_gradient_loss",
        "smoothness_loss",
        "sparsity_loss",
        "probability_mass_loss",
        "multiscale_consistency_loss",
        "weak_consistency_loss",
        "physics_target_mean",
        "physics_target_max",
        "physics_target_nonzero_ratio",
        "physics_target_signal_ratio",
        "ecotone_label_mean",
        "ecotone_mask_valid_ratio",
        "ecotone_reliability_mean",
        "train_process_valid_ratio",
        "climate_attention_valid_ratio",
    ):
        row[name] = diagnostics.get(name, loss.detach() * 0.0)
    return row


def _window_from_patch_metadata(patch: dict[str, Any]) -> dict[str, int]:
    """Convert DataLoader patch metadata to a shared window dictionary."""
    window = patch["window"]
    return {
        "row_off": int(window["row_off"]),
        "col_off": int(window["col_off"]),
        "height": int(window["height"]),
        "width": int(window["width"]),
    }


def _window_tuple_from_dict(window: dict[str, int]) -> tuple[int, int, int, int]:
    """Convert a shared window dictionary to Dataset internal tuple order."""
    return (
        int(window["col_off"]),
        int(window["row_off"]),
        int(window["width"]),
        int(window["height"]),
    )


def _window_center_xy(transform: Any, window: dict[str, int]) -> tuple[float, float]:
    """Return map-coordinate center for one raster window."""
    col = float(window["col_off"]) + float(window["width"]) / 2.0
    row = float(window["row_off"]) + float(window["height"]) / 2.0
    x, y = transform * (col, row)
    return float(x), float(y)


def _nearest_index(values: np.ndarray, coordinate: float) -> int:
    """Return nearest coordinate index for ascending or descending arrays."""
    if values.ndim != 1 or values.size == 0:
        raise ValueError("Climate coordinate values must be a non-empty 1D array.")
    return int(np.abs(values.astype("float64", copy=False) - float(coordinate)).argmin())


def _centered_offset(center_index: int, patch_size: int, axis_size: int) -> int:
    """Return a clamped fixed-size window offset centered on an index."""
    if patch_size <= 0:
        raise ValueError("patch_size must be positive.")
    if patch_size > axis_size:
        raise ValueError(f"climate_patch_size={patch_size} exceeds climate axis size={axis_size}.")
    offset = int(center_index) - int(patch_size) // 2
    return max(0, min(offset, int(axis_size) - int(patch_size)))


def _climate_window_for_vegetation_window(
    vegetation_grid: Any,
    climate_grid: Any,
    vegetation_window: dict[str, int],
    climate_patch_size: int,
) -> dict[str, int]:
    """Map a vegetation/landcover window center to a TerraClimate patch window."""
    x, y = _window_center_xy(vegetation_grid.transform, vegetation_window)
    col_center = _nearest_index(climate_grid.x_values, x)
    row_center = _nearest_index(climate_grid.y_values, y)
    col_off = _centered_offset(col_center, int(climate_patch_size), int(climate_grid.width))
    row_off = _centered_offset(row_center, int(climate_patch_size), int(climate_grid.height))
    return {
        "row_off": int(row_off),
        "col_off": int(col_off),
        "height": int(climate_patch_size),
        "width": int(climate_patch_size),
    }


def _fractional_axis_indices(axis_values: np.ndarray, coordinates: np.ndarray) -> np.ndarray:
    """Map coordinates to fractional indices on an ascending/descending axis."""
    axis = np.asarray(axis_values, dtype="float64")
    values = np.asarray(coordinates, dtype="float64")
    if axis.ndim != 1 or axis.size < 2:
        raise ValueError("Climate coordinate axis must contain at least two values.")
    if axis[0] <= axis[-1]:
        return np.interp(values, axis, np.arange(axis.size, dtype="float64"))
    reversed_indices = np.interp(values, axis[::-1], np.arange(axis.size, dtype="float64"))
    return (axis.size - 1) - reversed_indices


def _align_climate_to_vegetation_window(
    climate: Tensor,
    climate_grid: Any,
    climate_window: dict[str, int],
    vegetation_grid: Any,
    vegetation_window: dict[str, int],
    *,
    mode: str = "bilinear",
    padding_mode: str = "border",
) -> Tensor:
    """Sample climate at exact vegetation-pixel centers for loss/metric targets.

    The original native 16x16 climate patch remains the model's broad context.
    This aligned tensor covers only the vegetation window's true geographic
    extent, preventing the context extent from being compressed to 32x32.
    """
    height = int(vegetation_window["height"])
    width = int(vegetation_window["width"])
    rows = np.arange(int(vegetation_window["row_off"]), int(vegetation_window["row_off"]) + height)
    cols = np.arange(int(vegetation_window["col_off"]), int(vegetation_window["col_off"]) + width)
    col_grid, row_grid = np.meshgrid(cols + 0.5, rows + 0.5)
    x = (
        vegetation_grid.transform.a * col_grid
        + vegetation_grid.transform.b * row_grid
        + vegetation_grid.transform.c
    )
    y = (
        vegetation_grid.transform.d * col_grid
        + vegetation_grid.transform.e * row_grid
        + vegetation_grid.transform.f
    )
    global_cols = _fractional_axis_indices(climate_grid.x_values, x)
    global_rows = _fractional_axis_indices(climate_grid.y_values, y)
    local_cols = global_cols - float(climate_window["col_off"])
    local_rows = global_rows - float(climate_window["row_off"])
    context_height = int(climate_window["height"])
    context_width = int(climate_window["width"])
    grid_x = 2.0 * local_cols / max(float(context_width - 1), 1.0) - 1.0
    grid_y = 2.0 * local_rows / max(float(context_height - 1), 1.0) - 1.0
    sampling_grid = torch.from_numpy(np.stack([grid_x, grid_y], axis=-1).astype("float32"))
    time_steps, channels, source_height, source_width = climate.shape
    source = climate.reshape(time_steps * channels, 1, source_height, source_width).float()
    sampled = F.grid_sample(
        source,
        sampling_grid.unsqueeze(0).expand(time_steps * channels, -1, -1, -1),
        mode=mode,
        padding_mode=padding_mode,
        align_corners=True,
    )
    return sampled.reshape(time_steps, channels, height, width)


def _clean_valid_mask(
    vegetation: Tensor,
    aligned_climate_validity: Tensor,
    landcover: Tensor | None = None,
    *,
    min_climate_valid_fraction: float = CLEAN_CLIMATE_MIN_VALID_FRACTION,
    min_vegetation_original_fraction: float = CLEAN_VEGETATION_MIN_ORIGINAL_FRACTION,
) -> Tensor:
    """Return the strict process-valid, non-built-up domain as ``[B,1,H,W]``.

    The vegetation term requires a configurable fraction of time steps to
    contain original (not gap-filled) observations with positive valid-
    observation counts. The climate term is computed from raw-data validity
    retained before normalization and zero filling. Compact WorldCover class 5
    (built-up) is excluded as a predefined task-domain rule; it never becomes
    positive transition evidence.
    """
    if vegetation.dim() != 5:
        raise ValueError(f"Expected vegetation [B,T,C,H,W], got {tuple(vegetation.shape)}.")
    if aligned_climate_validity.dim() != 5:
        raise ValueError(
            "Expected aligned climate validity [B,T,C,H,W], got "
            f"{tuple(aligned_climate_validity.shape)}."
        )
    if tuple(vegetation.shape[-2:]) != tuple(aligned_climate_validity.shape[-2:]):
        raise ValueError(
            "Vegetation and aligned climate validity must share spatial dimensions, got "
            f"{tuple(vegetation.shape[-2:])} and {tuple(aligned_climate_validity.shape[-2:])}."
        )
    threshold = float(min_climate_valid_fraction)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("min_climate_valid_fraction must be in [0, 1].")
    vegetation_threshold = float(min_vegetation_original_fraction)
    if not 0.0 <= vegetation_threshold <= 1.0:
        raise ValueError("min_vegetation_original_fraction must be in [0, 1].")

    valid_count_channel = VEGETATION_FEATURE_ORDER.index("VALID_OBS_COUNT")
    fill_method_channel = VEGETATION_FEATURE_ORDER.index("FILL_METHOD")
    mask_reason_channel = VEGETATION_FEATURE_ORDER.index("MASK_REASON")
    valid_count = vegetation[:, :, valid_count_channel]
    fill_method = vegetation[:, :, fill_method_channel]
    mask_reason = vegetation[:, :, mask_reason_channel]
    original_observation = (
        (valid_count > 0.0)
        & (fill_method.round() == 0.0)
        & (mask_reason.round() == 0.0)
    )
    vegetation_original_fraction = original_observation.float().mean(
        dim=1,
        keepdim=True,
    )
    vegetation_valid = vegetation_original_fraction >= vegetation_threshold

    fully_supported_climate = aligned_climate_validity.float() >= (1.0 - 1.0e-6)
    climate_valid_fraction = fully_supported_climate.float().mean(dim=(1, 2), keepdim=False).unsqueeze(1)
    climate_valid = climate_valid_fraction >= threshold
    clean = vegetation_valid & climate_valid
    if landcover is not None:
        landcover_domain = landcover.detach().to(device=clean.device)
        if landcover_domain.dim() == 4 and landcover_domain.shape[1] == 1:
            landcover_domain = landcover_domain[:, 0]
        if landcover_domain.dim() != 3:
            raise ValueError(
                f"Expected landcover [B,H,W] or [B,1,H,W], got {tuple(landcover_domain.shape)}."
            )
        if tuple(landcover_domain.shape[-2:]) != tuple(clean.shape[-2:]):
            landcover_domain = F.interpolate(
                landcover_domain.unsqueeze(1).float(),
                size=clean.shape[-2:],
                mode="nearest",
            )[:, 0]
        clean = clean & (landcover_domain.round() != 5).unsqueeze(1)
    return clean


def _training_process_validity(
    vegetation: Tensor,
    aligned_climate_validity: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return process support plus raw observation fractions on the vegetation grid.

    Unlike the deliberately strict clean-evaluation mask, training accepts a
    pixel when it has at least one genuine vegetation observation and at least
    one valid raw climate value.  The two fractions are returned separately so
    weak-label reliability can down-weight partially observed pixels.
    """
    if vegetation.dim() != 5:
        raise ValueError(f"Expected vegetation [B,T,C,H,W], got {tuple(vegetation.shape)}.")
    if aligned_climate_validity.dim() != 5:
        raise ValueError(
            "Expected aligned climate validity [B,T,C,H,W], got "
            f"{tuple(aligned_climate_validity.shape)}."
        )
    if tuple(vegetation.shape[-2:]) != tuple(aligned_climate_validity.shape[-2:]):
        raise ValueError("Vegetation and climate validity must share spatial dimensions.")

    valid_count_channel = VEGETATION_FEATURE_ORDER.index("VALID_OBS_COUNT")
    fill_method_channel = VEGETATION_FEATURE_ORDER.index("FILL_METHOD")
    mask_reason_channel = VEGETATION_FEATURE_ORDER.index("MASK_REASON")
    original_observation = (
        (vegetation[:, :, valid_count_channel] > 0.0)
        & (vegetation[:, :, fill_method_channel].round() == 0.0)
        & (vegetation[:, :, mask_reason_channel].round() == 0.0)
    )
    vegetation_fraction = original_observation.float().mean(dim=1, keepdim=True)
    climate_fraction = aligned_climate_validity.float().clamp(0.0, 1.0).mean(
        dim=(1, 2), keepdim=False
    ).unsqueeze(1)
    process_valid = (vegetation_fraction > 0.0) & (climate_fraction > 0.0)
    return process_valid, vegetation_fraction, climate_fraction


def _ecotone_training_mask(
    vegetation: Tensor,
    aligned_climate_validity: Tensor,
    supervision_mask: Tensor,
) -> Tensor:
    """Intersect weak supervision with the shared raw-process support domain."""
    process_valid, _, _ = _training_process_validity(
        vegetation,
        aligned_climate_validity,
    )
    mask = supervision_mask.to(device=process_valid.device)
    if mask.dim() == 3:
        mask = mask.unsqueeze(1)
    if mask.dim() != 4 or mask.shape[0] != process_valid.shape[0]:
        raise ValueError("supervision_mask must have shape [B,H,W] or [B,C,H,W].")
    if mask.shape[1] != 1:
        mask = mask.any(dim=1, keepdim=True)
    if tuple(mask.shape[-2:]) != tuple(process_valid.shape[-2:]):
        raise ValueError("supervision_mask and process-valid mask must share spatial dimensions.")
    return mask.bool() & process_valid


def _apply_observation_month_dropout(
    vegetation: Tensor,
    climate: Tensor,
    aligned_climate: Tensor,
    aligned_climate_validity: Tensor,
    fraction: float,
    *,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Mask the same random months across model modalities for robustness tests."""
    rate = float(fraction)
    if not 0.0 <= rate < 1.0:
        raise ValueError("observation_month_dropout must be in [0, 1).")
    if rate == 0.0:
        return vegetation, climate, aligned_climate, aligned_climate_validity
    if vegetation.dim() != 5 or climate.dim() != 5 or aligned_climate.dim() != 5:
        raise ValueError("Observation dropout expects [B,T,C,H,W] tensors.")
    batch_size, time_steps = vegetation.shape[:2]
    if climate.shape[:2] != (batch_size, time_steps) or aligned_climate.shape[:2] != (
        batch_size,
        time_steps,
    ):
        raise ValueError("Vegetation and climate tensors must share batch/time dimensions.")
    if aligned_climate_validity.shape[:2] != (batch_size, time_steps):
        raise ValueError("Aligned climate validity must share batch/time dimensions.")

    drop_count = max(1, min(time_steps - 1, int(round(rate * time_steps))))
    random_scores = torch.rand(
        (batch_size, time_steps),
        device=vegetation.device,
        generator=generator,
    )
    dropped = torch.zeros((batch_size, time_steps), dtype=torch.bool, device=vegetation.device)
    dropped.scatter_(1, random_scores.topk(drop_count, dim=1).indices, True)
    dropped_5d = dropped[:, :, None, None, None]

    vegetation_out = vegetation.clone().masked_fill(dropped_5d, 0.0)
    for channel_name in ("FILL_METHOD", "TEMPORAL_GAP_LENGTH", "MASK_REASON"):
        channel = VEGETATION_FEATURE_ORDER.index(channel_name)
        vegetation_out[:, :, channel] = torch.where(
            dropped[:, :, None, None],
            torch.full_like(vegetation_out[:, :, channel], 255.0),
            vegetation_out[:, :, channel],
        )
    climate_out = climate.clone().masked_fill(dropped_5d, 0.0)
    aligned_out = aligned_climate.clone().masked_fill(dropped_5d, 0.0)
    validity_out = aligned_climate_validity.clone().masked_fill(dropped_5d, 0.0)
    return vegetation_out, climate_out, aligned_out, validity_out


def _co_registered_climate_inputs(
    aligned_climate: Tensor,
    aligned_validity: Tensor,
    *,
    encoder_size: tuple[int, int],
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return local encoder and exact process grids over one geographic extent.

    The encoder grid may be smaller for efficiency, but it is downsampled from
    the exact vegetation-aligned tensor. The original broad native context is
    never compressed into the vegetation patch.
    """
    if aligned_climate.dim() != 5 or aligned_validity.dim() != 5:
        raise ValueError("Aligned climate and validity must have shape [B,T,C,H,W].")
    if aligned_climate.shape != aligned_validity.shape:
        raise ValueError(
            "Aligned climate and validity must share the exact [B,T,C,H,W] contract."
        )
    batch, steps, channels, height, width = aligned_climate.shape
    target_size = (int(encoder_size[0]), int(encoder_size[1]))
    if target_size[0] <= 0 or target_size[1] <= 0:
        raise ValueError("Climate encoder spatial size must be positive.")
    process_climate = aligned_climate
    process_validity = aligned_validity.float().clamp(0.0, 1.0)
    if (height, width) == target_size:
        return process_climate, process_validity, process_climate, process_validity
    encoder_climate = F.interpolate(
        aligned_climate.reshape(batch * steps, channels, height, width),
        size=target_size,
        mode="bilinear",
        align_corners=False,
    ).reshape(batch, steps, channels, *target_size)
    encoder_validity = F.interpolate(
        process_validity.reshape(batch * steps, channels, height, width),
        size=target_size,
        mode="area",
    ).reshape(batch, steps, channels, *target_size)
    return encoder_climate, encoder_validity, process_climate, process_validity


def _evaluation_dropout_generator(
    args: argparse.Namespace,
    device: torch.device,
    *,
    stream: int,
) -> torch.Generator:
    """Return a deterministic generator independent of the training RNG state."""
    seed = int(getattr(args, "robustness_eval_seed", 2027)) + int(stream)
    generator_device = "cuda" if device.type == "cuda" else "cpu"
    generator = torch.Generator(device=generator_device)
    generator.manual_seed(seed)
    return generator


def _windows_from_batch(batch: dict[str, Any]) -> list[dict[str, int]]:
    """Extract aligned windows from a vegetation batch."""
    return [_window_from_patch_metadata(patch) for patch in batch["metadata"]["patches"]]


def _first_window(patch_size: int) -> list[dict[str, int]]:
    """Return one deterministic top-left patch window."""
    return [
        {
            "row_off": 0,
            "col_off": 0,
            "height": int(patch_size),
            "width": int(patch_size),
        }
    ]


def _same_batch_size(x: Tensor, expected: int) -> Tensor:
    """Repeat or trim a batch dimension to match another modality batch size."""
    if x.shape[0] == expected:
        return x
    indices = torch.arange(expected) % x.shape[0]
    return x[indices]


def _restrict_landcover_sampler_to_vegetation_grid(
    landcover_loader: Any,
    vegetation_loader: Any,
) -> None:
    """Restrict random landcover windows to the vegetation raster extent.

    Some exported WorldCover rasters can differ from Sentinel-2 products by one
    column/row because of export rounding. Heterogeneous training samples from
    landcover first, then reads vegetation at the same pixel window. Restricting
    the landcover sampler to the common extent prevents edge windows from
    producing partial vegetation reads such as 31x32 for a requested 32x32 patch.
    """
    landcover_dataset = landcover_loader.dataset
    vegetation_grid = vegetation_loader.dataset.grid
    landcover_dataset.width = min(int(landcover_dataset.width), int(vegetation_grid.width))
    landcover_dataset.height = min(int(landcover_dataset.height), int(vegetation_grid.height))


def _next_cycled(iterator, loader):
    """Return the next DataLoader batch and restart at exhaustion."""
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(loader)
        return next(iterator), iterator


def _landcover_batch_for_windows(
    args: argparse.Namespace,
    windows: Sequence[dict[str, int]],
) -> dict[str, Any]:
    """Load one landcover batch from vegetation-aligned windows."""
    loader = build_landcover_dataloader(
        city=args.city,
        root_dir=args.root_dir,
        batch_size=len(windows),
        patch_size=args.patch_size,
        num_workers=args.num_workers,
        shuffle=False,
        split="test",
        windows=list(windows),
    )
    return next(iter(loader))


def _vegetation_batch_for_windows(
    args: argparse.Namespace,
    windows: Sequence[dict[str, int]],
    years: Sequence[int],
    dataset: Any | None = None,
) -> dict[str, Any]:
    """Load one vegetation batch from a list of accepted landcover windows."""
    if dataset is not None:
        samples: list[dict[str, Any]] = []
        for window in windows:
            veg, metadata = dataset._assemble_window(_window_tuple_from_dict(window))
            samples.append(
                {
                    "veg": veg,
                    "periods": list(dataset.periods),
                    "metadata": metadata,
                }
            )
        return vegetation_collate_fn(samples)

    loader = build_vegetation_dataloader(
        city=args.city,
        root_dir=args.root_dir,
        batch_size=len(windows),
        patch_size=args.patch_size,
        num_workers=args.num_workers,
        shuffle=False,
        split="test",
        years=years,
        windows=list(windows),
    )
    return next(iter(loader))


def _climate_batch_for_vegetation_windows(
    args: argparse.Namespace,
    windows: Sequence[dict[str, int]],
    years: Sequence[int],
    climate_stats: dict[str, dict[str, float]] | None,
    vegetation_grid: Any,
    dataset: Any | None = None,
) -> dict[str, Any]:
    """Load TerraClimate patches geographically aligned to vegetation windows."""
    if dataset is None:
        loader = build_climate_dataloader(
            city=args.city,
            root_dir=args.root_dir,
            batch_size=1,
            patch_size=args.climate_patch_size,
            num_workers=args.num_workers,
            shuffle=False,
            split="test",
            years=years,
            normalization_stats=climate_stats,
        )
        dataset = loader.dataset

    samples: list[dict[str, Any]] = []
    aligned_climate_samples: list[Tensor] = []
    aligned_validity_samples: list[Tensor] = []
    for vegetation_window in windows:
        climate_window = _climate_window_for_vegetation_window(
            vegetation_grid=vegetation_grid,
            climate_grid=dataset.grid,
            vegetation_window=vegetation_window,
            climate_patch_size=int(args.climate_patch_size),
        )
        climate = dataset._read_window(_window_tuple_from_dict(climate_window))
        climate_validity = dataset._read_validity_window(_window_tuple_from_dict(climate_window))
        aligned_climate_samples.append(
            _align_climate_to_vegetation_window(
                climate=climate,
                climate_grid=dataset.grid,
                climate_window=climate_window,
                vegetation_grid=vegetation_grid,
                vegetation_window=vegetation_window,
            )
        )
        aligned_validity_samples.append(
            _align_climate_to_vegetation_window(
                climate=climate_validity.float(),
                climate_grid=dataset.grid,
                climate_window=climate_window,
                vegetation_grid=vegetation_grid,
                vegetation_window=vegetation_window,
                mode="bilinear",
                padding_mode="zeros",
            )
        )
        samples.append(
            {
                "climate": climate,
                "valid_mask": climate_validity,
                "periods": list(dataset.periods),
                "metadata": {
                    "city": dataset.city,
                    "split": dataset.split,
                    "window": climate_window,
                    "source_vegetation_window": dict(vegetation_window),
                    "feature_order": ["ppt", "tmax", "tmin", "vpd", "soil", "pet"],
                    "normalization": dataset.normalization_stats,
                },
            }
        )
    batch = climate_collate_fn(samples)
    batch["aligned_climate"] = torch.stack(aligned_climate_samples, dim=0)
    batch["aligned_valid_mask"] = torch.stack(aligned_validity_samples, dim=0)
    return batch


def _aligned_climate_for_model(
    climate_batch: dict[str, Any],
    vegetation: Tensor,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Return the only climate tensor allowed to enter a model or feature adapter.

    ``climate_batch["climate"]`` is the native, wider TerraClimate read context.
    It is retained for I/O provenance only.  Model-facing code must instead use
    the climate tensor geographically reprojected onto the exact vegetation
    window.  Keeping this check in one place prevents train/eval/profile paths
    from silently learning a resized but geographically different context.
    """
    if vegetation.dim() != 5:
        raise ValueError("Vegetation model input must have shape [B,T,C,H,W].")
    if "aligned_climate" not in climate_batch:
        raise KeyError(
            "Climate batch is missing 'aligned_climate'; native climate context "
            "must never be used as model input."
        )
    if "aligned_valid_mask" not in climate_batch:
        raise KeyError("Climate batch is missing the co-registered 'aligned_valid_mask'.")
    aligned_climate = climate_batch["aligned_climate"]
    aligned_validity = climate_batch["aligned_valid_mask"]
    if not isinstance(aligned_climate, Tensor) or not isinstance(aligned_validity, Tensor):
        raise TypeError("Aligned climate and validity entries must be torch tensors.")
    if aligned_climate.dim() != 5 or aligned_validity.dim() != 5:
        raise ValueError("Aligned climate and validity must have shape [B,T,C,H,W].")
    if aligned_climate.shape != aligned_validity.shape:
        raise ValueError(
            "Aligned climate and validity must share the exact [B,T,C,H,W] contract."
        )
    expected = (
        int(vegetation.shape[0]),
        int(vegetation.shape[1]),
        6,
        int(vegetation.shape[-2]),
        int(vegetation.shape[-1]),
    )
    if tuple(aligned_climate.shape) != expected:
        raise ValueError(
            "Model climate must be geographically co-registered with vegetation: "
            f"expected {expected}, got {tuple(aligned_climate.shape)}."
        )
    target_device = vegetation.device if device is None else device
    return aligned_climate.to(device=target_device, dtype=dtype)


def _ecotone_prior_paths(args: argparse.Namespace) -> dict[str, Path]:
    """Resolve required processed ecotone-prior rasters."""
    city = str(args.city).upper()
    variant = normalize_prior_variant(getattr(args, "ecotone_prior_variant", "L4"))
    if variant != "L4":
        raise ValueError(
            f"Only the canonical L4 process prior is supported for training; got {variant!r}."
        )
    suffix = ""
    roots = (
        Path(args.root_dir) / "ecotone_prior" / city / "processed",
        Path(args.root_dir) / "ecotone_prior" / city,
    )
    filenames = {
        "ecotone_label": f"ecotone_soft_label_{city}{suffix}.tif",
        "ecotone_mask": f"ecotone_supervision_mask_{city}{suffix}.tif",
        "ecotone_reliability": f"ecotone_reliability_{city}{suffix}.tif",
        "task_domain_mask": f"non_built_task_domain_mask_{city}{suffix}.tif",
    }
    paths: dict[str, Path] = {}
    for key, filename in filenames.items():
        for root in roots:
            candidate = root / filename
            if candidate.exists():
                paths[key] = candidate
                break
        else:
            paths[key] = roots[0] / filename
    missing = {
        key: path
        for key, path in paths.items()
        if not path.exists()
    }
    if missing:
        compatibility_hint = ""
        if set(missing) == {"task_domain_mask"}:
            compatibility_hint = (
                " Existing process-prior rasters predate the required non-built "
                "task-domain isolation and are not compatible with the current "
                "experiment protocol; rebuilding all files is required."
            )
        raise FileNotFoundError(
            f"Ecotone prior not found for variant {variant}. "
            f"Run python run.py --stage build-ecotone-prior --city {city} "
            f"--ecotone-prior-variant {variant} --overwrite first."
            f"{compatibility_hint} "
            f"Missing: {{"
            + ", ".join(f"{key!r}: {str(path)!r}" for key, path in missing.items())
            + "}"
        )
    return paths


def _read_prior_window(path: Path, window: dict[str, int]) -> Tensor:
    """Read one single-band prior raster window as [1,H,W]."""
    import rasterio
    from rasterio.windows import Window

    rio_window = Window(
        col_off=int(window["col_off"]),
        row_off=int(window["row_off"]),
        width=int(window["width"]),
        height=int(window["height"]),
    )
    with rasterio.open(path) as dataset:
        array = dataset.read(1, window=rio_window).astype("float32")
        nodata = dataset.nodata
    expected = (int(window["height"]), int(window["width"]))
    if array.shape != expected:
        raise ValueError(f"Prior window read from {path} returned {array.shape}, expected {expected}.")
    if nodata is not None:
        array = np.where(array == nodata, 0.0, array)
    array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0).astype("float32", copy=False)
    return torch.from_numpy(array).unsqueeze(0)


def _ecotone_prior_batch_for_windows(
    args: argparse.Namespace,
    windows: Sequence[dict[str, int]],
) -> dict[str, Tensor]:
    """Load priors and recover the observation-valid soft-abstention domain."""
    paths = _ecotone_prior_paths(args)
    samples: dict[str, list[Tensor]] = {key: [] for key in paths}
    for window in windows:
        for key, path in paths.items():
            samples[key].append(_read_prior_window(path, window))
    batch = {key: torch.stack(value, dim=0) for key, value in samples.items()}
    if "ecotone_reliability" in batch:
        # Backward compatibility for canonical L4 rasters created before soft
        # abstention: positive reliability denotes observed evidence even when
        # the legacy hard mask removed a conflicting pixel.
        batch["ecotone_mask"] = (
            batch["ecotone_reliability"].float() > 0.0
        ).to(dtype=batch["ecotone_mask"].dtype)
    return batch


def _random_grid_window(grid: Any, patch_size: int) -> dict[str, int]:
    """Sample one fixed-size window inside a vegetation-aligned grid."""
    width = int(grid.width)
    height = int(grid.height)
    patch = int(patch_size)
    if patch > width or patch > height:
        raise ValueError(f"patch_size={patch} exceeds vegetation grid {height}x{width}.")
    return {
        "row_off": random.randint(0, height - patch),
        "col_off": random.randint(0, width - patch),
        "height": patch,
        "width": patch,
    }


def _ecotone_patch_stats_from_prior(prior_batch: dict[str, Tensor], args: argparse.Namespace) -> dict[str, float]:
    """Summarize ecotone-prior supervision density for a prior batch."""
    label = prior_batch["ecotone_label"].float().clamp(0.0, 1.0)
    mask = prior_batch["ecotone_mask"].float() > 0.5
    valid_pixels = mask.float().sum().clamp_min(1.0)
    valid_label = torch.where(mask, label, torch.zeros_like(label))
    high = (label > float(args.ecotone_high_threshold)) & mask
    stats = {
        "ecotone_label_mean": float(valid_label.sum().item() / float(valid_pixels.item())),
        "high_label_ratio": float(high.float().sum().item() / float(valid_pixels.item())),
        "ecotone_mask_valid_ratio": float(mask.float().mean().item()),
    }
    if "ecotone_reliability" in prior_batch:
        reliability = prior_batch["ecotone_reliability"].float().clamp(0.0, 1.0)
        stats["ecotone_reliability_mean"] = float(
            (reliability * mask.float()).sum().item() / float(valid_pixels.item())
        )
    return stats


def _accept_ecotone_patch(stats: dict[str, float], args: argparse.Namespace) -> bool:
    """Return whether one patch satisfies configured ecotone-prior criteria."""
    return (
        stats["ecotone_mask_valid_ratio"] >= float(args.min_valid_ratio)
        and float(args.min_ecotone_label_mean) <= stats["ecotone_label_mean"] <= float(args.max_ecotone_label_mean)
        and float(args.min_high_label_ratio) <= stats["high_label_ratio"] <= float(args.max_high_label_ratio)
    )


def _score_ecotone_candidate(stats: dict[str, float], args: argparse.Namespace) -> float:
    """Score a fallback candidate by closeness to the desired ecotone density."""
    target_mean = 0.5 * (float(args.min_ecotone_label_mean) + float(args.max_ecotone_label_mean))
    target_high = 0.5 * (float(args.min_high_label_ratio) + float(args.max_high_label_ratio))
    mean_error = abs(stats["ecotone_label_mean"] - target_mean) / max(target_mean, 1.0e-6)
    high_error = abs(stats["high_label_ratio"] - target_high) / max(target_high, 1.0e-6)
    valid_reward = stats["ecotone_mask_valid_ratio"]
    return float(valid_reward - 0.5 * mean_error - 0.5 * high_error)


def _sample_ecotone_training_batch(
    args: argparse.Namespace,
    grid: Any,
) -> tuple[list[dict[str, int]], dict[str, Tensor], dict[str, Any]]:
    """Sample one batch of windows using ecotone-prior density as the primary criterion."""
    windows: list[dict[str, int]] = []
    prior_samples: dict[str, list[Tensor]] = {key: [] for key in _ecotone_prior_paths(args)}
    accepted_count = 0
    fallback_count = 0
    per_patch_stats: list[dict[str, float]] = []
    max_tries = max(int(args.patch_filter_max_tries), 1)

    for _ in range(int(args.batch_size)):
        best: tuple[float, dict[str, int], dict[str, Tensor], dict[str, float]] | None = None
        random_valid: tuple[dict[str, int], dict[str, Tensor], dict[str, float]] | None = None
        selected: tuple[dict[str, int], dict[str, Tensor], dict[str, float], str] | None = None
        for _attempt in range(1, max_tries + 1):
            window = _random_grid_window(grid, int(args.patch_size))
            prior = _ecotone_prior_batch_for_windows(args, [window])
            stats = _ecotone_patch_stats_from_prior(prior, args)
            score = _score_ecotone_candidate(stats, args)
            if best is None or score > best[0]:
                best = (score, window, prior, stats)
            if random_valid is None and stats["ecotone_mask_valid_ratio"] >= float(args.min_valid_ratio):
                random_valid = (window, prior, stats)
            if _accept_ecotone_patch(stats, args):
                selected = (window, prior, stats, "ecotone")
                accepted_count += 1
                break
        if selected is None:
            if random_valid is not None:
                window, prior, stats = random_valid
            elif best is not None:
                _score, window, prior, stats = best
            else:
                raise RuntimeError("Ecotone patch sampler did not evaluate any candidate windows.")
            selected = (window, prior, stats, "fallback")
            fallback_count += 1

        window, prior, stats, _reason = selected
        windows.append(window)
        per_patch_stats.append(stats)
        for key in prior_samples:
            prior_samples[key].append(prior[key][0])

    if fallback_count:
        print(
            f"[{_timestamp()}] Warning: ecotone patch filter fell back for "
            f"{fallback_count}/{int(args.batch_size)} patches in this batch.",
            flush=True,
        )
    prior_batch = {key: torch.stack(values, dim=0) for key, values in prior_samples.items()}
    reason = "fallback" if fallback_count else "ecotone"
    diagnostics = {
        "sampler_accept_reason": reason,
        "sampler_ecotone_accept_count": float(accepted_count),
        "sampler_fallback_count": float(fallback_count),
        "ecotone_label_mean": float(sum(item["ecotone_label_mean"] for item in per_patch_stats) / len(per_patch_stats)),
        "high_label_ratio": float(sum(item["high_label_ratio"] for item in per_patch_stats) / len(per_patch_stats)),
        "ecotone_mask_valid_ratio": float(
            sum(item["ecotone_mask_valid_ratio"] for item in per_patch_stats) / len(per_patch_stats)
        ),
    }
    return windows, prior_batch, diagnostics


def _select_overfit_climate_batch(
    args: argparse.Namespace,
    years: Sequence[int],
) -> tuple[dict[str, Any], dict[str, dict[str, float]]]:
    """Select a fixed climate patch with the strongest available physics signal."""
    loader = build_climate_dataloader(
        city=args.city,
        root_dir=args.root_dir,
        batch_size=1,
        patch_size=args.climate_patch_size,
        num_workers=args.num_workers,
        shuffle=False,
        split="train",
        years=years,
        samples_per_epoch=max(int(args.patch_filter_max_tries), 1),
    )
    climate_stats = loader.dataset.normalization_stats
    best_batch: dict[str, Any] | None = None
    best_score = float("-inf")
    for batch in loader:
        target = physics_gradient_target(
            x_climate=batch["climate"],
            climate_stats=climate_stats,
        )
        score = float(target.max().item()) + float(batch["climate"].std().item())
        if score > best_score:
            best_score = score
            best_batch = batch
        if float(target.max().item()) > 1.0e-6:
            break
    if best_batch is None:
        raise RuntimeError("Could not sample an overfit climate batch.")
    return best_batch, climate_stats


def _move_inputs(
    veg_batch: dict[str, Any],
    climate_batch: dict[str, Any],
    landcover_batch: dict[str, Any],
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor]:
    """Move current model inputs to device and align batch dimensions."""
    vegetation = veg_batch["veg"].to(device)
    climate = _same_batch_size(climate_batch["climate"], vegetation.shape[0]).to(device)
    landcover = landcover_batch["landcover"].to(device)
    if landcover.shape[0] != vegetation.shape[0]:
        raise ValueError("Vegetation and landcover aligned batch sizes do not match.")
    return vegetation, climate, landcover


def _move_ecotone_priors(
    prior_batch: dict[str, Tensor] | None,
    device: torch.device,
) -> dict[str, Tensor]:
    """Move optional ecotone-prior tensors to device."""
    if not prior_batch:
        return {}
    return {key: value.to(device) for key, value in prior_batch.items()}


def _translate_prior_without_wrap(x: Tensor, dy: int, dx: int) -> Tensor:
    """Translate a prior tensor spatially while filling exposed pixels with zero."""
    if x.dim() < 2:
        raise ValueError("Prior tensors must have spatial dimensions.")
    height, width = x.shape[-2:]
    if abs(int(dy)) >= height or abs(int(dx)) >= width:
        return torch.zeros_like(x)
    output = torch.zeros_like(x)
    source_rows = slice(max(-int(dy), 0), min(height - int(dy), height))
    source_cols = slice(max(-int(dx), 0), min(width - int(dx), width))
    target_rows = slice(max(int(dy), 0), min(height + int(dy), height))
    target_cols = slice(max(int(dx), 0), min(width + int(dx), width))
    output[..., target_rows, target_cols] = x[..., source_rows, source_cols]
    return output


def _perturb_ecotone_priors(
    prior_batch: dict[str, Tensor] | None,
    args: argparse.Namespace,
) -> dict[str, Tensor]:
    """Apply configured training-only weak-label perturbations for robustness studies."""
    if not prior_batch:
        return {}
    perturbed = {key: value.clone() for key, value in prior_batch.items()}
    shift = max(int(getattr(args, "weak_label_shift_pixels", 0)), 0)
    dropout = float(getattr(args, "weak_label_mask_dropout", 0.0))
    if not 0.0 <= dropout < 1.0:
        raise ValueError("weak_label_mask_dropout must be in [0, 1).")

    if shift > 0:
        dy = random.randint(-shift, shift)
        dx = random.randint(-shift, shift)
        if dy == 0 and dx == 0:
            dx = shift
        for key in ("ecotone_label", "ecotone_mask", "ecotone_reliability"):
            if key in perturbed:
                perturbed[key] = _translate_prior_without_wrap(perturbed[key], dy=dy, dx=dx)
    if dropout > 0.0 and "ecotone_mask" in perturbed:
        keep = torch.rand_like(perturbed["ecotone_mask"].float()) >= dropout
        perturbed["ecotone_mask"] = perturbed["ecotone_mask"] * keep.to(
            dtype=perturbed["ecotone_mask"].dtype
        )
    return perturbed


def build_model(args: argparse.Namespace, device: torch.device) -> EcologicalBoundaryPipeline:
    """Build the boundary pipeline from resolved arguments/config."""
    return EcologicalBoundaryPipeline(
        embed_dim=int(args.embed_dim),
        d_model=int(args.d_model),
        vegetation_depth=int(args.vegetation_depth),
        climate_depth=int(args.climate_depth),
        num_heads=int(args.num_heads),
        use_climate=bool(args.use_climate),
        use_landcover=bool(args.use_landcover),
        fusion_mode=str(args.fusion_mode),
        use_physics_alignment=bool(args.use_physics_alignment),
        use_lagged_physics=bool(args.use_lagged_physics),
        use_hydrothermal_balance_descriptor=bool(args.use_hydrothermal_balance_descriptor),
        use_water_stress_descriptor=bool(args.use_water_stress_descriptor),
        use_cumulative_water_memory_descriptor=bool(args.use_cumulative_water_memory_descriptor),
        use_landcover_prior_fusion=bool(args.use_landcover_prior_fusion),
        process_gate_initial_bias=float(args.process_gate_initial_bias),
        process_descriptor_anchor_scale=float(args.process_descriptor_anchor_scale),
        process_max_residual_ratio=float(args.process_max_residual_ratio),
        lag_response_prior_strength=float(args.lag_response_prior_strength),
        lag_attention_temperature=float(args.lag_attention_temperature),
        landcover_context_kernel_size=int(args.landcover_context_kernel_size),
        landcover_max_gate=float(args.landcover_max_gate),
        landcover_max_residual_ratio=float(args.landcover_max_residual_ratio),
        landcover_uncertainty_floor=float(args.landcover_uncertainty_floor),
        landcover_uncertainty_power=float(args.landcover_uncertainty_power),
        landcover_detach_dynamic_context=bool(args.landcover_detach_dynamic_context),
    ).to(device)


def build_loss(args: argparse.Namespace, device: torch.device) -> EcologicalBoundaryLoss:
    """Build the boundary loss with configured weak-boundary preprocessing."""
    aux_landcover_weight = float(args.aux_landcover_weight)
    weak_landcover_weight = float(args.weak_landcover_weight)
    if abs(aux_landcover_weight) > 1.0e-12 or abs(weak_landcover_weight) > 1.0e-12:
        raise ValueError(
            "LC-derived losses are diagnostic-only and have been isolated from the trainable main path. Keep "
            "aux_landcover_weight=weak_landcover_weight=0 and run LC-only checks through "
            "diagnostics.landcover."
        )
    if not bool(getattr(args, "use_landcover", True)):
        aux_landcover_weight = 0.0
        weak_landcover_weight = 0.0
    return EcologicalBoundaryLoss(
        ecotone_belt_weight=float(args.ecotone_belt_weight),
        aux_landcover_weight=aux_landcover_weight,
        weak_landcover_weight=weak_landcover_weight,
        vegetation_gradient_weight=float(args.vegetation_gradient_weight),
        embedding_gradient_weight=float(args.embedding_gradient_weight),
        # M0--M3 isolate the model path under a fixed complete objective.
        # WS-* groups are the only paper-facing objective/sampling ablations.
        physics_gradient_weight=float(args.physics_gradient_weight),
        smoothness_weight=float(args.smoothness_weight),
        sparsity_weight=float(args.sparsity_weight),
        probability_mass_weight=float(args.probability_mass_weight),
        probability_mass_margin=float(args.probability_mass_margin),
        probability_mass_under_margin=float(args.probability_mass_under_margin),
        probability_mass_under_weight=float(args.probability_mass_under_weight),
        multiscale_consistency_weight=float(args.multiscale_consistency_weight),
        multiscale_consistency_scales=tuple(
            int(scale) for scale in args.multiscale_consistency_scales
        ),
        weak_consistency_weight=float(args.weak_consistency_weight),
        weak_consistency_month_dropout=float(args.weak_consistency_month_dropout),
        weak_boundary_dilation=int(args.weak_boundary_dilation),
        focal_gamma=float(args.focal_gamma),
        weak_pos_weight=args.weak_pos_weight,
        ecotone_loss_type=str(args.ecotone_loss_type),
        consistency_loss_type=str(args.consistency_loss_type),
        physics_broad_gradient_weight=float(args.physics_broad_gradient_weight),
        physics_heterogeneity_weight=float(args.physics_heterogeneity_weight),
        physics_local_kernel_size=int(args.physics_local_kernel_size),
        weak_boundary_ignore_ids=tuple(int(value) for value in args.weak_boundary_ignore_ids),
        weak_boundary_majority_kernel=int(args.weak_boundary_majority_kernel),
        weak_boundary_min_patch_pixels=int(args.weak_boundary_min_patch_pixels),
        weak_boundary_connectivity=int(args.weak_boundary_connectivity),
        weak_boundary_ignore_buffer=int(args.weak_boundary_ignore_buffer),
        weak_boundary_veg_gradient_quantile=float(args.weak_boundary_veg_gradient_quantile),
    ).to(device)


def _save_checkpoint(
    path: Path,
    model: EcologicalBoundaryPipeline,
    optimizer: torch.optim.Optimizer | None,
    epoch: int,
    global_step: int,
    args: argparse.Namespace,
    climate_stats: dict[str, dict[str, float]],
    best_lc_diagnostic_f1: float | None = None,
    best_selection_score: float | None = None,
    best_patch_selection_score: float | None = None,
    best_full_map_selection_score: float | None = None,
    best_full_map_lc_f1_score: float | None = None,
    best_full_map_lc_tolerant_f1_score: float | None = None,
    validation_metadata: dict[str, Any] | None = None,
) -> None:
    """Save modular state dicts and training metadata."""
    state: dict[str, Any] = {
        "created_at": created_at(),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "epoch": int(epoch),
        "global_step": int(global_step),
        "config": _resolved_config_snapshot(args),
        "climate_stats": climate_stats,
        "selection_protocol": CHECKPOINT_SELECTION_PROTOCOL,
        "selection_metric": "generalized_ecotone_clean_score",
    }
    if best_selection_score is not None:
        state["best_selection_score"] = float(best_selection_score)
    if best_patch_selection_score is not None:
        state["best_patch_selection_score"] = float(best_patch_selection_score)
    if best_full_map_selection_score is not None:
        state["best_full_map_selection_score"] = float(best_full_map_selection_score)
    lc_diagnostics: dict[str, float] = {}
    if best_lc_diagnostic_f1 is not None:
        lc_diagnostics["best_f1"] = float(best_lc_diagnostic_f1)
    if best_full_map_lc_f1_score is not None:
        lc_diagnostics["best_full_map_f1"] = float(best_full_map_lc_f1_score)
    if best_full_map_lc_tolerant_f1_score is not None:
        lc_diagnostics["best_full_map_tolerant_f1"] = float(
            best_full_map_lc_tolerant_f1_score
        )
    if lc_diagnostics:
        state["diagnostics"] = {"landcover": lc_diagnostics}
    if validation_metadata is not None:
        state["validation_metadata"] = _json_value(validation_metadata)
    for name in MODEL_COMPONENTS:
        state[name] = getattr(model, name).state_dict()
    torch.save(state, path)


def _torch_load(path: str | Path, map_location: torch.device) -> dict[str, Any]:
    """Load checkpoints across torch versions with explicit trust semantics."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _checkpoint_path_candidates(path: str | Path) -> list[Path]:
    """Return direct and repository-relative candidates for a moved checkpoint."""
    raw_path = str(path).strip()
    candidates = [Path(raw_path).expanduser()]
    portable_path = raw_path.replace("\\", "/")
    marker = "/artifacts/"
    marker_index = portable_path.rfind(marker)
    if marker_index >= 0:
        relative_parts = portable_path[marker_index + 1 :].split("/")
        for root in (Path.cwd(), Path(__file__).resolve().parent):
            candidates.append(root.joinpath(*relative_parts))

    unique: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        key = str(resolved)
        if key not in seen:
            seen.add(key)
            unique.append(resolved)
    return unique


def _resolve_checkpoint_path(path: str | Path) -> Path:
    """Resolve a checkpoint after copying an artifacts tree between machines."""
    candidates = _checkpoint_path_candidates(path)
    for index, candidate in enumerate(candidates):
        if candidate.is_file():
            if index > 0:
                print(
                    f"[{_timestamp()}] Relocated checkpoint path {path!s} -> {candidate}",
                    flush=True,
                )
            return candidate
    raise FileNotFoundError(
        "Checkpoint does not exist. Tried: "
        + ", ".join(str(candidate) for candidate in candidates)
    )


def _load_pipeline_state_compat(
    model: EcologicalBoundaryPipeline,
    state_dict: dict[str, Tensor],
) -> None:
    """Load current states while accepting only obsolete inactive-fusion keys."""
    incompatible = model.load_state_dict(state_dict, strict=False)
    allowed_obsolete_prefixes = ("veg_climate_fusion.", "concat_fusion.")
    unexpected = [
        key
        for key in incompatible.unexpected_keys
        if not key.startswith(allowed_obsolete_prefixes)
    ]
    if incompatible.missing_keys or unexpected:
        raise RuntimeError(
            "Checkpoint/model state mismatch: "
            f"missing={list(incompatible.missing_keys)}, unexpected={unexpected}."
        )
    if incompatible.unexpected_keys:
        print(
            f"[{_timestamp()}] Ignoring obsolete parameters from fusion modules that were never active in this forward path: "
            f"{list(incompatible.unexpected_keys)}"
        )


def _load_checkpoint(
    path: str | Path,
    model: EcologicalBoundaryPipeline,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, Any]:
    """Load modular or aggregate checkpoint state into the current model."""
    resolved_path = _resolve_checkpoint_path(path)
    checkpoint = _torch_load(resolved_path, map_location=device)
    if "model" in checkpoint:
        _load_pipeline_state_compat(model, checkpoint["model"])
    elif all(name in checkpoint for name in MODEL_COMPONENTS):
        for name in MODEL_COMPONENTS:
            getattr(model, name).load_state_dict(checkpoint[name])
    else:
        raise KeyError(f"Checkpoint {resolved_path} has no recognized model state.")
    if optimizer is not None and checkpoint.get("optimizer"):
        optimizer.load_state_dict(checkpoint["optimizer"])
    return checkpoint


def _best_score_from_log(path: Path, metric_name: str = "model_selection_score") -> float:
    """Return the best validation selection score already written to a JSONL log."""
    if not path.exists():
        return float("-inf")
    best = float("-inf")
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            value = row.get(metric_name)
            if value is not None:
                best = max(best, float(value))
    return best


def _resume_start_epoch(checkpoint: dict[str, Any], args: argparse.Namespace) -> int:
    """Resolve the next displayed epoch for a resumed training run."""
    checkpoint_epoch = int(checkpoint.get("epoch", 0) or 0)
    global_step = int(checkpoint.get("global_step", 0) or 0)
    steps_per_epoch = int(args.steps_per_epoch or 0)
    if steps_per_epoch > 0 and global_step > 0:
        completed_epochs = global_step // steps_per_epoch
        if global_step % steps_per_epoch == 0:
            return max(completed_epochs + 1, checkpoint_epoch + 1)
        return max(completed_epochs + 1, checkpoint_epoch)
    return max(checkpoint_epoch + 1, 1)


def _loss_forward(
    model: EcologicalBoundaryPipeline,
    loss_fn: EcologicalBoundaryLoss,
    vegetation: Tensor,
    climate: Tensor,
    climate_target: Tensor | None,
    landcover: Tensor,
    climate_stats: dict[str, dict[str, float]],
    ecotone_priors: dict[str, Tensor] | None = None,
    process_valid_mask: Tensor | None = None,
    climate_valid_mask: Tensor | None = None,
) -> tuple[dict[str, Tensor], Tensor, dict[str, Tensor]]:
    """Forward one weakly supervised student and an optional complete teacher."""
    teacher_probability: Tensor | None = None
    student_vegetation = vegetation
    student_climate = climate
    student_process_climate = climate_target if climate_target is not None else climate
    student_climate_valid_mask = climate_valid_mask
    if (
        model.training
        and float(loss_fn.weak_consistency_weight) != 0.0
        and float(loss_fn.weak_consistency_month_dropout) > 0.0
        and climate_target is not None
        and climate_valid_mask is not None
    ):
        # Use a deterministic complete-observation self-teacher.  Restoring
        # train mode before the student forward keeps optimization behavior
        # unchanged while avoiding dropout noise in the pseudo target.
        model.eval()
        try:
            with torch.no_grad():
                (
                    teacher_climate,
                    teacher_encoder_validity,
                    teacher_process_climate,
                    teacher_process_validity,
                ) = _co_registered_climate_inputs(
                    climate_target,
                    climate_valid_mask,
                    encoder_size=tuple(climate.shape[-2:]),
                )
                teacher_outputs = model(
                    veg=vegetation,
                    climate=teacher_climate,
                    landcover=landcover,
                    climate_stats=climate_stats,
                    climate_valid_mask=teacher_encoder_validity,
                    process_climate=teacher_process_climate,
                    process_climate_valid_mask=teacher_process_validity,
                )
                _model_outputs_finite(teacher_outputs)
                teacher_probability = torch.sigmoid(
                    teacher_outputs["boundary_logits"]
                ).detach()
                del teacher_outputs
        finally:
            model.train()
        (
            student_vegetation,
            student_climate,
            student_process_climate,
            student_climate_valid_mask,
        ) = _apply_observation_month_dropout(
            vegetation,
            climate,
            climate_target,
            climate_valid_mask,
            float(loss_fn.weak_consistency_month_dropout),
        )

    if student_climate_valid_mask is None:
        student_climate_valid_mask = torch.ones_like(student_process_climate)
    (
        student_climate,
        student_encoder_validity,
        student_process_climate,
        student_process_validity,
    ) = _co_registered_climate_inputs(
        student_process_climate,
        student_climate_valid_mask,
        encoder_size=tuple(climate.shape[-2:]),
    )

    outputs = model(
        veg=student_vegetation,
        climate=student_climate,
        landcover=landcover,
        climate_stats=climate_stats,
        climate_valid_mask=student_encoder_validity,
        process_climate=student_process_climate,
        process_climate_valid_mask=student_process_validity,
    )
    _model_outputs_finite(outputs)
    loss, diagnostics = loss_fn(
        boundary_logits=outputs["boundary_logits"],
        landcover=landcover,
        z_all=outputs["z_all"],
        veg_features=vegetation,
        x_climate=student_process_climate,
        x_climate_target=climate_target,
        climate_stats=climate_stats,
        valid_mask=process_valid_mask,
        ecotone_label=None if not ecotone_priors else ecotone_priors.get("ecotone_label"),
        ecotone_mask=None if not ecotone_priors else ecotone_priors.get("ecotone_mask"),
        ecotone_reliability=None if not ecotone_priors else ecotone_priors.get("ecotone_reliability"),
        landcover_transition_diagnostic=(
            None
            if not ecotone_priors
            else ecotone_priors.get("landcover_transition_diagnostic")
        ),
        teacher_probability=teacher_probability,
    )
    if process_valid_mask is not None:
        diagnostics["train_process_valid_ratio"] = process_valid_mask.float().mean().detach()
    if student_climate_valid_mask is not None:
        diagnostics["climate_attention_valid_ratio"] = (
            student_climate_valid_mask > 0.0
        ).float().mean().detach()
    _assert_loss_finite(loss)
    return outputs, loss, diagnostics


def _optimizer_step(
    model: EcologicalBoundaryPipeline,
    optimizer: torch.optim.Optimizer,
    loss: Tensor,
    grad_max_norm: float,
) -> float:
    """Backward, finite-check, clip, and step once."""
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    _assert_gradients_finite(model)
    grad_norm = clip_grad_norm_(model.parameters(), max_norm=float(grad_max_norm))
    if not math.isfinite(float(grad_norm)):
        raise FloatingPointError(f"Gradient norm is non-finite: {grad_norm}")
    optimizer.step()
    return float(grad_norm)


def _format_row(row: dict[str, Any]) -> str:
    """Format required loss/probability scalars for console output."""
    names = (
        "total_loss",
        "ecotone_belt_loss",
        "vegetation_gradient_loss",
        "embedding_gradient_loss",
        "physics_gradient_loss",
        "smoothness_loss",
        "sparsity_loss",
        "probability_mass_loss",
        "multiscale_consistency_loss",
        "weak_consistency_loss",
    )
    loss_text = " ".join(f"{name}={float(_json_value(row[name])):.6f}" for name in names)
    prob_text = (
        f"boundary_prob(mean/min/max)="
        f"{row['boundary_prob_mean']:.4f}/"
        f"{row['boundary_prob_min']:.4f}/"
        f"{row['boundary_prob_max']:.4f}"
    )
    extra_parts = []
    for key in (
        "physics_target_mean",
        "physics_target_max",
        "physics_target_nonzero_ratio",
        "physics_target_signal_ratio",
        "ecotone_label_mean",
        "high_label_ratio",
        "ecotone_mask_valid_ratio",
        "sampler_ecotone_accept_count",
        "sampler_fallback_count",
        "sampler_tile_relax_count",
        "sampler_tile_unique_count",
        "sampler_tile_entropy",
        "sampler_bucket_core_count",
        "sampler_bucket_soft_count",
        "sampler_bucket_bg_count",
        "sampler_bucket_uniform_count",
        "sampler_accept_reason",
    ):
        if key in row:
            value = _json_value(row[key])
            if isinstance(value, (int, float)):
                extra_parts.append(f"{key}={float(value):.4f}")
            else:
                extra_parts.append(f"{key}={value}")
    extra_text = " " + " ".join(extra_parts) if extra_parts else ""
    return f"[{_timestamp()}] step={row['step']} {loss_text} {prob_text}{extra_text}"


def _save_overfit_probability(path: Path, boundary_logits: Tensor) -> None:
    """Save first-patch boundary probability debug array."""
    probability = torch.sigmoid(boundary_logits.detach())[0, 0].cpu().numpy().astype("float32")
    np.save(path, probability)


def _select_overfit_window(args: argparse.Namespace) -> list[dict[str, int]]:
    """Select one reproducible informative landcover window if available."""
    random.seed(args.seed)
    loader = build_landcover_dataloader(
        city=args.city,
        root_dir=args.root_dir,
        batch_size=1,
        patch_size=args.patch_size,
        num_workers=args.num_workers,
        shuffle=False,
        split="train",
        samples_per_epoch=1,
        filter_train_patches=True,
        **_landcover_filter_kwargs(args),
    )
    batch = next(iter(loader))
    return [_window_from_patch_metadata(batch["metadata"]["patches"][0])]


def run_overfit(args: argparse.Namespace) -> None:
    """Overfit one fixed real batch for numerical and supervision debugging."""
    args.run_id = str(getattr(args, "run_id", "") or run_id())
    output_paths = _mkdirs(args.output_dir)
    _write_resolved_config(output_paths, args)
    device = _resolve_device(args.device)
    years = args.years or list(DEFAULT_TRAIN_YEARS)
    window = _select_overfit_window(args)
    vegetation_loader = build_vegetation_dataloader(
        city=args.city,
        root_dir=args.root_dir,
        batch_size=1,
        patch_size=args.patch_size,
        num_workers=args.num_workers,
        shuffle=False,
        split="test",
        years=years,
        windows=window,
    )
    veg_batch = next(iter(vegetation_loader))
    landcover_batch = _landcover_batch_for_windows(args, window)
    climate_loader = build_climate_dataloader(
        city=args.city,
        root_dir=args.root_dir,
        batch_size=1,
        patch_size=args.climate_patch_size,
        num_workers=args.num_workers,
        shuffle=False,
        split="train",
        years=years,
    )
    climate_stats = climate_loader.dataset.normalization_stats
    climate_batch = _climate_batch_for_vegetation_windows(
        args=args,
        windows=window,
        years=years,
        climate_stats=climate_stats,
        vegetation_grid=vegetation_loader.dataset.grid,
        dataset=climate_loader.dataset,
    )
    prior_batch = _ecotone_prior_batch_for_windows(args, window) if args.use_ecotone_prior else {}
    vegetation, climate, landcover = _move_inputs(veg_batch, climate_batch, landcover_batch, device)
    aligned_climate = climate_batch.get("aligned_climate")
    climate_target = (
        aligned_climate.to(device=device, dtype=torch.float32)
        if isinstance(aligned_climate, Tensor)
        else climate
    )
    training_prior_batch = _perturb_ecotone_priors(prior_batch, args)
    ecotone_priors = _move_ecotone_priors(training_prior_batch, device)
    aligned_climate_validity = climate_batch["aligned_valid_mask"].to(device=device)
    vegetation, climate, climate_target, aligned_climate_validity = _apply_observation_month_dropout(
        vegetation,
        climate,
        climate_target,
        aligned_climate_validity,
        float(getattr(args, "observation_month_dropout", 0.0)),
    )
    process_valid_mask, _, _ = _training_process_validity(
        vegetation,
        aligned_climate_validity,
    )
    model = build_model(args, device)
    loss_fn = build_loss(args, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    log_path = output_paths["logs"] / "train_log.jsonl"
    tb_logger = _make_tensorboard_logger(args)
    first_loss: float | None = None
    last_outputs: dict[str, Tensor] | None = None

    try:
        model.train()
        torch.autograd.set_detect_anomaly(bool(args.detect_anomaly))
        for step in range(1, int(args.steps) + 1):
            outputs, loss, diagnostics = _loss_forward(
                model,
                loss_fn,
                vegetation,
                climate,
                climate_target,
                landcover,
                climate_stats,
                ecotone_priors=ecotone_priors,
                process_valid_mask=process_valid_mask,
                climate_valid_mask=aligned_climate_validity,
            )
            _optimizer_step(model, optimizer, loss, args.grad_max_norm)
            row = _diagnostic_row(
                diagnostics=diagnostics,
                loss=loss,
                epoch=0,
                step=step,
                lr=optimizer.param_groups[0]["lr"],
                boundary_logits=outputs["boundary_logits"],
            )
            row.update(_landcover_batch_stats(landcover))
            row.update(_physics_target_stats(climate_target, climate_stats))
            _append_jsonl(log_path, row)
            last_outputs = outputs
            if first_loss is None:
                first_loss = float(loss.detach().cpu().item())
            if step % max(int(args.log_interval), 1) == 0 or step in {1, int(args.steps)}:
                print(_format_row(row))
                _save_overfit_probability(
                    output_paths["debug"] / f"overfit_boundary_prob_step_{step:04d}.npy",
                    outputs["boundary_logits"],
                )
            if step % max(int(args.vis_interval), 1) == 0 or step == int(args.steps):
                if tb_logger is not None and tb_logger.enabled:
                    tb_logger.log_scalars(step=step, metrics=row, prefix="overfit")
                _maybe_log_debug_visuals(
                    args=args,
                    tb_logger=tb_logger,
                    prefix="overfit",
                    step=step,
                    outputs=outputs,
                    landcover=landcover,
                    vegetation=vegetation,
                    climate=climate_target,
                    climate_stats=climate_stats,
                    image_name=f"overfit_step_{step:06d}.png",
                    overlay_name=f"overfit_patch_overlay_step_{step:06d}.png",
                    save_numpy=True,
                )
    finally:
        _export_training_plot_tables(output_paths, run_identifier=args.run_id)
        if tb_logger is not None:
            tb_logger.close()

    if last_outputs is None:
        raise RuntimeError("Overfit mode ran zero optimization steps.")
    final_loss = float(loss.detach().cpu().item())
    if first_loss is not None:
        print(f"[{_timestamp()}] overfit_loss_start={first_loss:.6f} overfit_loss_end={final_loss:.6f}")
    _save_checkpoint(
        output_paths["checkpoints"] / "overfit_last.pt",
        model=model,
        optimizer=optimizer,
        epoch=0,
        global_step=int(args.steps),
        args=args,
        climate_stats=climate_stats,
    )


def _build_training_loaders(args: argparse.Namespace):
    """Build training random vegetation/climate loaders and climate stats."""
    samples_per_epoch = _dataset_samples_for_optimizer_steps(args)
    vegetation_loader = build_vegetation_dataloader(
        city=args.city,
        root_dir=args.root_dir,
        batch_size=args.batch_size,
        patch_size=args.patch_size,
        num_workers=args.num_workers,
        shuffle=False,
        split="train",
        years=args.train_years,
        samples_per_epoch=samples_per_epoch,
    )
    climate_loader = build_climate_dataloader(
        city=args.city,
        root_dir=args.root_dir,
        batch_size=args.batch_size,
        patch_size=args.climate_patch_size,
        num_workers=args.num_workers,
        shuffle=False,
        split="train",
        years=args.train_years,
        samples_per_epoch=samples_per_epoch,
    )
    return vegetation_loader, climate_loader, climate_loader.dataset.normalization_stats


def _build_eval_loaders(
    args: argparse.Namespace,
    years: Sequence[int],
    climate_stats: dict[str, dict[str, float]],
):
    """Build deterministic vegetation/landcover sliding windows and climate patches."""
    probe_loader = build_vegetation_dataloader(
        city=args.city,
        root_dir=args.root_dir,
        batch_size=1,
        patch_size=args.patch_size,
        num_workers=args.num_workers,
        shuffle=False,
        split="test",
        years=years,
    )
    grid = probe_loader.dataset.grid
    stride = int(args.stride or max(args.patch_size // 2, 1))
    eval_batch_size = _eval_batch_size(args)
    windows = generate_sliding_windows(
        height=grid.height,
        width=grid.width,
        patch_size=args.patch_size,
        stride=stride,
    )
    vegetation_loader = build_vegetation_dataloader(
        city=args.city,
        root_dir=args.root_dir,
        batch_size=eval_batch_size,
        patch_size=args.patch_size,
        num_workers=args.num_workers,
        shuffle=False,
        split="test",
        years=years,
        windows=windows,
    )
    landcover_loader = build_landcover_dataloader(
        city=args.city,
        root_dir=args.root_dir,
        batch_size=eval_batch_size,
        patch_size=args.patch_size,
        num_workers=args.num_workers,
        shuffle=False,
        split="test",
        windows=windows,
    )
    climate_loader = build_climate_dataloader(
        city=args.city,
        root_dir=args.root_dir,
        batch_size=eval_batch_size,
        patch_size=args.climate_patch_size,
        num_workers=args.num_workers,
        shuffle=False,
        split="test",
        years=years,
        normalization_stats=climate_stats,
    )
    return vegetation_loader, landcover_loader, climate_loader, windows, grid


def _as_metric_map(x: Tensor, name: str) -> Tensor:
    """Return metric maps as finite [B, 1, H, W] float tensors."""
    if x.dim() == 2:
        x = x.unsqueeze(0).unsqueeze(0)
    elif x.dim() == 3:
        x = x.unsqueeze(1)
    if x.dim() != 4 or x.shape[1] != 1:
        raise ValueError(f"{name} must have shape [H, W], [B, H, W], or [B, 1, H, W].")
    return torch.nan_to_num(x.float(), nan=0.0, posinf=1.0e4, neginf=-1.0e4)


def _normalize_metric_map_01(x: Tensor, eps: float = 1.0e-6) -> Tensor:
    """Normalize each metric map sample to [0, 1]."""
    x = _as_metric_map(x, "x")
    flat = x.flatten(start_dim=1)
    min_value = flat.min(dim=1).values.view(-1, 1, 1, 1)
    max_value = flat.max(dim=1).values.view(-1, 1, 1, 1)
    return ((x - min_value) / (max_value - min_value).clamp_min(eps)).clamp(0.0, 1.0)


def _clean_coupling_target(veg_gradient: Tensor, climate_gradient: Tensor) -> Tensor:
    """Build the LC-boundary-independent vegetation-climate coupling reference map."""
    veg_map = _as_metric_map(veg_gradient, "veg_gradient").clamp(0.0, 1.0)
    climate_map = _as_metric_map(climate_gradient, "climate_gradient").clamp(0.0, 1.0)
    if tuple(climate_map.shape[-2:]) != tuple(veg_map.shape[-2:]):
        climate_map = F.interpolate(climate_map, size=veg_map.shape[-2:], mode="bilinear", align_corners=False)
    coupling = torch.sqrt((veg_map * climate_map).clamp_min(0.0))
    return _normalize_metric_map_01(coupling)


def _build_clean_metric_targets(
    vegetation: Tensor,
    climate: Tensor,
    climate_stats: dict[str, dict[str, float]] | None,
    args: argparse.Namespace,
    normalize: bool = True,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return LC-boundary-independent vegetation, climate, and coupling targets."""
    vegetation_cpu = vegetation.detach().cpu()
    climate_cpu = climate.detach().cpu()
    veg_gradient_target = ecological_gradient_target(
        veg_features=vegetation_cpu,
        normalize=bool(normalize),
    ).cpu()
    climate_gradient_target = physics_gradient_target(
        x_climate=climate_cpu,
        climate_stats=climate_stats,
        broad_gradient_weight=float(getattr(args, "physics_broad_gradient_weight", CONFIG_DEFAULTS["physics_broad_gradient_weight"])),
        heterogeneity_weight=float(getattr(args, "physics_heterogeneity_weight", CONFIG_DEFAULTS["physics_heterogeneity_weight"])),
        local_kernel_size=int(getattr(args, "physics_local_kernel_size", CONFIG_DEFAULTS["physics_local_kernel_size"])),
        normalize=bool(normalize),
    ).cpu()
    if tuple(climate_gradient_target.shape[-2:]) != tuple(veg_gradient_target.shape[-2:]):
        climate_gradient_target = F.interpolate(
            climate_gradient_target,
            size=veg_gradient_target.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
    coupling_target = lagged_response_transition_torch(
        vegetation=vegetation_cpu,
        aligned_standardized_climate=climate_cpu,
        lags=(0, 1, 2, 3),
        local_kernel_size=int(getattr(args, "physics_local_kernel_size", CONFIG_DEFAULTS["physics_local_kernel_size"])),
        normalize=bool(normalize),
    ).cpu()
    return veg_gradient_target, climate_gradient_target, coupling_target


def _robust_normalize_full_map_reference(
    target: Tensor,
    valid_mask: Tensor,
    lower_quantile: float = 0.02,
    upper_quantile: float = 0.98,
    eps: float = 1.0e-6,
) -> Tensor:
    """Normalize one merged process proxy with shared full-map P2--P98 limits."""
    target = torch.nan_to_num(target.float(), nan=0.0, posinf=1.0e4, neginf=0.0)
    valid = valid_mask.bool()
    if target.shape != valid.shape:
        raise ValueError("Full-map proxy target and valid mask must share one shape.")
    values = target[valid]
    output = torch.zeros_like(target)
    if values.numel() == 0:
        return output
    low = torch.quantile(values, float(lower_quantile))
    high = torch.quantile(values, float(upper_quantile))
    scale = high - low
    if float(scale.detach().cpu().item()) <= float(eps):
        return output
    output[valid] = ((target[valid] - low) / scale).clamp(0.0, 1.0)
    return output


def _build_clean_evaluation_patch(
    *,
    vegetation: Tensor,
    climate: Tensor,
    aligned_climate_validity: Tensor,
    landcover: Tensor,
    climate_stats: dict[str, dict[str, float]] | None,
    args: argparse.Namespace,
) -> dict[str, Tensor]:
    """Build the one model-independent clean-evaluation patch contract.

    Every proposed, deep-baseline, and classical-baseline evaluator must use
    this helper.  References deliberately remain unnormalised at patch level;
    they are merged first and receive one shared full-map robust
    normalisation.  Land cover is used only for the predeclared non-built task
    domain and never contributes positive transition evidence.
    """
    clean_valid_mask = _clean_valid_mask(
        vegetation.detach().cpu(),
        aligned_climate_validity,
        landcover=landcover.detach().cpu(),
        min_vegetation_original_fraction=float(
            getattr(
                args,
                "clean_vegetation_min_original_fraction",
                CLEAN_VEGETATION_MIN_ORIGINAL_FRACTION,
            )
        ),
    )
    (
        vegetation_gradient_target,
        climate_gradient_target,
        coupling_target,
    ) = _build_clean_metric_targets(
        vegetation=vegetation,
        climate=climate,
        climate_stats=climate_stats,
        args=args,
        normalize=False,
    )
    return {
        "clean_valid_mask": clean_valid_mask,
        "veg_gradient_target": vegetation_gradient_target,
        "climate_gradient_target": climate_gradient_target,
        "veg_climate_coupling_target": coupling_target,
    }


def _normalize_clean_full_map_references(
    *,
    clean_valid_mask: Tensor,
    vegetation_gradient_target: Tensor,
    climate_gradient_target: Tensor,
    coupling_target: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Apply the shared post-merge P2--P98 clean-reference normalisation."""
    valid = clean_valid_mask > 0.5
    return (
        _robust_normalize_full_map_reference(vegetation_gradient_target, valid),
        _robust_normalize_full_map_reference(climate_gradient_target, valid),
        _robust_normalize_full_map_reference(coupling_target, valid),
    )


def _unit_interval_positive(value: float) -> float:
    """Clamp a positive metric contribution to [0, 1]."""
    return float(max(min(float(value), 1.0), 0.0))


def _metrics_from_merged_maps(
    boundary_prob: Tensor,
    weak_boundary: Tensor,
    clean_valid_mask: Tensor,
    ecological_target: Tensor,
    lc_diagnostic_mask: Tensor | None = None,
    veg_gradient_target: Tensor | None = None,
    climate_gradient_target: Tensor | None = None,
    veg_climate_coupling_target: Tensor | None = None,
    ecotone_label: Tensor | None = None,
    ecotone_mask: Tensor | None = None,
    landcover_transition_diagnostic: Tensor | None = None,
    threshold: float = 0.5,
    tolerance: int = 1,
    topk_percent: float = 10.0,
    small_component_pixels: int = 9,
    spatial_connectivity: int = 8,
) -> dict[str, float]:
    """Compute clean metrics and explicitly separated LC diagnostics."""
    weak_valid_mask = clean_valid_mask if lc_diagnostic_mask is None else lc_diagnostic_mask
    metrics = evaluate_landcover_boundary_diagnostics(
        boundary_prob=boundary_prob,
        target=weak_boundary,
        valid_mask=weak_valid_mask,
        threshold=threshold,
        tolerance=tolerance,
    )
    metrics.update(
        {
            "ecological_pearson": pearson_corr_map(
                boundary_prob,
                ecological_target,
                valid_mask=clean_valid_mask,
            ),
            "ecological_spearman": spearman_corr_map(
                boundary_prob,
                ecological_target,
                valid_mask=clean_valid_mask,
            ),
            "topk_overlap": topk_overlap(
                boundary_prob,
                ecological_target,
                valid_mask=clean_valid_mask,
                k_percent=topk_percent,
            ),
            "boundary_contrast": boundary_contrast(
                boundary_prob,
                ecological_target,
                valid_mask=clean_valid_mask,
                threshold=threshold,
            ),
            "soft_boundary_contrast": soft_boundary_contrast(
                boundary_prob,
                ecological_target,
                valid_mask=clean_valid_mask,
            ),
        }
    )
    if veg_gradient_target is None:
        veg_gradient_target = ecological_target
    if veg_gradient_target is not None:
        metrics.update(
            {
                "veg_gradient_spearman": spearman_corr_map(
                    boundary_prob,
                    veg_gradient_target,
                    valid_mask=clean_valid_mask,
                ),
                "veg_gradient_topk_overlap": topk_overlap(
                    boundary_prob,
                    veg_gradient_target,
                    valid_mask=clean_valid_mask,
                    k_percent=topk_percent,
                ),
                "veg_gradient_decile_monotonicity": probability_decile_monotonicity(
                    boundary_prob,
                    veg_gradient_target,
                    valid_mask=clean_valid_mask,
                ),
                "veg_gradient_boundary_contrast": boundary_contrast(
                    boundary_prob,
                    veg_gradient_target,
                    valid_mask=clean_valid_mask,
                    threshold=threshold,
                ),
                "veg_gradient_soft_boundary_contrast": soft_boundary_contrast(
                    boundary_prob,
                    veg_gradient_target,
                    valid_mask=clean_valid_mask,
                ),
                "veg_gradient_standardized_soft_contrast": standardized_soft_boundary_contrast(
                    boundary_prob,
                    veg_gradient_target,
                    valid_mask=clean_valid_mask,
                ),
            }
        )
    if climate_gradient_target is not None:
        metrics.update(
            {
                "climate_gradient_spearman": spearman_corr_map(
                    boundary_prob,
                    climate_gradient_target,
                    valid_mask=clean_valid_mask,
                ),
                "climate_gradient_topk_overlap": topk_overlap(
                    boundary_prob,
                    climate_gradient_target,
                    valid_mask=clean_valid_mask,
                    k_percent=topk_percent,
                ),
                "climate_gradient_decile_monotonicity": probability_decile_monotonicity(
                    boundary_prob,
                    climate_gradient_target,
                    valid_mask=clean_valid_mask,
                ),
                "climate_gradient_boundary_contrast": boundary_contrast(
                    boundary_prob,
                    climate_gradient_target,
                    valid_mask=clean_valid_mask,
                    threshold=threshold,
                ),
                "climate_gradient_soft_boundary_contrast": soft_boundary_contrast(
                    boundary_prob,
                    climate_gradient_target,
                    valid_mask=clean_valid_mask,
                ),
                "climate_gradient_standardized_soft_contrast": standardized_soft_boundary_contrast(
                    boundary_prob,
                    climate_gradient_target,
                    valid_mask=clean_valid_mask,
                ),
            }
        )
    if veg_climate_coupling_target is None and veg_gradient_target is not None and climate_gradient_target is not None:
        veg_climate_coupling_target = _clean_coupling_target(veg_gradient_target, climate_gradient_target)
    if veg_climate_coupling_target is not None:
        metrics.update(
            {
                "veg_climate_coupling_spearman": spearman_corr_map(
                    boundary_prob,
                    veg_climate_coupling_target,
                    valid_mask=clean_valid_mask,
                ),
                "veg_climate_coupling_topk_overlap": topk_overlap(
                    boundary_prob,
                    veg_climate_coupling_target,
                    valid_mask=clean_valid_mask,
                    k_percent=topk_percent,
                ),
                "veg_climate_coupling_decile_monotonicity": probability_decile_monotonicity(
                    boundary_prob,
                    veg_climate_coupling_target,
                    valid_mask=clean_valid_mask,
                ),
                "veg_climate_coupling_boundary_contrast": boundary_contrast(
                    boundary_prob,
                    veg_climate_coupling_target,
                    valid_mask=clean_valid_mask,
                    threshold=threshold,
                ),
                "veg_climate_coupling_soft_boundary_contrast": soft_boundary_contrast(
                    boundary_prob,
                    veg_climate_coupling_target,
                    valid_mask=clean_valid_mask,
                ),
                "veg_climate_coupling_standardized_soft_contrast": standardized_soft_boundary_contrast(
                    boundary_prob,
                    veg_climate_coupling_target,
                    valid_mask=clean_valid_mask,
                ),
            }
        )
    clean_proxy_sources = [
        target
        for target in (
            veg_gradient_target,
            climate_gradient_target,
            veg_climate_coupling_target,
        )
        if target is not None
    ]
    if clean_proxy_sources:
        clean_probability_target = torch.stack(clean_proxy_sources, dim=0).mean(dim=0)
        probability_metrics = probability_quality_metrics(
            probability=boundary_prob,
            ecological_target=clean_probability_target,
            valid_mask=clean_valid_mask,
        )
        metrics.update(
            {
                f"clean_proxy_{name}": float(value)
                for name, value in probability_metrics.items()
            }
        )
    metrics.update(
        boundary_spatial_quality_metrics(
            boundary_prob=boundary_prob,
            valid_mask=clean_valid_mask,
            threshold=threshold,
            small_component_pixels=small_component_pixels,
            connectivity=spatial_connectivity,
        )
    )
    metrics.update(
        multiscale_boundary_spatial_quality_metrics(
            boundary_prob=boundary_prob,
            valid_mask=clean_valid_mask,
            small_component_pixels=small_component_pixels,
            connectivity=spatial_connectivity,
        )
    )
    if ecotone_label is not None:
        ecotone_valid = ecotone_mask if ecotone_mask is not None else clean_valid_mask
        metrics.update(
            {
                "ecotone_soft_iou": ecotone_soft_iou(
                    boundary_prob,
                    ecotone_label,
                    ecotone_mask=ecotone_valid,
                    threshold=threshold,
                ),
                "ecotone_center_recall": ecotone_center_recall(
                    boundary_prob,
                    ecotone_label,
                    ecotone_mask=ecotone_valid,
                    threshold=threshold,
                ),
                "stable_region_false_positive_rate": stable_region_false_positive_rate(
                    boundary_prob,
                    ecotone_label,
                    ecotone_mask=ecotone_valid,
                    threshold=threshold,
                ),
                "predicted_belt_ratio": predicted_belt_ratio(
                    boundary_prob,
                    threshold=threshold,
                    valid_mask=ecotone_valid,
                ),
                "mean_belt_width": mean_belt_width(boundary_prob, threshold=threshold),
            }
        )
        metrics.update(
            belt_component_metrics(
                boundary_prob,
                threshold=threshold,
                connectivity=spatial_connectivity,
            )
        )
    return metrics


def _range_plateau_score(value: float, lower: float, upper: float) -> float:
    """Score one positive value against a plausible interval without a point target."""
    value = max(float(value), 0.0)
    lower = max(float(lower), 1.0e-6)
    upper = max(float(upper), lower)
    if lower <= value <= upper:
        return 1.0
    if value < lower:
        return _unit_interval_positive(value / lower)
    return _unit_interval_positive(upper / max(value, 1.0e-6))


def _upper_limit_score(value: float, upper: float) -> float:
    """Apply no reward below a plausibility ceiling and decay smoothly above it."""
    value = max(float(value), 0.0)
    upper = max(float(upper), 1.0e-6)
    if value <= upper:
        return 1.0
    return _unit_interval_positive(upper / value)


def _morphology_quality(metrics: dict[str, float], args: argparse.Namespace) -> float:
    """Attach threshold-composite process-clean morphology scores.

    The fixed-threshold area-ratio score gates the remaining morphology terms.
    Consequently an empty or extremely sparse map cannot obtain a high score
    merely because it contains no small components and has zero band width.
    """
    minimum_ratio = float(args.selection_min_boundary_ratio)
    maximum_ratio = float(args.selection_max_boundary_ratio)
    if not 0.0 < minimum_ratio <= maximum_ratio < 1.0:
        raise ValueError(
            "selection_min_boundary_ratio and selection_max_boundary_ratio "
            "must define an interval inside (0, 1)."
        )
    if not 0.0 <= float(args.selection_max_small_component_ratio) <= 1.0:
        raise ValueError("selection_max_small_component_ratio must lie in [0, 1].")
    if float(args.selection_max_mean_boundary_width) <= 0.0:
        raise ValueError("selection_max_mean_boundary_width must be positive.")
    minimum_component_pixels = float(args.selection_min_mean_component_pixels)
    if minimum_component_pixels <= 0.0:
        raise ValueError("selection_min_mean_component_pixels must be positive.")
    if float(args.selection_max_overlap_disagreement) <= 0.0:
        raise ValueError("selection_max_overlap_disagreement must be positive.")
    ratio_score = _range_plateau_score(
        float(metrics.get("predicted_boundary_ratio", 0.0)),
        minimum_ratio,
        maximum_ratio,
    )
    fixed_small = float(metrics.get("small_component_ratio", 1.0))
    multiscale_small = float(
        metrics.get("multiscale_small_component_ratio_mean", fixed_small)
    )
    small_score = _upper_limit_score(
        0.5 * (fixed_small + multiscale_small),
        float(args.selection_max_small_component_ratio),
    )
    fixed_width = float(metrics.get("mean_boundary_width", 0.0))
    multiscale_width = float(
        metrics.get("multiscale_mean_boundary_width", fixed_width)
    )
    width_score = _upper_limit_score(
        0.5 * (fixed_width + multiscale_width),
        float(args.selection_max_mean_boundary_width),
    )
    shape_components = [small_score, width_score]
    valid_pixel_count = float(metrics.get("clean_proxy_valid_pixel_count", 0.0))
    component_count = float(metrics.get("connected_components", 0.0))
    predicted_pixels = (
        float(metrics.get("predicted_boundary_ratio", 0.0))
        * max(valid_pixel_count, 0.0)
    )
    if valid_pixel_count > 0.0 and component_count > 0.0:
        mean_component_pixels = predicted_pixels / component_count
        component_size_score = _unit_interval_positive(
            mean_component_pixels / minimum_component_pixels
        )
        metrics["morphology_mean_component_pixels"] = float(mean_component_pixels)
        metrics["morphology_component_size_score"] = component_size_score
        shape_components.append(component_size_score)
    if "crop_overlap_disagreement_mean" in metrics:
        seam_score = _unit_interval_positive(
            1.0
            - float(metrics["crop_overlap_disagreement_mean"])
            / max(float(args.selection_max_overlap_disagreement), 1.0e-6)
        )
        metrics["morphology_seam_score"] = seam_score
        shape_components.append(seam_score)
    metrics["clean_score_version"] = CLEAN_SCORE_VERSION
    metrics["morphology_ratio_score"] = ratio_score
    metrics["morphology_fragmentation_score"] = small_score
    metrics["morphology_width_score"] = width_score
    metrics["morphology_shape_score"] = float(
        sum(shape_components) / len(shape_components)
    )
    metrics["morphology_quality_score"] = float(
        ratio_score * metrics["morphology_shape_score"]
    )
    return metrics["morphology_quality_score"]


def _spatial_penalty(metrics: dict[str, float], args: argparse.Namespace) -> float:
    """Return one minus the process-clean multi-threshold morphology quality."""
    return float(1.0 - _morphology_quality(metrics, args))


def _balanced_source_score(values: Sequence[float], minimum_weight: float) -> float:
    """Aggregate three process sources while preventing one weak source being hidden."""
    if not values:
        return 0.0
    bounded = [_unit_interval_positive(value) for value in values]
    minimum_weight = _unit_interval_positive(minimum_weight)
    return float(
        (1.0 - minimum_weight) * (sum(bounded) / len(bounded))
        + minimum_weight * min(bounded)
    )


def _add_clean_score_metrics(
    metrics: dict[str, float],
    args: argparse.Namespace,
) -> dict[str, float]:
    """Attach the process-clean score inside the predefined non-built domain."""
    contrast_raw = float(
        metrics.get(
            "veg_climate_coupling_boundary_contrast",
            metrics.get("boundary_contrast", 0.0),
        )
    )
    metrics["boundary_contrast_norm"] = _unit_interval_positive(contrast_raw)
    soft_contrast_raw = float(
        metrics.get(
            "veg_climate_coupling_soft_boundary_contrast",
            metrics.get("soft_boundary_contrast", 0.0),
        )
    )
    metrics["soft_boundary_contrast_norm"] = _unit_interval_positive(soft_contrast_raw)
    rank_values = [
        max(float(metrics.get(name, 0.0)), 0.0)
        for name in (
            "veg_gradient_spearman",
            "climate_gradient_spearman",
            "veg_climate_coupling_spearman",
        )
    ]
    topk_values = [
        float(metrics.get(name, 0.0))
        for name in (
            "veg_gradient_topk_overlap",
            "climate_gradient_topk_overlap",
            "veg_climate_coupling_topk_overlap",
        )
    ]
    monotonicity_values = [
        float(metrics.get(name, 0.0))
        for name in (
            "veg_gradient_decile_monotonicity",
            "climate_gradient_decile_monotonicity",
            "veg_climate_coupling_decile_monotonicity",
        )
    ]
    source_min_weight = float(args.selection_source_min_weight)
    if not 0.0 <= source_min_weight <= 1.0:
        raise ValueError("selection_source_min_weight must lie in [0, 1].")
    metrics["process_rank_score"] = _balanced_source_score(rank_values, source_min_weight)
    chance_overlap = _unit_interval_positive(float(args.topk_percent) / 100.0)
    topk_corrected_values = [
        _unit_interval_positive((value - chance_overlap) / max(1.0 - chance_overlap, 1.0e-6))
        for value in topk_values
    ]
    metrics["process_topk_chance_level"] = chance_overlap
    metrics["process_topk_score"] = _balanced_source_score(
        topk_corrected_values,
        source_min_weight,
    )
    metrics["process_monotonicity_score"] = _balanced_source_score(
        monotonicity_values,
        source_min_weight,
    )
    contrast_values = [
        float(metrics.get(name, 0.0))
        for name in (
            "veg_gradient_standardized_soft_contrast",
            "climate_gradient_standardized_soft_contrast",
            "veg_climate_coupling_standardized_soft_contrast",
        )
    ]
    metrics["process_contrast_score"] = _balanced_source_score(
        contrast_values,
        source_min_weight,
    )
    probability_quality = _unit_interval_positive(
        float(metrics.get("clean_proxy_probability_quality_score", 0.0))
    )
    mass_alignment = _unit_interval_positive(
        float(metrics.get("clean_proxy_probability_mass_alignment", 0.0))
    )
    probability_skill_weight = float(args.selection_probability_skill_weight)
    if not 0.0 <= probability_skill_weight <= 1.0:
        raise ValueError("selection_probability_skill_weight must lie in [0, 1].")
    metrics["clean_probability_score"] = (
        probability_skill_weight * probability_quality
        + (1.0 - probability_skill_weight) * mass_alignment
    )
    morphology_quality = _morphology_quality(metrics, args)
    weights = {
        "process_rank_score": float(args.selection_rank_weight),
        "process_topk_score": float(args.selection_topk_weight),
        "process_monotonicity_score": float(args.selection_monotonicity_weight),
        "process_contrast_score": float(args.selection_contrast_weight),
        "clean_probability_score": float(args.selection_probability_weight),
        "morphology_quality_score": float(args.selection_morphology_weight),
    }
    if any(value < 0.0 for value in weights.values()):
        raise ValueError("Clean-score weights must be non-negative.")
    weight_sum = sum(weights.values())
    if not math.isclose(weight_sum, 1.0, rel_tol=0.0, abs_tol=1.0e-6):
        raise ValueError(f"Clean-score weights must sum to 1.0, got {weight_sum:.8f}.")
    clean_score = (
        weights["process_rank_score"] * metrics["process_rank_score"]
        + weights["process_topk_score"] * metrics["process_topk_score"]
        + weights["process_monotonicity_score"] * metrics["process_monotonicity_score"]
        + weights["process_contrast_score"] * metrics["process_contrast_score"]
        + weights["clean_probability_score"] * metrics["clean_probability_score"]
        + weights["morphology_quality_score"] * morphology_quality
    )
    metrics["clean_score_weight_sum"] = float(weight_sum)
    metrics["generalized_ecotone_clean_score"] = float(clean_score)
    metrics["clean_score"] = float(clean_score)
    return metrics


def _model_selection_score(metrics: dict[str, float], args: argparse.Namespace) -> float:
    """Return the LC-boundary-independent checkpoint/threshold selection score."""
    primary = str(args.model_selection_primary_metric).strip().lower()
    if primary not in {"clean_score", "generalized_ecotone_clean_score"}:
        raise ValueError(
            "Checkpoint and threshold selection must use the process-clean "
            "generalized_ecotone_clean_score; LC/weak-prior composite selection is diagnostic-only. "
            f"Configured primary metric: {primary!r}."
        )
    key = (
        "generalized_ecotone_clean_score"
        if primary == "generalized_ecotone_clean_score"
        else "clean_score"
    )
    if key not in metrics:
        raise KeyError(f"Configured model-selection metric {key!r} is not available.")
    return float(metrics[key])


def _add_model_selection_metrics(metrics: dict[str, float], args: argparse.Namespace) -> dict[str, float]:
    """Attach model-selection diagnostics to metric dictionary."""
    metrics["spatial_penalty"] = _spatial_penalty(metrics, args)
    _add_clean_score_metrics(metrics, args)
    metrics["model_selection_score"] = _model_selection_score(metrics, args)
    metrics["display_threshold_score"] = float(
        0.5 * metrics["boundary_contrast_norm"]
        + 0.5 * (1.0 - metrics["spatial_penalty"])
    )
    return metrics


def evaluate_sliding_windows(
    model: EcologicalBoundaryPipeline,
    args: argparse.Namespace,
    years: Sequence[int],
    climate_stats: dict[str, dict[str, float]],
    device: torch.device,
    reference_cache: dict[str, Any] | None = None,
) -> tuple[dict[str, float], Tensor, Any, dict[str, Tensor] | None, dict[str, Tensor]]:
    """Run deterministic validation/inference with streaming full-map merging.

    Model-independent, LC-boundary-free proxy maps may be cached across
    repeated full-map evaluations. Model outputs and overlap diagnostics are
    always recomputed.
    """
    # Threshold sweeps can spend more than an hour on inference before the
    # process prior is otherwise read for full-map auxiliary metrics. Resolve
    # every required artifact up front so stale/incomplete prior versions fail
    # before loaders, model inference, and streaming-map allocation begin.
    if bool(getattr(args, "use_ecotone_prior", False)):
        _ecotone_prior_paths(args)
    vegetation_loader, landcover_loader, climate_loader, windows, grid = _build_eval_loaders(
        args=args,
        years=years,
        climate_stats=climate_stats,
    )
    output_shape = (int(grid.height), int(grid.width))
    static_reference_names = (
        "weak_boundary",
        "clean_valid_mask",
        "lc_diagnostic_mask",
        "ecological_reference_target",
        "climate_gradient_target",
        "veg_climate_coupling_target",
        "NDVI_mean",
        "EVI_mean",
    )
    reference_signature = (
        str(args.city),
        tuple(int(year) for year in years),
        output_shape,
        hashlib.sha256(
            json.dumps(vars(args), sort_keys=True, default=str).encode("utf-8")
        ).hexdigest(),
    )
    reference_cache_hit = bool(
        reference_cache is not None
        and reference_cache.get("_signature") == reference_signature
        and all(name in reference_cache for name in static_reference_names)
    )
    merger = StreamingMultiMapMerger(
        output_shape=output_shape,
        merge_mode=str(args.merge_mode),
        merge_sigma_scale=float(args.merge_sigma_scale),
        seam_key="boundary_probability",
    )
    debug_sample: dict[str, Tensor] | None = None
    climate_dataset = climate_loader.dataset
    total_windows = len(windows)
    total_batches = len(vegetation_loader)
    progress_interval = max(int(args.progress_interval), 1)
    processed_windows = 0
    start_time = time.time()
    print(
        f"[{_timestamp()}]"
        "Sliding-window validation started:",
        f"windows={total_windows}",
        f"batches={total_batches}",
        f"patch_size={args.patch_size}",
        f"stride={args.stride or max(args.patch_size // 2, 1)}",
        f"batch_size={_eval_batch_size(args)}",
        flush=True,
    )
    print(
        f"[{_timestamp()}]"
        f"Sliding-window merge mode: {args.merge_mode} "
        f"(sigma_scale={float(args.merge_sigma_scale):.3f})",
        flush=True,
    )
    print(
        f"[{_timestamp()}] Full-map static reference cache: "
        f"{'hit' if reference_cache_hit else 'miss'}",
        flush=True,
    )
    model.eval()
    dropout_generator = _evaluation_dropout_generator(args, device, stream=1000)
    with torch.inference_mode():
        try:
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
                vegetation, climate, landcover = _move_inputs(
                    veg_batch,
                    climate_batch,
                    landcover_batch,
                    device,
                )
                reference_vegetation = vegetation
                reference_aligned_climate = climate_batch["aligned_climate"].to(
                    device=device,
                    dtype=torch.float32,
                )
                reference_aligned_validity = climate_batch["aligned_valid_mask"].to(device=device)
                vegetation, climate, model_aligned_climate, model_climate_validity = (
                    _apply_observation_month_dropout(
                        vegetation,
                        climate,
                        reference_aligned_climate,
                        reference_aligned_validity,
                        float(getattr(args, "observation_month_dropout", 0.0)),
                        generator=dropout_generator,
                    )
                )
                (
                    model_encoder_climate,
                    model_encoder_validity,
                    model_process_climate,
                    model_process_validity,
                ) = _co_registered_climate_inputs(
                    model_aligned_climate,
                    model_climate_validity,
                    encoder_size=tuple(climate.shape[-2:]),
                )
                outputs = model(
                    veg=vegetation,
                    climate=model_encoder_climate,
                    landcover=landcover,
                    climate_stats=climate_stats,
                    climate_valid_mask=model_encoder_validity,
                    process_climate=model_process_climate,
                    process_climate_valid_mask=model_process_validity,
                )
                _model_outputs_finite(outputs)
                if debug_sample is None:
                    debug_sample = {
                        "boundary_logits": outputs["boundary_logits"].detach().cpu(),
                        "z_all": outputs["z_all"].detach().cpu(),
                        "vegetation": vegetation.detach().cpu(),
                        "climate": model_process_climate.detach().cpu(),
                        "landcover": landcover.detach().cpu(),
                    }
                boundary_prob = torch.sigmoid(outputs["boundary_logits"]).cpu()
                ecological_target = ecological_gradient_target(z_all=outputs["z_all"]).cpu()
                batch_maps: dict[str, Tensor] = {
                    "boundary_probability": boundary_prob,
                    "ecological_target": ecological_target,
                }
                if not reference_cache_hit:
                    reference_vegetation_cpu = reference_vegetation.detach().cpu()
                    weak_boundary, lc_diagnostic_mask = landcover_to_diagnostic_boundary(
                        landcover.detach().cpu(),
                        **_weak_boundary_kwargs(args, reference_vegetation_cpu),
                    )
                    clean_reference = _build_clean_evaluation_patch(
                        vegetation=reference_vegetation,
                        climate=reference_aligned_climate,
                        aligned_climate_validity=climate_batch["aligned_valid_mask"],
                        landcover=landcover,
                        climate_stats=climate_stats,
                        args=args,
                    )
                    clean_valid_mask = clean_reference["clean_valid_mask"]
                    ecological_reference_target = clean_reference["veg_gradient_target"]
                    climate_reference_target = clean_reference["climate_gradient_target"]
                    coupling_reference_target = clean_reference[
                        "veg_climate_coupling_target"
                    ]
                    ndvi_mean = reference_vegetation_cpu[:, :, 0].mean(
                        dim=1,
                        keepdim=True,
                    )
                    evi_mean = reference_vegetation_cpu[:, :, 1].mean(
                        dim=1,
                        keepdim=True,
                    )
                    batch_maps.update(
                        {
                            "weak_boundary": weak_boundary,
                            "clean_valid_mask": clean_valid_mask.float(),
                            "lc_diagnostic_mask": lc_diagnostic_mask.float(),
                            "ecological_reference_target": ecological_reference_target,
                            "climate_gradient_target": climate_reference_target,
                            "veg_climate_coupling_target": coupling_reference_target,
                            "NDVI_mean": ndvi_mean,
                            "EVI_mean": evi_mean,
                        }
                    )
                merger.update(batch_maps, batch_windows)
                processed_windows += len(batch_windows)
                if (
                    batch_index == 1
                    or batch_index % progress_interval == 0
                    or processed_windows >= total_windows
                ):
                    elapsed = time.time() - start_time
                    rate = processed_windows / max(elapsed, 1.0e-6)
                    eta = (total_windows - processed_windows) / max(rate, 1.0e-6)
                    percent = 100.0 * processed_windows / max(total_windows, 1)
                    print(
                        f"[{_timestamp()}]"
                        "Sliding-window progress:",
                        f"{processed_windows}/{total_windows} windows",
                        f"({percent:.1f}%)",
                        f"batch={batch_index}/{total_batches}",
                        f"elapsed={_format_duration(elapsed)}",
                        f"eta={_format_duration(eta)}",
                        f"rate={rate:.2f} win/s",
                        flush=True,
                    )
        except Exception as exc:
            elapsed = time.time() - start_time
            print(
                f"[{_timestamp()}]"
                "Sliding-window validation failed:",
                f"processed={processed_windows}/{total_windows}",
                f"elapsed={_format_duration(elapsed)}",
                f"error={type(exc).__name__}: {exc}",
                flush=True,
            )
            raise
    print(f"[{_timestamp()}] Finalizing streamed sliding-window maps...", flush=True)
    merged_maps, overlap_disagreement_map, overlap_count_map = merger.finalize()
    if overlap_disagreement_map is None or overlap_count_map is None:
        raise RuntimeError("Streaming overlap diagnostics were not initialized.")
    merged_probability = merged_maps["boundary_probability"]
    merged_ecological = merged_maps["ecological_target"]
    if reference_cache_hit:
        assert reference_cache is not None
        merged_weak = reference_cache["weak_boundary"]
        merged_clean_valid = reference_cache["clean_valid_mask"]
        merged_lc_diagnostic = reference_cache["lc_diagnostic_mask"]
        merged_ecological_reference = reference_cache["ecological_reference_target"]
        merged_climate_reference = reference_cache["climate_gradient_target"]
        merged_coupling_reference = reference_cache["veg_climate_coupling_target"]
        merged_ndvi_mean = reference_cache["NDVI_mean"]
        merged_evi_mean = reference_cache["EVI_mean"]
    else:
        merged_weak = merged_maps["weak_boundary"]
        merged_clean_valid = merged_maps["clean_valid_mask"]
        merged_lc_diagnostic = merged_maps["lc_diagnostic_mask"]
        merged_ecological_reference = merged_maps["ecological_reference_target"]
        merged_climate_reference = merged_maps["climate_gradient_target"]
        merged_coupling_reference = merged_maps["veg_climate_coupling_target"]
        merged_ndvi_mean = merged_maps["NDVI_mean"]
        merged_evi_mean = merged_maps["EVI_mean"]
        (
            merged_ecological_reference,
            merged_climate_reference,
            merged_coupling_reference,
        ) = _normalize_clean_full_map_references(
            clean_valid_mask=merged_clean_valid,
            vegetation_gradient_target=merged_ecological_reference,
            climate_gradient_target=merged_climate_reference,
            coupling_target=merged_coupling_reference,
        )
        if reference_cache is not None:
            reference_cache.clear()
            reference_cache["_signature"] = reference_signature
            reference_cache.update(
                {
                    "weak_boundary": merged_weak,
                    "clean_valid_mask": merged_clean_valid,
                    "lc_diagnostic_mask": merged_lc_diagnostic,
                    "ecological_reference_target": merged_ecological_reference,
                    "climate_gradient_target": merged_climate_reference,
                    "veg_climate_coupling_target": merged_coupling_reference,
                    "NDVI_mean": merged_ndvi_mean,
                    "EVI_mean": merged_evi_mean,
                }
            )
    print(f"[{_timestamp()}] Computing full-map validation metrics...", flush=True)
    ecotone_label = None
    ecotone_mask = None
    landcover_transition_diagnostic = None
    if args.use_ecotone_prior:
        full_window = {
            "row_off": 0,
            "col_off": 0,
            "height": int(grid.height),
            "width": int(grid.width),
        }
        full_prior = _ecotone_prior_batch_for_windows(args, [full_window])
        ecotone_label = full_prior["ecotone_label"]
        ecotone_mask = full_prior["ecotone_mask"].bool()
        landcover_transition_diagnostic = full_prior.get("landcover_transition_diagnostic")
    clean_valid_map = (merged_clean_valid > 0.5).unsqueeze(0)
    if not torch.any(clean_valid_map):
        raise RuntimeError("Process-clean non-built full-map domain contains no valid pixels.")
    metrics = _metrics_from_merged_maps(
        boundary_prob=merged_probability.unsqueeze(0),
        weak_boundary=(merged_weak > 0.5).float().unsqueeze(0),
        clean_valid_mask=clean_valid_map,
        lc_diagnostic_mask=(merged_lc_diagnostic > 0.5).unsqueeze(0),
        ecological_target=merged_ecological.unsqueeze(0),
        veg_gradient_target=merged_ecological_reference.unsqueeze(0),
        climate_gradient_target=merged_climate_reference.unsqueeze(0),
        veg_climate_coupling_target=merged_coupling_reference.unsqueeze(0),
        ecotone_label=ecotone_label,
        ecotone_mask=ecotone_mask,
        landcover_transition_diagnostic=landcover_transition_diagnostic,
        threshold=float(args.boundary_threshold),
        tolerance=int(args.tolerance_radius),
        topk_percent=float(args.topk_percent),
        small_component_pixels=int(args.small_component_pixels),
        spatial_connectivity=int(args.spatial_connectivity),
    )
    overlap_valid = (overlap_count_map > 1.0) & clean_valid_map[0]
    if torch.any(overlap_valid):
        overlap_values = overlap_disagreement_map[overlap_valid]
        metrics["crop_overlap_disagreement_mean"] = float(overlap_values.mean().item())
        metrics["crop_overlap_disagreement_p95"] = float(
            torch.quantile(overlap_values.float(), 0.95).item()
        )
        metrics["crop_overlap_consistency"] = float(
            1.0 - overlap_values.mean().clamp(0.0, 1.0).item()
        )
    else:
        metrics["crop_overlap_disagreement_mean"] = 0.0
        metrics["crop_overlap_disagreement_p95"] = 0.0
        metrics["crop_overlap_consistency"] = 1.0
    metrics["crop_overlap_valid_ratio"] = float(
        overlap_valid.float().sum().item() / max(clean_valid_map.float().sum().item(), 1.0)
    )
    _add_model_selection_metrics(metrics, args)
    base_maps = {
        "NDVI_mean": merged_ndvi_mean,
        "EVI_mean": merged_evi_mean,
        "weak_boundary": (merged_weak > 0.5).float(),
        "clean_valid_mask": (merged_clean_valid > 0.5).float(),
        "lc_diagnostic_mask": (merged_lc_diagnostic > 0.5).float(),
        "ecological_target": merged_ecological,
        "ecological_reference_target": merged_ecological_reference,
        "veg_gradient_target": merged_ecological_reference,
        "climate_gradient_target": merged_climate_reference,
        "veg_climate_coupling_target": merged_coupling_reference,
        "crop_overlap_disagreement": overlap_disagreement_map,
        "crop_overlap_count": overlap_count_map,
    }
    if ecotone_label is not None:
        base_maps["ecotone_label"] = ecotone_label[0]
        base_maps["ecotone_mask"] = ecotone_mask[0].float()
        if landcover_transition_diagnostic is not None:
            base_maps["landcover_transition_diagnostic"] = landcover_transition_diagnostic[0]
    return metrics, merged_probability, vegetation_loader.dataset, debug_sample, base_maps


def _spatially_balanced_window_order(
    windows: Sequence[dict[str, int]],
    *,
    grid_height: int,
    grid_width: int,
    tile_rows: int = 4,
    tile_cols: int = 4,
) -> list[dict[str, int]]:
    """Round-robin deterministic windows across spatial tiles.

    The order depends only on fixed raster geometry. It cannot be influenced
    by LC categories, the weak prior, model outputs, or checkpoint state.
    """
    if grid_height <= 0 or grid_width <= 0:
        raise ValueError("grid_height and grid_width must be positive.")
    tile_rows = max(int(tile_rows), 1)
    tile_cols = max(int(tile_cols), 1)
    buckets: list[list[tuple[float, int, dict[str, int]]]] = [
        [] for _ in range(tile_rows * tile_cols)
    ]
    for index, window in enumerate(windows):
        center_row = float(window["row_off"]) + 0.5 * float(window["height"])
        center_col = float(window["col_off"]) + 0.5 * float(window["width"])
        tile_row = min(int(center_row * tile_rows / float(grid_height)), tile_rows - 1)
        tile_col = min(int(center_col * tile_cols / float(grid_width)), tile_cols - 1)
        tile_center_row = (tile_row + 0.5) * float(grid_height) / tile_rows
        tile_center_col = (tile_col + 0.5) * float(grid_width) / tile_cols
        distance = (center_row - tile_center_row) ** 2 + (center_col - tile_center_col) ** 2
        buckets[tile_row * tile_cols + tile_col].append((distance, index, dict(window)))
    for bucket in buckets:
        bucket.sort(key=lambda item: (item[0], item[1]))

    ordered: list[dict[str, int]] = []
    depth = 0
    while True:
        added = False
        for bucket in buckets:
            if depth < len(bucket):
                ordered.append(bucket[depth][2])
                added = True
        if not added:
            break
        depth += 1
    return ordered


def _batch_index_select(value: Tensor, indices: Tensor) -> Tensor:
    """Select batch items while preserving the tensor's device."""
    return value.index_select(0, indices.to(device=value.device, dtype=torch.long))


def _observation_valid_patch_indices(
    clean_valid_mask: Tensor,
    *,
    min_valid_ratio: float,
    max_count: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Return deterministic eligible patch indices and per-patch valid ratios."""
    if clean_valid_mask.dim() < 2:
        raise ValueError("clean_valid_mask must include batch and spatial dimensions.")
    if not 0.0 <= float(min_valid_ratio) <= 1.0:
        raise ValueError("min_valid_ratio must lie in [0, 1].")
    ratios = clean_valid_mask.float().flatten(start_dim=1).mean(dim=1)
    indices = torch.nonzero(ratios >= float(min_valid_ratio), as_tuple=False).flatten()
    if max_count is not None:
        indices = indices[: max(int(max_count), 0)]
    return indices, ratios


def evaluate_patch_batches(
    model: EcologicalBoundaryPipeline,
    args: argparse.Namespace,
    years: Sequence[int],
    climate_stats: dict[str, dict[str, float]],
    device: torch.device,
) -> tuple[dict[str, float], Tensor, Any, dict[str, Tensor] | None, dict[str, Tensor]]:
    """Run fast informative patch validation without full-map merging.

    Full deterministic sliding-window validation is expensive. For epoch-level
    monitoring, this evaluator uses a deterministic, spatially distributed set
    of vegetation-grid windows. Landcover is loaded only as model context and
    as a separate diagnostic; it never selects the evaluation windows.
    It is a training diagnostic, not a replacement for full-map validation.
    """
    target_batches = max(int(args.val_max_batches), 1)
    eval_batch_size = _eval_batch_size(args)
    target_patch_count = target_batches * eval_batch_size
    max_scan_batches = max(
        int(getattr(args, "val_max_scan_batches", target_batches)),
        target_batches,
    )
    min_patch_valid_ratio = float(getattr(args, "val_min_valid_ratio", 0.5))
    if not 0.0 <= min_patch_valid_ratio <= 1.0:
        raise ValueError("val_min_valid_ratio must lie in [0, 1].")
    vegetation_reference_loader = build_vegetation_dataloader(
        city=args.city,
        root_dir=args.root_dir,
        batch_size=1,
        patch_size=args.patch_size,
        num_workers=args.num_workers,
        shuffle=False,
        split="test",
        years=years,
    )
    grid = vegetation_reference_loader.dataset.grid
    all_windows = generate_sliding_windows(
        height=int(grid.height),
        width=int(grid.width),
        patch_size=int(args.patch_size),
        stride=int(args.patch_size),
    )
    evaluation_windows = _spatially_balanced_window_order(
        all_windows,
        grid_height=int(grid.height),
        grid_width=int(grid.width),
        tile_rows=int(getattr(args, "stratified_tile_rows", 4)),
        tile_cols=int(getattr(args, "stratified_tile_cols", 4)),
    )
    if not evaluation_windows:
        raise RuntimeError("Patch validation generated no evaluation windows.")
    landcover_loader = build_landcover_dataloader(
        city=args.city,
        root_dir=args.root_dir,
        batch_size=eval_batch_size,
        patch_size=args.patch_size,
        num_workers=args.num_workers,
        shuffle=False,
        split="test",
        windows=evaluation_windows,
    )
    _restrict_landcover_sampler_to_vegetation_grid(
        landcover_loader=landcover_loader,
        vegetation_loader=vegetation_reference_loader,
    )
    climate_loader = build_climate_dataloader(
        city=args.city,
        root_dir=args.root_dir,
        batch_size=eval_batch_size,
        patch_size=args.climate_patch_size,
        num_workers=args.num_workers,
        shuffle=False,
        split="test",
        years=years,
        normalization_stats=climate_stats,
    )
    boundary_batches: list[Tensor] = []
    weak_batches: list[Tensor] = []
    clean_valid_batches: list[Tensor] = []
    lc_diagnostic_batches: list[Tensor] = []
    ecological_batches: list[Tensor] = []
    veg_gradient_batches: list[Tensor] = []
    climate_gradient_batches: list[Tensor] = []
    coupling_batches: list[Tensor] = []
    ecotone_label_batches: list[Tensor] = []
    ecotone_mask_batches: list[Tensor] = []
    landcover_transition_diagnostic_batches: list[Tensor] = []
    debug_sample: dict[str, Tensor] | None = None
    debug_valid_ratio = -1.0
    accepted_patch_valid_ratios: list[float] = []
    scanned_batches = 0
    skipped_batches = 0
    scanned_patches = 0
    accepted_patches = 0
    climate_dataset = climate_loader.dataset
    model.eval()
    dropout_generator = _evaluation_dropout_generator(args, device, stream=2000)
    with torch.no_grad():
        for landcover_batch in landcover_loader:
            if scanned_batches >= max_scan_batches or accepted_patches >= target_patch_count:
                break
            scanned_batches += 1
            original_batch_size = int(landcover_batch["landcover"].shape[0])
            scanned_patches += original_batch_size
            veg_batch = _vegetation_batch_for_windows(
                args=args,
                windows=_windows_from_batch(landcover_batch),
                years=years,
                dataset=vegetation_reference_loader.dataset,
            )
            batch_windows = _windows_from_batch(landcover_batch)
            climate_batch = _climate_batch_for_vegetation_windows(
                args=args,
                windows=batch_windows,
                years=years,
                climate_stats=climate_stats,
                vegetation_grid=vegetation_reference_loader.dataset.grid,
                dataset=climate_dataset,
            )
            vegetation, climate, landcover = _move_inputs(
                veg_batch,
                climate_batch,
                landcover_batch,
                device,
            )
            reference_vegetation = vegetation
            reference_aligned_climate = climate_batch["aligned_climate"].to(
                device=device,
                dtype=torch.float32,
            )
            reference_aligned_validity = climate_batch["aligned_valid_mask"].to(device=device)

            # Select patches before inference using observation support and the
            # predeclared non-built task domain only. LC transition evidence,
            # weak labels, and model outputs never enter this decision.
            candidate_clean_valid = _clean_valid_mask(
                reference_vegetation.detach().cpu(),
                reference_aligned_validity.detach().cpu(),
                landcover=landcover.detach().cpu(),
                min_vegetation_original_fraction=float(
                    args.clean_vegetation_min_original_fraction
                ),
            )
            remaining = target_patch_count - accepted_patches
            accepted_indices, candidate_valid_ratios = _observation_valid_patch_indices(
                candidate_clean_valid,
                min_valid_ratio=min_patch_valid_ratio,
                max_count=remaining,
            )
            if accepted_indices.numel() == 0:
                skipped_batches += 1
                continue

            selected_windows = [batch_windows[int(index)] for index in accepted_indices.tolist()]
            prior_batch = (
                _ecotone_prior_batch_for_windows(args, selected_windows)
                if args.use_ecotone_prior
                else {}
            )
            vegetation = _batch_index_select(vegetation, accepted_indices)
            climate = _batch_index_select(climate, accepted_indices)
            landcover = _batch_index_select(landcover, accepted_indices)
            reference_vegetation = _batch_index_select(reference_vegetation, accepted_indices)
            reference_aligned_climate = _batch_index_select(
                reference_aligned_climate,
                accepted_indices,
            )
            reference_aligned_validity = _batch_index_select(
                reference_aligned_validity,
                accepted_indices,
            )
            clean_valid_mask_cpu = _batch_index_select(
                candidate_clean_valid,
                accepted_indices,
            )
            selected_valid_ratios = _batch_index_select(
                candidate_valid_ratios,
                accepted_indices,
            )
            accepted_patch_valid_ratios.extend(
                float(value) for value in selected_valid_ratios.tolist()
            )
            accepted_patches += int(accepted_indices.numel())

            vegetation, climate, model_aligned_climate, model_climate_validity = (
                _apply_observation_month_dropout(
                    vegetation,
                    climate,
                    reference_aligned_climate,
                    reference_aligned_validity,
                    float(getattr(args, "observation_month_dropout", 0.0)),
                    generator=dropout_generator,
                )
            )
            (
                model_encoder_climate,
                model_encoder_validity,
                model_process_climate,
                model_process_validity,
            ) = _co_registered_climate_inputs(
                model_aligned_climate,
                model_climate_validity,
                encoder_size=tuple(climate.shape[-2:]),
            )
            outputs = model(
                veg=vegetation,
                climate=model_encoder_climate,
                landcover=landcover,
                climate_stats=climate_stats,
                climate_valid_mask=model_encoder_validity,
                process_climate=model_process_climate,
                process_climate_valid_mask=model_process_validity,
            )
            _model_outputs_finite(outputs)
            batch_debug_index = int(selected_valid_ratios.argmax().item())
            batch_debug_ratio = float(selected_valid_ratios[batch_debug_index].item())
            if batch_debug_ratio > debug_valid_ratio:
                debug_valid_ratio = batch_debug_ratio
                debug_slice = slice(batch_debug_index, batch_debug_index + 1)
                debug_sample = {
                    "boundary_logits": outputs["boundary_logits"][debug_slice].detach().cpu(),
                    "z_all": outputs["z_all"][debug_slice].detach().cpu(),
                    "vegetation": vegetation[debug_slice].detach().cpu(),
                    "climate": model_process_climate[debug_slice].detach().cpu(),
                    "landcover": landcover[debug_slice].detach().cpu(),
                    "clean_valid_mask": clean_valid_mask_cpu[debug_slice].detach().cpu(),
                }
            boundary_prob = torch.sigmoid(outputs["boundary_logits"]).detach().cpu()
            weak_boundary_cpu, lc_diagnostic_mask_cpu = landcover_to_diagnostic_boundary(
                landcover.detach().cpu(),
                **_weak_boundary_kwargs(args, reference_vegetation.detach().cpu()),
            )
            ecological_target = ecological_gradient_target(z_all=outputs["z_all"]).detach().cpu()
            veg_gradient_target, climate_gradient_target, coupling_target = _build_clean_metric_targets(
                vegetation=reference_vegetation,
                climate=reference_aligned_climate,
                climate_stats=climate_stats,
                args=args,
                normalize=False,
            )
            boundary_batches.append(boundary_prob)
            weak_batches.append(weak_boundary_cpu)
            clean_valid_batches.append(clean_valid_mask_cpu)
            lc_diagnostic_batches.append(lc_diagnostic_mask_cpu)
            ecological_batches.append(ecological_target)
            veg_gradient_batches.append(veg_gradient_target)
            climate_gradient_batches.append(climate_gradient_target)
            coupling_batches.append(coupling_target)
            if prior_batch:
                ecotone_label_batches.append(prior_batch["ecotone_label"])
                ecotone_mask_batches.append(prior_batch["ecotone_mask"].bool())
                if "landcover_transition_diagnostic" in prior_batch:
                    landcover_transition_diagnostic_batches.append(
                        prior_batch["landcover_transition_diagnostic"]
                    )

    if not boundary_batches:
        raise RuntimeError(
            "Patch validation found no observation-valid deterministic patches. "
            "Inspect the task-domain/observation masks or lower --val-min-valid-ratio."
        )
    if accepted_patches < target_patch_count:
        print(
            f"[{_timestamp()}] Patch validation accepted {accepted_patches}/{target_patch_count} "
            f"patches after scanning {scanned_patches} patches; metrics use the accepted subset.",
            flush=True,
        )

    boundary_prob_all = torch.cat(boundary_batches, dim=0)
    weak_all = torch.cat(weak_batches, dim=0)
    clean_valid_all = torch.cat(clean_valid_batches, dim=0)
    lc_diagnostic_all = torch.cat(lc_diagnostic_batches, dim=0)
    if not torch.any(clean_valid_all):
        raise RuntimeError("Process-clean non-built patch domain contains no valid pixels.")
    ecological_all = torch.cat(ecological_batches, dim=0)
    veg_gradient_all = torch.cat(veg_gradient_batches, dim=0)
    climate_gradient_all = torch.cat(climate_gradient_batches, dim=0)
    coupling_all = torch.cat(coupling_batches, dim=0)
    veg_gradient_all = _robust_normalize_full_map_reference(
        veg_gradient_all,
        clean_valid_all,
    )
    climate_gradient_all = _robust_normalize_full_map_reference(
        climate_gradient_all,
        clean_valid_all,
    )
    coupling_all = _robust_normalize_full_map_reference(
        coupling_all,
        clean_valid_all,
    )
    ecotone_label_all = torch.cat(ecotone_label_batches, dim=0) if ecotone_label_batches else None
    ecotone_mask_all = torch.cat(ecotone_mask_batches, dim=0) if ecotone_mask_batches else None
    landcover_transition_diagnostic_all = (
        torch.cat(landcover_transition_diagnostic_batches, dim=0)
        if landcover_transition_diagnostic_batches
        else None
    )
    metrics = _metrics_from_merged_maps(
        boundary_prob=boundary_prob_all,
        weak_boundary=weak_all,
        clean_valid_mask=clean_valid_all,
        lc_diagnostic_mask=lc_diagnostic_all,
        ecological_target=ecological_all,
        veg_gradient_target=veg_gradient_all,
        climate_gradient_target=climate_gradient_all,
        veg_climate_coupling_target=coupling_all,
        ecotone_label=ecotone_label_all,
        ecotone_mask=ecotone_mask_all,
        landcover_transition_diagnostic=landcover_transition_diagnostic_all,
        threshold=float(args.boundary_threshold),
        tolerance=int(args.tolerance_radius),
        topk_percent=float(args.topk_percent),
        small_component_pixels=int(args.small_component_pixels),
        spatial_connectivity=int(args.spatial_connectivity),
    )
    _add_model_selection_metrics(metrics, args)
    clean_boundary_values = boundary_prob_all[clean_valid_all]
    clean_ecological_values = ecological_all[clean_valid_all]
    skipped_patches = scanned_patches - accepted_patches
    metrics["val_batches"] = float(len(boundary_batches))
    metrics["val_scanned_batches"] = float(scanned_batches)
    metrics["val_skipped_batches"] = float(skipped_batches)
    metrics["val_target_patches"] = float(target_patch_count)
    metrics["val_scanned_patches"] = float(scanned_patches)
    metrics["val_accepted_patches"] = float(accepted_patches)
    metrics["val_skipped_patches"] = float(skipped_patches)
    metrics["val_patch_acceptance_rate"] = float(
        accepted_patches / max(scanned_patches, 1)
    )
    metrics["val_min_patch_clean_ratio"] = float(min_patch_valid_ratio)
    metrics["val_selected_patch_clean_ratio_mean"] = float(
        np.mean(accepted_patch_valid_ratios)
    )
    metrics["val_selected_patch_clean_ratio_min"] = float(
        np.min(accepted_patch_valid_ratios)
    )
    metrics["val_boundary_prob_mean"] = float(clean_boundary_values.mean().item())
    metrics["val_boundary_prob_max"] = float(clean_boundary_values.max().item())
    metrics["lc_diagnostic_weak_boundary_ratio"] = float(
        ((weak_all > 0.5) & lc_diagnostic_all).float().sum().item()
        / max(float(lc_diagnostic_all.float().sum().item()), 1.0)
    )
    metrics["val_valid_ratio"] = float(clean_valid_all.float().mean().item())
    metrics["val_clean_valid_ratio"] = float(clean_valid_all.float().mean().item())
    metrics["lc_diagnostic_valid_ratio"] = float(lc_diagnostic_all.float().mean().item())
    metrics["val_ecological_target_mean"] = float(clean_ecological_values.mean().item())
    metrics["val_ecological_target_max"] = float(clean_ecological_values.max().item())
    if ecotone_label_all is not None:
        metrics["val_ecotone_label_mean"] = float(ecotone_label_all.mean().item())
        metrics["val_ecotone_mask_valid_ratio"] = float(ecotone_mask_all.float().mean().item())
        if landcover_transition_diagnostic_all is not None:
            metrics["lc_diagnostic_transition_ratio"] = float(
                (landcover_transition_diagnostic_all > 0.5).float().mean().item()
            )
    probability_preview = boundary_prob_all[0].detach().cpu()
    base_maps: dict[str, Tensor] = {}
    return metrics, probability_preview, vegetation_reference_loader.dataset, debug_sample, base_maps


def _write_probability_tif(
    prediction_path: Path,
    probability: Tensor,
    vegetation_dataset: Any,
) -> None:
    """Write a georeferenced prediction GeoTIFF when rasterio is available."""
    try:
        import rasterio
    except ModuleNotFoundError:
        print(f"[{_timestamp()}] rasterio is unavailable; skipped boundary probability GeoTIFF.")
        return
    source_path = vegetation_dataset.files[0].filled_path
    with rasterio.open(source_path) as source:
        profile = source.profile.copy()
    profile.update(
        count=1,
        dtype="float32",
        height=int(probability.shape[-2]),
        width=int(probability.shape[-1]),
        nodata=-9999.0,
        compress="deflate",
    )
    output = probability.detach().cpu().numpy().astype("float32")
    output = np.where(np.isfinite(output), output, -9999.0).astype("float32", copy=False)
    with rasterio.open(prediction_path, "w", **profile) as destination:
        destination.write(output)


def _mask_probability_to_clean_domain(
    probability: Tensor,
    clean_valid_mask: Tensor,
) -> Tensor:
    """Set probabilities outside the process-clean non-built domain to NaN.

    The model is neither supervised nor evaluated outside this observation-
    supported domain.  Exporting unconstrained logits there can create an AOI
    outline that looks like a confident ecotone despite never entering any
    reported metric.
    """
    output = probability.detach().cpu().float().clone()
    valid = clean_valid_mask.detach().cpu().bool()
    if tuple(valid.shape[-2:]) != tuple(output.shape[-2:]):
        raise ValueError(
            "Probability and clean-valid mask must share spatial dimensions, got "
            f"{tuple(output.shape[-2:])} and {tuple(valid.shape[-2:])}."
        )
    while valid.dim() < output.dim():
        valid = valid.unsqueeze(0)
    if valid.dim() != output.dim():
        raise ValueError(
            f"Cannot align clean-valid mask {tuple(valid.shape)} with probability {tuple(output.shape)}."
        )
    try:
        valid = torch.broadcast_to(valid, output.shape)
    except RuntimeError as exc:
        raise ValueError(
            f"Cannot broadcast clean-valid mask {tuple(valid.shape)} to probability {tuple(output.shape)}."
        ) from exc
    return torch.where(valid, output, torch.full_like(output, float("nan")))


def _format_duration(seconds: float) -> str:
    """Format elapsed seconds as a compact duration string."""
    seconds_int = max(int(seconds), 0)
    hours, remainder = divmod(seconds_int, 3600)
    minutes, seconds_left = divmod(remainder, 60)
    if hours:
        return f"{hours:d}h{minutes:02d}m{seconds_left:02d}s"
    if minutes:
        return f"{minutes:d}m{seconds_left:02d}s"
    return f"{seconds_left:d}s"


def _threshold_values(args: argparse.Namespace) -> list[float]:
    """Return sorted unique thresholds for post-training binary boundary selection."""
    values = args.thresholds
    if values is None:
        values = DEFAULT_BOUNDARY_THRESHOLDS
    thresholds = sorted({round(float(value), 6) for value in values})
    for threshold in thresholds:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"Boundary threshold must be in [0, 1], got {threshold}.")
    return thresholds


def _clean_probability_target_from_base_maps(base_maps: dict[str, Tensor]) -> Tensor:
    """Return the same three-source process target used inside the clean score."""
    targets = [
        base_maps[name]
        for name in (
            "veg_gradient_target",
            "climate_gradient_target",
            "veg_climate_coupling_target",
        )
        if name in base_maps
    ]
    if not targets:
        targets = [base_maps.get("ecological_reference_target", base_maps["ecological_target"])]
    return torch.stack(targets, dim=0).mean(dim=0)


def _boundary_ratio(boundary_prob: Tensor, valid_mask: Tensor, threshold: float) -> float:
    """Return predicted-boundary pixel ratio over valid pixels."""
    probability = boundary_prob
    if probability.dim() == 2:
        probability = probability.unsqueeze(0).unsqueeze(0)
    elif probability.dim() == 3:
        probability = probability.unsqueeze(1)
    valid = valid_mask.bool()
    if valid.dim() == 2:
        valid = valid.unsqueeze(0).unsqueeze(0)
    elif valid.dim() == 3:
        valid = valid.unsqueeze(1)
    predicted = (probability >= float(threshold)) & valid
    return float(predicted.float().sum().item() / max(float(valid.float().sum().item()), 1.0))


_THRESHOLD_DEPENDENT_METRIC_KEYS = frozenset(
    {
        "boundary_contrast",
        "veg_gradient_boundary_contrast",
        "climate_gradient_boundary_contrast",
        "veg_climate_coupling_boundary_contrast",
        "predicted_boundary_ratio",
        "connected_components",
        "small_component_ratio",
        "mean_boundary_width",
        "ecotone_soft_iou",
        "ecotone_center_recall",
        "stable_region_false_positive_rate",
        "predicted_belt_ratio",
        "main_component_ratio",
        "fragmentation_index",
        "mean_belt_width",
        "landcover_transition_diagnostic_overlap",
    }
)


def _is_threshold_dependent_metric(name: str) -> bool:
    """Return whether one full-map metric must be recomputed per threshold."""
    return str(name).startswith("lc_diagnostic_") or str(name) in _THRESHOLD_DEPENDENT_METRIC_KEYS


def _threshold_dependent_metrics_from_merged_maps(
    boundary_prob: Tensor,
    weak_boundary: Tensor,
    clean_valid_mask: Tensor,
    ecological_target: Tensor,
    *,
    threshold: float,
    lc_diagnostic_mask: Tensor | None = None,
    veg_gradient_target: Tensor | None = None,
    climate_gradient_target: Tensor | None = None,
    veg_climate_coupling_target: Tensor | None = None,
    ecotone_label: Tensor | None = None,
    ecotone_mask: Tensor | None = None,
    tolerance: int = 1,
    small_component_pixels: int = 9,
    spatial_connectivity: int = 8,
) -> dict[str, float]:
    """Compute only metrics whose values depend on a binary threshold.

    Rank, top-k, calibration, soft-contrast and fixed-area morphology metrics
    are deliberately absent: they are properties of the continuous map and
    are shared unchanged by every row in a threshold sweep.
    """
    weak_valid_mask = clean_valid_mask if lc_diagnostic_mask is None else lc_diagnostic_mask
    metrics = evaluate_landcover_boundary_diagnostics(
        boundary_prob=boundary_prob,
        target=weak_boundary,
        valid_mask=weak_valid_mask,
        threshold=float(threshold),
        tolerance=int(tolerance),
    )
    metrics["boundary_contrast"] = boundary_contrast(
        boundary_prob,
        ecological_target,
        valid_mask=clean_valid_mask,
        threshold=float(threshold),
    )
    if veg_gradient_target is None:
        veg_gradient_target = ecological_target
    metrics["veg_gradient_boundary_contrast"] = boundary_contrast(
        boundary_prob,
        veg_gradient_target,
        valid_mask=clean_valid_mask,
        threshold=float(threshold),
    )
    if climate_gradient_target is not None:
        metrics["climate_gradient_boundary_contrast"] = boundary_contrast(
            boundary_prob,
            climate_gradient_target,
            valid_mask=clean_valid_mask,
            threshold=float(threshold),
        )
    if (
        veg_climate_coupling_target is None
        and veg_gradient_target is not None
        and climate_gradient_target is not None
    ):
        veg_climate_coupling_target = _clean_coupling_target(
            veg_gradient_target,
            climate_gradient_target,
        )
    if veg_climate_coupling_target is not None:
        metrics["veg_climate_coupling_boundary_contrast"] = boundary_contrast(
            boundary_prob,
            veg_climate_coupling_target,
            valid_mask=clean_valid_mask,
            threshold=float(threshold),
        )
    metrics.update(
        boundary_spatial_quality_metrics(
            boundary_prob=boundary_prob,
            valid_mask=clean_valid_mask,
            threshold=float(threshold),
            small_component_pixels=int(small_component_pixels),
            connectivity=int(spatial_connectivity),
        )
    )
    if ecotone_label is not None:
        ecotone_valid = ecotone_mask if ecotone_mask is not None else clean_valid_mask
        metrics.update(
            {
                "ecotone_soft_iou": ecotone_soft_iou(
                    boundary_prob,
                    ecotone_label,
                    ecotone_mask=ecotone_valid,
                    threshold=float(threshold),
                ),
                "ecotone_center_recall": ecotone_center_recall(
                    boundary_prob,
                    ecotone_label,
                    ecotone_mask=ecotone_valid,
                    threshold=float(threshold),
                ),
                "stable_region_false_positive_rate": stable_region_false_positive_rate(
                    boundary_prob,
                    ecotone_label,
                    ecotone_mask=ecotone_valid,
                    threshold=float(threshold),
                ),
                "predicted_belt_ratio": predicted_belt_ratio(
                    boundary_prob,
                    threshold=float(threshold),
                    valid_mask=ecotone_valid,
                ),
                "mean_belt_width": mean_belt_width(
                    boundary_prob,
                    threshold=float(threshold),
                ),
            }
        )
        metrics.update(
            belt_component_metrics(
                boundary_prob,
                threshold=float(threshold),
                connectivity=int(spatial_connectivity),
            )
        )
    return metrics


def _threshold_sweep_rows(
    boundary_prob: Tensor,
    weak_boundary: Tensor,
    clean_valid_mask: Tensor,
    ecological_target: Tensor,
    thresholds: Sequence[float],
    args: argparse.Namespace | None = None,
    lc_diagnostic_mask: Tensor | None = None,
    veg_gradient_target: Tensor | None = None,
    climate_gradient_target: Tensor | None = None,
    veg_climate_coupling_target: Tensor | None = None,
    ecotone_label: Tensor | None = None,
    ecotone_mask: Tensor | None = None,
    landcover_transition_diagnostic: Tensor | None = None,
    tolerance: int = 1,
    topk_percent: float = 10.0,
    small_component_pixels: int = 9,
    spatial_connectivity: int = 8,
) -> list[dict[str, float]]:
    """Evaluate weak-boundary and ecological metrics over multiple thresholds.

    Continuous-map metrics are computed once and reused.  Only metrics that
    actually consume ``threshold`` are recomputed for later rows.  This is
    numerically equivalent to calling :func:`_metrics_from_merged_maps` for
    every threshold, but avoids dozens of redundant full-raster sorts.
    """
    threshold_values = [float(value) for value in thresholds]
    if not threshold_values:
        return []
    sweep_start = time.time()
    reference_threshold = threshold_values[0]
    reference_metrics = _metrics_from_merged_maps(
        boundary_prob=boundary_prob,
        weak_boundary=weak_boundary,
        clean_valid_mask=clean_valid_mask,
        lc_diagnostic_mask=lc_diagnostic_mask,
        ecological_target=ecological_target,
        veg_gradient_target=veg_gradient_target,
        climate_gradient_target=climate_gradient_target,
        veg_climate_coupling_target=veg_climate_coupling_target,
        ecotone_label=ecotone_label,
        ecotone_mask=ecotone_mask,
        landcover_transition_diagnostic=landcover_transition_diagnostic,
        threshold=reference_threshold,
        tolerance=tolerance,
        topk_percent=topk_percent,
        small_component_pixels=small_component_pixels,
        spatial_connectivity=spatial_connectivity,
    )
    fixed_metrics = {
        name: value
        for name, value in reference_metrics.items()
        if not _is_threshold_dependent_metric(name)
    }
    rows: list[dict[str, float]] = []
    for index, threshold in enumerate(threshold_values):
        if index == 0:
            metrics = dict(reference_metrics)
        else:
            metrics = dict(fixed_metrics)
            metrics.update(
                _threshold_dependent_metrics_from_merged_maps(
                    boundary_prob=boundary_prob,
                    weak_boundary=weak_boundary,
                    clean_valid_mask=clean_valid_mask,
                    lc_diagnostic_mask=lc_diagnostic_mask,
                    ecological_target=ecological_target,
                    veg_gradient_target=veg_gradient_target,
                    climate_gradient_target=climate_gradient_target,
                    veg_climate_coupling_target=veg_climate_coupling_target,
                    ecotone_label=ecotone_label,
                    ecotone_mask=ecotone_mask,
                    threshold=float(threshold),
                    tolerance=tolerance,
                    small_component_pixels=small_component_pixels,
                    spatial_connectivity=spatial_connectivity,
                )
            )
        row = {
            "threshold": float(threshold),
            "predicted_boundary_ratio": _boundary_ratio(boundary_prob, clean_valid_mask, float(threshold)),
            **metrics,
        }
        if args is not None:
            _add_model_selection_metrics(row, args)
        rows.append(row)
        completed = index + 1
        if len(threshold_values) > 1 and (
            completed == 1
            or completed == len(threshold_values)
            or completed % 10 == 0
        ):
            print(
                f"[{_timestamp()}] Full-map threshold metrics: "
                f"{completed}/{len(threshold_values)} "
                f"elapsed={_format_duration(time.time() - sweep_start)}",
                flush=True,
            )
    return rows


def _write_threshold_sweep_outputs(
    output_paths: dict[str, Path],
    city: str,
    rows: list[dict[str, float]],
) -> tuple[Path, Path]:
    """Write clean/publication rows and a physically separate LC diagnostic table."""
    del city
    json_path = output_paths["metrics"] / "threshold_sweep.json"
    csv_path = output_paths["metrics"] / "threshold_sweep.csv"
    generated = created_at()
    publication_rows = [
        {"created_at": generated, **publication_metric_row(row)}
        for row in rows
    ]
    diagnostic_rows = [landcover_diagnostic_row(row) for row in rows]
    json_path.write_text(json.dumps(_json_value(publication_rows), indent=2, sort_keys=True), encoding="utf-8")
    if publication_rows:
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(publication_rows[0].keys()))
            writer.writeheader()
            writer.writerows(publication_rows)
    else:
        csv_path.write_text("", encoding="utf-8")
    lc_json, lc_csv = write_table_bundle(
        output_dir=output_paths["landcover_diagnostics"],
        stem="lc_threshold_sweep",
        rows=diagnostic_rows,
        artifact_type="landcover_threshold_diagnostic",
        metadata={
            "target_source": "vegetation_filtered_worldcover_boundary",
            "selection_role": "diagnostic_only",
        },
    )
    write_artifact_manifest(
        output_paths["metadata"] / "threshold_sweep_manifest.json",
        artifact_type="threshold_sweep",
        files={
            "publication_json": json_path,
            "publication_csv": csv_path,
            "lc_diagnostic_json": lc_json,
            "lc_diagnostic_csv": lc_csv,
        },
        metadata={"lc_diagnostics_separated": True},
    )
    return json_path, csv_path


def _write_selected_thresholds(
    output_paths: dict[str, Path],
    best_lc_f1: dict[str, float],
    best_lc_tolerant_f1: dict[str, float],
    best_selection: dict[str, float],
) -> Path:
    """Write selected threshold metadata for map display and binary products."""
    selected = {
        "created_at": created_at(),
        "main_probability_belt_threshold": float(best_selection["threshold"]),
        "best_selection_threshold": float(best_selection["threshold"]),
        "recommended_display_threshold": float(best_selection["threshold"]),
        "recommended_binary_line_threshold": float(best_selection["threshold"]),
        "threshold_role": "fixed_main_probability_belt",
        "threshold_selection_criterion": "predefined_boundary_threshold",
        "display_threshold_score": float(best_selection.get("display_threshold_score", 0.0)),
        "best_selection_score": float(best_selection["model_selection_score"]),
        "best_clean_score": float(best_selection.get("clean_score", best_selection["model_selection_score"])),
        "best_generalized_ecotone_clean_score": float(
            best_selection.get("generalized_ecotone_clean_score", best_selection.get("clean_score", 0.0))
        ),
        "best_veg_climate_coupling_topk_overlap": float(
            best_selection.get("veg_climate_coupling_topk_overlap", 0.0)
        ),
        "best_veg_gradient_topk_overlap": float(best_selection.get("veg_gradient_topk_overlap", 0.0)),
        "best_climate_gradient_topk_overlap": float(best_selection.get("climate_gradient_topk_overlap", 0.0)),
    }
    path = output_paths["metrics"] / "selected_thresholds.json"
    path.write_text(json.dumps(selected, indent=2, sort_keys=True), encoding="utf-8")
    lc_selected = {
        "created_at": created_at(),
        "diagnostic_role": "lc_shortcut_check_only",
        "target_source": "vegetation_filtered_worldcover_boundary",
        "lc_diagnostic_best_f1_threshold": float(best_lc_f1["threshold"]),
        "lc_diagnostic_best_f1": float(best_lc_f1["lc_diagnostic_f1"]),
        "lc_diagnostic_best_tolerant_f1_threshold": float(best_lc_tolerant_f1["threshold"]),
        "lc_diagnostic_best_tolerant_f1": float(
            best_lc_tolerant_f1["lc_diagnostic_tolerant_f1"]
        ),
    }
    (output_paths["landcover_diagnostics"] / "selected_lc_threshold_diagnostics.json").write_text(
        json.dumps(lc_selected, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return path


def _threshold_sweep_rows_from_maps(
    args: argparse.Namespace,
    merged_probability: Tensor,
    base_maps: dict[str, Tensor],
    thresholds: Sequence[float] | None = None,
) -> list[dict[str, float]]:
    """Build metric rows from one merged full-map probability."""
    required_maps = {"weak_boundary", "clean_valid_mask", "ecological_target"}
    missing = sorted(required_maps - set(base_maps))
    if missing:
        raise KeyError(f"Sliding validation did not return required sweep maps: {missing}.")

    boundary_prob = merged_probability.unsqueeze(0)
    weak_boundary = base_maps["weak_boundary"].unsqueeze(0)
    clean_valid_mask = base_maps["clean_valid_mask"].bool().unsqueeze(0)
    lc_diagnostic_mask = (
        base_maps["lc_diagnostic_mask"].bool().unsqueeze(0)
        if "lc_diagnostic_mask" in base_maps
        else None
    )
    ecological_target = base_maps["ecological_target"].unsqueeze(0)
    veg_gradient_target = base_maps.get("veg_gradient_target", base_maps.get("ecological_reference_target"))
    if veg_gradient_target is None:
        veg_gradient_target = base_maps["ecological_target"]
    climate_gradient_target = base_maps.get("climate_gradient_target")
    veg_climate_coupling_target = base_maps.get("veg_climate_coupling_target")
    ecotone_label = base_maps["ecotone_label"].unsqueeze(0) if "ecotone_label" in base_maps else None
    ecotone_mask = base_maps["ecotone_mask"].bool().unsqueeze(0) if "ecotone_mask" in base_maps else None
    landcover_transition_diagnostic = (
        base_maps["landcover_transition_diagnostic"].unsqueeze(0)
        if "landcover_transition_diagnostic" in base_maps
        else None
    )
    rows = _threshold_sweep_rows(
        boundary_prob=boundary_prob,
        weak_boundary=weak_boundary,
        clean_valid_mask=clean_valid_mask,
        lc_diagnostic_mask=lc_diagnostic_mask,
        ecological_target=ecological_target,
        thresholds=_threshold_values(args) if thresholds is None else thresholds,
        args=None,
        veg_gradient_target=veg_gradient_target.unsqueeze(0),
        climate_gradient_target=climate_gradient_target.unsqueeze(0) if climate_gradient_target is not None else None,
        veg_climate_coupling_target=(
            veg_climate_coupling_target.unsqueeze(0) if veg_climate_coupling_target is not None else None
        ),
        ecotone_label=ecotone_label,
        ecotone_mask=ecotone_mask,
        landcover_transition_diagnostic=landcover_transition_diagnostic,
        tolerance=int(args.tolerance_radius),
        topk_percent=float(args.topk_percent),
        small_component_pixels=int(args.small_component_pixels),
        spatial_connectivity=int(args.spatial_connectivity),
    )
    fixed_clean_metrics: dict[str, float] = {}
    disagreement = base_maps.get("crop_overlap_disagreement")
    overlap_count = base_maps.get("crop_overlap_count")
    if disagreement is not None and overlap_count is not None:
        overlap_valid = (overlap_count > 1.0) & base_maps["clean_valid_mask"].bool()
        clean_valid_pixels = max(
            float(base_maps["clean_valid_mask"].bool().float().sum().item()),
            1.0,
        )
        if torch.any(overlap_valid):
            overlap_values = disagreement[overlap_valid]
            fixed_clean_metrics = {
                "crop_overlap_disagreement_mean": float(overlap_values.mean().item()),
                "crop_overlap_disagreement_p95": float(
                    torch.quantile(overlap_values.float(), 0.95).item()
                ),
                "crop_overlap_consistency": float(
                    1.0 - overlap_values.mean().clamp(0.0, 1.0).item()
                ),
                "crop_overlap_valid_ratio": float(
                    overlap_valid.float().sum().item() / clean_valid_pixels
                ),
            }
        else:
            fixed_clean_metrics = {
                "crop_overlap_disagreement_mean": 0.0,
                "crop_overlap_disagreement_p95": 0.0,
                "crop_overlap_consistency": 1.0,
                "crop_overlap_valid_ratio": 0.0,
            }
    for row in rows:
        row.update(fixed_clean_metrics)
        _add_model_selection_metrics(row, args)
    return rows


def _best_threshold_rows(
    rows: list[dict[str, float]],
    main_probability_threshold: float = 0.3,
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """Return LC diagnostics plus the fixed main-probability-belt row."""
    if not rows:
        raise ValueError("Threshold sweep produced no metric rows.")
    return (
        max(rows, key=lambda row: row["lc_diagnostic_f1"]),
        max(rows, key=lambda row: row["lc_diagnostic_tolerant_f1"]),
        min(
            rows,
            key=lambda row: (
                abs(float(row["threshold"]) - float(main_probability_threshold)),
                float(row["threshold"]),
            ),
        ),
    )


def _write_full_map_lite_sweep_metrics(
    output_paths: dict[str, Path],
    epoch: int,
    global_step: int,
    rows: list[dict[str, float]],
    best_lc_f1: dict[str, float],
    best_lc_tolerant_f1: dict[str, float],
    best_selection: dict[str, float],
) -> Path:
    """Write training-time full-map threshold-sweep metrics without prediction rasters."""
    payload = {
        "created_at": created_at(),
        "epoch": int(epoch),
        "step": int(global_step),
        "mode": "full_map_threshold_sweep_lite",
        "best_selection": publication_metric_row(best_selection),
        "rows": [publication_metric_row(row) for row in rows],
    }
    path = output_paths["metrics"] / f"full_map_threshold_sweep_lite_epoch_{epoch:03d}.json"
    path.write_text(json.dumps(_json_value(payload), indent=2, sort_keys=True), encoding="utf-8")
    write_table_bundle(
        output_dir=output_paths["landcover_diagnostics"],
        stem=f"lc_threshold_sweep_epoch_{epoch:03d}",
        rows=[landcover_diagnostic_row(row) for row in rows],
        artifact_type="landcover_threshold_diagnostic",
        metadata={
            "epoch": int(epoch),
            "global_step": int(global_step),
            "best_lc_f1_threshold": float(best_lc_f1["threshold"]),
            "best_lc_tolerant_f1_threshold": float(best_lc_tolerant_f1["threshold"]),
        },
    )
    return path


def _full_map_checkpoint_metadata(
    *,
    criterion: str,
    epoch: int,
    global_step: int,
    best_row: dict[str, float],
    rows: list[dict[str, float]],
    full_args: argparse.Namespace,
    sweep_path: Path,
) -> dict[str, Any]:
    """Build reproducible validation context for a full-map selected checkpoint."""
    return {
        "criterion": str(criterion),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "threshold": float(best_row["threshold"]),
        "model_selection_score": float(best_row.get("model_selection_score", 0.0)),
        "best_row": _json_value(publication_metric_row(best_row)),
        "sweep_rows": _json_value([publication_metric_row(row) for row in rows]),
        "sweep_metrics_path": str(sweep_path),
        "eval_config": {
            "patch_size": int(full_args.patch_size),
            "stride": int(full_args.stride),
            "merge_mode": str(full_args.merge_mode),
            "merge_sigma_scale": float(full_args.merge_sigma_scale),
            "thresholds": [float(value) for value in _threshold_values(full_args)],
            "tolerance_radius": int(full_args.tolerance_radius),
            "topk_percent": float(full_args.topk_percent),
            "small_component_pixels": int(full_args.small_component_pixels),
            "spatial_connectivity": int(full_args.spatial_connectivity),
        },
    }


def _print_threshold_sweep(rows: list[dict[str, float]]) -> None:
    """Print only clean/display metrics; LC diagnostics are written separately."""
    print(
        "threshold  clean   coupling  veg_topk  clim_topk  "
        "veg_rho  clim_rho  penalty  pred_ratio  contrast_n"
    )
    for row in rows:
        print(
            f"{row['threshold']:<9.2f} "
            f"{row.get('clean_score', row.get('model_selection_score', 0.0)):<7.4f} "
            f"{row.get('veg_climate_coupling_topk_overlap', 0.0):<9.4f} "
            f"{row.get('veg_gradient_topk_overlap', 0.0):<9.4f} "
            f"{row.get('climate_gradient_topk_overlap', 0.0):<10.4f} "
            f"{row.get('veg_gradient_spearman', 0.0):<8.4f} "
            f"{row.get('climate_gradient_spearman', 0.0):<9.4f} "
            f"{row.get('spatial_penalty', 0.0):<8.4f} "
            f"{row['predicted_boundary_ratio']:<11.4f} "
            f"{row.get('boundary_contrast_norm', 0.0):<.4f}"
        )


def _mean_tracker(tracker: dict[str, list[float]]) -> dict[str, float]:
    """Average tracked scalar loss values."""
    return {
        name: float(sum(values) / max(len(values), 1))
        for name, values in tracker.items()
    }


def _full_map_eval_args(args: argparse.Namespace) -> argparse.Namespace:
    """Return a temporary full-map-lite validation namespace."""
    full_args = argparse.Namespace(**vars(args))
    full_args.patch_size = int(args.full_map_eval_patch_size)
    full_args.stride = int(args.full_map_eval_stride)
    full_args.merge_mode = str(args.full_map_eval_merge_mode)
    return full_args


def _build_stratified_ecotone_sampler(
    args: argparse.Namespace,
    grid: Any,
) -> StratifiedEcotoneSampler | None:
    """Build the optional pre-indexed ecotone sampler without silent fallback."""
    if not bool(getattr(args, "use_stratified_ecotone_sampler", True)):
        return None
    index_stride = int(getattr(args, "stratified_index_stride", None) or max(int(args.patch_size) // 2, 1))
    cache_dir_value = getattr(args, "stratified_cache_dir", None)
    cache_dir = Path(cache_dir_value) if cache_dir_value else None
    try:
        sampler = StratifiedEcotoneSampler.build_or_load(
            prior_paths=_ecotone_prior_paths(args),
            grid=grid,
            patch_size=int(args.patch_size),
            index_stride=index_stride,
            min_valid_ratio=float(args.min_valid_ratio),
            high_threshold=float(args.ecotone_high_threshold),
            tile_rows=int(getattr(args, "stratified_tile_rows", 4)),
            tile_cols=int(getattr(args, "stratified_tile_cols", 4)),
            cache_dir=cache_dir,
            rebuild=bool(getattr(args, "stratified_rebuild_index", False)),
            rng_seed=int(args.seed),
            curriculum_mode=str(getattr(args, "stratified_curriculum_mode", "p85_to_p75")),
            reliability_aware=bool(getattr(args, "use_reliability_aware_sampling", False)),
            spatially_balanced=bool(
                getattr(args, "use_spatially_balanced_sampling", True)
            ),
        )
    except Exception as exc:
        raise RuntimeError(
            "Stratified ecotone sampling was requested but its index could not be built. "
            "WS sampling must not silently degrade; fix the prior/index configuration first."
        ) from exc

    if bool(getattr(args, "use_ecotone_patch_filter", False)):
        sampler.configure_ecotone_candidate_filter(
            min_label_mean=float(args.min_ecotone_label_mean),
            max_label_mean=float(args.max_ecotone_label_mean),
            min_high_ratio=float(args.min_high_label_ratio),
            max_high_ratio=float(args.max_high_label_ratio),
        )

    summary = sampler.summary()
    cache_state = "loaded" if summary.get("cache_loaded") else "built"
    print(
        f"[{_timestamp()}]"
        "Stratified ecotone sampler "
        f"{cache_state}: candidates={summary['candidate_count']} "
        f"patch_size={summary['patch_size']} index_stride={index_stride} "
        f"curriculum={summary.get('curriculum_mode', getattr(args, 'stratified_curriculum_mode', 'p85_to_p75'))} "
        f"reliability_aware={summary.get('reliability_aware', False)} "
        f"build_time={summary['index_build_time_sec']:.2f}s "
        f"cache={summary.get('cache_path')}",
        flush=True,
    )
    return sampler


def _summarize_sampler_epoch(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-step sampler diagnostics into one epoch row."""
    numeric: dict[str, list[float]] = defaultdict(list)
    reason_counts: dict[str, int] = defaultdict(int)
    for row in rows:
        reason = row.get("sampler_accept_reason")
        if reason is not None:
            reason_counts[str(reason)] += 1
        for key, value in row.items():
            if not key.startswith("sampler_"):
                continue
            value = _json_value(value)
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                numeric[key].append(float(value))

    summed_keys = {
        "sampler_ecotone_accept_count",
        "sampler_fallback_count",
        "sampler_tile_relax_count",
    }
    summary: dict[str, Any] = {"sampler_reason_counts": dict(reason_counts)}
    for key, values in numeric.items():
        if key in summed_keys or key.startswith("sampler_requested_") or (
            key.startswith("sampler_bucket_") and key.endswith("_count")
        ):
            summary[key] = float(sum(values))
        else:
            summary[key] = float(sum(values) / max(len(values), 1))
    return summary


def run_train(args: argparse.Namespace) -> None:
    """Train random patches and validate with deterministic sliding windows."""
    args.run_id = str(getattr(args, "run_id", "") or run_id())
    validate_deep_training_budget(
        epochs=int(args.epochs),
        steps_per_epoch=args.steps_per_epoch,
        protocol_name=str(getattr(args, "experiment_protocol", "custom")),
        context="Proposed/ablation model",
    )
    if normalize_prior_variant(getattr(args, "ecotone_prior_variant", "L4")) == "L0":
        raise ValueError(
            "L0 is an LC-only shortcut diagnostic and cannot be used to train the main model. "
            "Inspect L0 only through the land-cover diagnostic artifacts."
        )
    if bool(args.use_heterogeneous_patch_filter):
        raise ValueError(
            "The legacy WorldCover-derived heterogeneous filter is excluded from paper training. "
            "Use the process-prior sampler configured by WS-* groups."
        )
    output_paths = _mkdirs(args.output_dir)
    _write_resolved_config(output_paths, args)
    device = _resolve_device(args.device)
    vegetation_loader, climate_loader, climate_stats = _build_training_loaders(args)
    use_ecotone_sampler = bool(args.use_ecotone_prior and args.use_ecotone_patch_filter)
    model = build_model(args, device)
    loss_fn = build_loss(args, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    train_log = output_paths["logs"] / "train_log.jsonl"
    val_log = output_paths["logs"] / "patch_val_metrics.jsonl"
    full_map_val_log = output_paths["logs"] / "full_map_val_metrics.jsonl"
    sampler_log = output_paths["logs"] / "sampler_log.jsonl"
    lc_patch_val_log = output_paths["landcover_diagnostics"] / "patch_val_metrics.jsonl"
    tb_logger = _make_tensorboard_logger(args)
    best_lc_diagnostic_f1 = float("-inf")
    best_selection_score = float("-inf")
    best_patch_selection_score = float("-inf")
    best_full_map_selection_score = float("-inf")
    best_full_map_lc_f1_score = float("-inf")
    best_full_map_lc_tolerant_f1_score = float("-inf")
    global_step = 0
    start_epoch = 1
    full_map_eval_interval = int(args.full_map_eval_interval_epochs)
    full_map_reference_cache: dict[str, Any] = {}
    print(f"[{_timestamp()}] Patch validation is monitoring only; it updates best_patch.pt for debugging.")
    if full_map_eval_interval > 0:
        print(
            f"[{_timestamp()}]"
            "Best checkpoint is selected by full-map threshold-sweep-lite "
            f"every {full_map_eval_interval} epoch(s) and on the final epoch."
        )
    else:
        print(f"[{_timestamp()}] Full-map model selection is disabled; best.pt will not be updated during training.")
    if args.checkpoint:
        checkpoint = _load_checkpoint(
            args.checkpoint,
            model=model,
            device=device,
            optimizer=optimizer,
        )
        global_step = int(checkpoint.get("global_step", 0))
        start_epoch = _resume_start_epoch(checkpoint, args)
        checkpoint_lc_diagnostics = (
            checkpoint.get("diagnostics", {}).get("landcover", {})
            if isinstance(checkpoint.get("diagnostics"), dict)
            else {}
        )
        best_lc_diagnostic_f1 = max(
            float(
                checkpoint_lc_diagnostics.get(
                    "best_f1",
                    checkpoint.get(
                        "best_lc_diagnostic_f1",
                        checkpoint.get("best_f1", float("-inf")),
                    ),
                )
            ),
            _best_score_from_log(full_map_val_log, metric_name="lc_diagnostic_f1"),
            _best_score_from_log(
                output_paths["metrics"] / "full_map_val_metrics.jsonl",
                metric_name="lc_diagnostic_f1",
            ),
        )
        trusted_clean_checkpoint = checkpoint.get("selection_protocol") == CHECKPOINT_SELECTION_PROTOCOL
        if not trusted_clean_checkpoint:
            print(
                f"[{_timestamp()}] Warning: resumed checkpoint predates the strict clean-selection protocol; "
                "legacy best-selection scalars are ignored and reconstructed only from explicit "
                "generalized_ecotone_clean_score log fields.",
                flush=True,
            )
        checkpoint_patch_score = (
            float(checkpoint.get("best_patch_selection_score", float("-inf")))
            if trusted_clean_checkpoint
            else float("-inf")
        )
        checkpoint_full_score = (
            float(checkpoint.get("best_full_map_selection_score", float("-inf")))
            if trusted_clean_checkpoint
            else float("-inf")
        )
        best_patch_selection_score = max(
            checkpoint_patch_score,
            _best_score_from_log(val_log, metric_name="generalized_ecotone_clean_score"),
        )
        best_full_map_selection_score = max(
            checkpoint_full_score,
            _best_score_from_log(full_map_val_log, metric_name="generalized_ecotone_clean_score"),
            _best_score_from_log(
                output_paths["metrics"] / "full_map_val_metrics.jsonl",
                metric_name="generalized_ecotone_clean_score",
            ),
        )
        best_full_map_lc_f1_score = float(
            checkpoint_lc_diagnostics.get(
                "best_full_map_f1",
                checkpoint.get(
                    "best_full_map_lc_f1_score",
                    checkpoint.get("best_full_map_f1_score", best_lc_diagnostic_f1),
                ),
            )
        )
        best_full_map_lc_tolerant_f1_score = float(
            checkpoint_lc_diagnostics.get(
                "best_full_map_tolerant_f1",
                checkpoint.get(
                    "best_full_map_lc_tolerant_f1_score",
                    checkpoint.get("best_full_map_tolerant_f1_score", float("-inf")),
                ),
            )
        )
        best_selection_score = best_full_map_selection_score
        print(
            f"[{_timestamp()}]"
            f"Resumed training from {args.checkpoint}: "
            f"checkpoint_epoch={checkpoint.get('epoch', 'unknown')} "
            f"global_step={global_step} next_epoch={start_epoch} "
            f"best_lc_diagnostic_f1={best_lc_diagnostic_f1:.4f} "
            f"best_selection={best_selection_score:.4f} "
            f"best_patch={best_patch_selection_score:.4f} "
            f"best_full_map={best_full_map_selection_score:.4f} "
            f"best_full_map_lc_f1={best_full_map_lc_f1_score:.4f} "
            f"best_full_map_lc_tolerant_f1={best_full_map_lc_tolerant_f1_score:.4f}"
        )
        if start_epoch > int(args.epochs):
            raise ValueError(
                f"Checkpoint already reached epoch {checkpoint.get('epoch', 'unknown')} "
                f"with global_step={global_step}. Set --epochs >= {start_epoch} to continue, "
                "or use a new --output-dir for a separate experiment."
            )
    vegetation_window_dataset = vegetation_loader.dataset
    climate_window_dataset = climate_loader.dataset
    stratified_sampler = (
        _build_stratified_ecotone_sampler(args, vegetation_window_dataset.grid)
        if use_ecotone_sampler
        else None
    )

    try:
        for epoch in range(start_epoch, int(args.epochs) + 1):
            model.train()
            tracker: dict[str, list[float]] = defaultdict(list)
            sampler_epoch_rows: list[dict[str, Any]] = []
            sampler_summary: dict[str, Any] | None = None
            full_row: dict[str, Any] | None = None
            full_metrics_all: dict[str, Any] | None = None
            full_threshold_rows_all: list[dict[str, Any]] | None = None
            epoch_validation_metadata: dict[str, Any] | None = None
            if use_ecotone_sampler:
                steps_this_epoch = int(args.steps_per_epoch or len(vegetation_loader))
                training_iterator: Iterable[Any] = range(steps_this_epoch)
            else:
                training_iterator = iter(vegetation_loader)
            for training_batch in training_iterator:
                sampler_diagnostics: dict[str, Any] = {"sampler_accept_reason": "random"}
                if use_ecotone_sampler:
                    if stratified_sampler is not None:
                        batch_windows, prior_batch, sampler_diagnostics = stratified_sampler.sample_batch(
                            batch_id=int(training_batch) + 1,
                            epoch=epoch,
                            total_epochs=int(args.epochs),
                            batch_size=int(args.batch_size),
                        )
                    else:
                        batch_windows, prior_batch, sampler_diagnostics = _sample_ecotone_training_batch(
                            args=args,
                            grid=vegetation_window_dataset.grid,
                        )
                    veg_batch = _vegetation_batch_for_windows(
                        args=args,
                        windows=batch_windows,
                        years=args.train_years,
                        dataset=vegetation_window_dataset,
                    )
                    landcover_batch = _landcover_batch_for_windows(args, batch_windows)
                elif landcover_training_loader is not None:
                    landcover_batch = training_batch
                    batch_windows = _windows_from_batch(landcover_batch)
                    veg_batch = _vegetation_batch_for_windows(
                        args=args,
                        windows=batch_windows,
                        years=args.train_years,
                        dataset=vegetation_window_dataset,
                    )
                else:
                    veg_batch = training_batch
                    batch_windows = _windows_from_batch(veg_batch)
                    landcover_batch = _landcover_batch_for_windows(args, batch_windows)
                if not use_ecotone_sampler:
                    prior_batch = _ecotone_prior_batch_for_windows(args, batch_windows) if args.use_ecotone_prior else {}
                climate_batch = _climate_batch_for_vegetation_windows(
                    args=args,
                    windows=batch_windows,
                    years=args.train_years,
                    climate_stats=climate_stats,
                    vegetation_grid=vegetation_window_dataset.grid,
                    dataset=climate_window_dataset,
                )
                vegetation, climate, landcover = _move_inputs(
                    veg_batch,
                    climate_batch,
                    landcover_batch,
                    device,
                )
                aligned_climate = climate_batch.get("aligned_climate")
                climate_target = (
                    aligned_climate.to(device=device, dtype=torch.float32)
                    if isinstance(aligned_climate, Tensor)
                    else climate
                )
                training_prior_batch = _perturb_ecotone_priors(prior_batch, args)
                ecotone_priors = _move_ecotone_priors(training_prior_batch, device)
                aligned_climate_validity = climate_batch["aligned_valid_mask"].to(device=device)
                vegetation, climate, climate_target, aligned_climate_validity = _apply_observation_month_dropout(
                    vegetation,
                    climate,
                    climate_target,
                    aligned_climate_validity,
                    float(getattr(args, "observation_month_dropout", 0.0)),
                )
                process_valid_mask, _, _ = _training_process_validity(
                    vegetation,
                    aligned_climate_validity,
                )
                outputs, loss, diagnostics = _loss_forward(
                    model,
                    loss_fn,
                    vegetation,
                    climate,
                    climate_target,
                    landcover,
                    climate_stats,
                    ecotone_priors=ecotone_priors,
                    process_valid_mask=process_valid_mask,
                    climate_valid_mask=aligned_climate_validity,
                )
                global_grad_norm = _optimizer_step(model, optimizer, loss, args.grad_max_norm)
                global_step += 1
                row = _diagnostic_row(
                    diagnostics=diagnostics,
                    loss=loss,
                    epoch=epoch,
                    step=global_step,
                    lr=optimizer.param_groups[0]["lr"],
                    boundary_logits=outputs["boundary_logits"],
                )
                row["global_grad_norm"] = global_grad_norm
                row.update(_process_fusion_stats(outputs))
                if bool(args.use_climate):
                    row["climate_encoder_grad_norm"] = _module_grad_norm(model.climate_encoder)
                if bool(args.use_physics_alignment) and isinstance(model.physics_alignment, nn.Module):
                    row["physics_alignment_grad_norm"] = _module_grad_norm(model.physics_alignment)
                row["run_id"] = args.run_id
                if training_prior_batch:
                    row.update(_ecotone_patch_stats_from_prior(training_prior_batch, args))
                row.update(sampler_diagnostics)
                sampler_epoch_rows.append(sampler_diagnostics)
                _append_jsonl(train_log, row)
                if global_step % max(int(args.log_interval), 1) == 0:
                    print(_format_row(row))
                if global_step % max(int(args.vis_interval), 1) == 0:
                    if tb_logger is not None and tb_logger.enabled:
                        tb_logger.log_scalars(step=global_step, metrics=row, prefix="train")
                    _maybe_log_debug_visuals(
                        args=args,
                        tb_logger=tb_logger,
                        prefix="train",
                        step=global_step,
                        outputs=outputs,
                        landcover=landcover,
                        vegetation=vegetation,
                        climate=climate_target,
                        climate_stats=climate_stats,
                        image_name=f"train_epoch_{epoch:03d}_step_{global_step:06d}.png",
                        overlay_name=f"train_patch_overlay_epoch_{epoch:03d}_step_{global_step:06d}.png",
                    )
                if int(args.checkpoint_interval) > 0 and global_step % int(args.checkpoint_interval) == 0:
                    _save_checkpoint(
                        output_paths["checkpoints"] / "latest_step.pt",
                        model=model,
                        optimizer=optimizer,
                        epoch=epoch,
                        global_step=global_step,
                        args=args,
                        climate_stats=climate_stats,
                        best_lc_diagnostic_f1=best_lc_diagnostic_f1,
                        best_selection_score=best_selection_score,
                        best_patch_selection_score=best_patch_selection_score,
                        best_full_map_selection_score=best_full_map_selection_score,
                        best_full_map_lc_f1_score=best_full_map_lc_f1_score,
                        best_full_map_lc_tolerant_f1_score=best_full_map_lc_tolerant_f1_score,
                    )
                    _cleanup_memory()
                for name, value in row.items():
                    if name in {"epoch", "step", "run_id"} or name.startswith("sampler_"):
                        continue
                    scalar = _json_value(value)
                    if (
                        isinstance(scalar, (int, float))
                        and not isinstance(scalar, bool)
                        and math.isfinite(float(scalar))
                    ):
                        tracker[name].append(float(scalar))
            train_means = _mean_tracker(tracker)
            if sampler_epoch_rows:
                sampler_summary = {
                    "epoch": epoch,
                    "global_step": global_step,
                    **_summarize_sampler_epoch(sampler_epoch_rows),
                }
                _append_jsonl(sampler_log, sampler_summary)
                sampler_metrics_path = output_paths["metrics"] / f"sampler_epoch_{epoch:03d}.json"
                sampler_metrics_path.write_text(
                    json.dumps(_json_value(sampler_summary), indent=2, ensure_ascii=True),
                    encoding="utf-8",
                )
            if args.epoch_val_mode == "none":
                print(
                    f"[{_timestamp()}]"
                    f"epoch={epoch} training_steps_completed={len(tracker.get('total_loss', []))} "
                    f"global_step={global_step}; skipped epoch validation."
                )
                metrics = {
                    "lc_diagnostic_precision": 0.0,
                    "lc_diagnostic_recall": 0.0,
                    "lc_diagnostic_f1": 0.0,
                    "lc_diagnostic_iou": 0.0,
                    "ecological_pearson": 0.0,
                    "ecological_spearman": 0.0,
                    "topk_overlap": 0.0,
                    "boundary_contrast": 0.0,
                }
                debug_sample = None
            elif args.epoch_val_mode == "sliding":
                print(
                    f"[{_timestamp()}]"
                    f"epoch={epoch} training_steps_completed={len(tracker.get('total_loss', []))} "
                    f"global_step={global_step}; running full sliding-window validation..."
                )
                metrics, _merged_probability, _dataset, debug_sample, _base_maps = evaluate_sliding_windows(
                    model=model,
                    args=args,
                    years=args.val_years,
                    climate_stats=climate_stats,
                    device=device,
                )
            else:
                print(
                    f"[{_timestamp()}]"
                    f"epoch={epoch} training_steps_completed={len(tracker.get('total_loss', []))} "
                    f"global_step={global_step}; running fast patch validation "
                    f"({int(args.val_max_batches)} batches)..."
                )
                metrics, _merged_probability, _dataset, debug_sample, _base_maps = evaluate_patch_batches(
                    model=model,
                    args=args,
                    years=args.val_years,
                    climate_stats=climate_stats,
                    device=device,
                )
            metrics.setdefault("lc_diagnostic_tolerant_precision", 0.0)
            metrics.setdefault("lc_diagnostic_tolerant_recall", 0.0)
            metrics.setdefault("lc_diagnostic_tolerant_f1", 0.0)
            metrics.setdefault("predicted_boundary_ratio", 0.0)
            metrics.setdefault("connected_components", 0.0)
            metrics.setdefault("small_component_ratio", 0.0)
            metrics.setdefault("mean_boundary_width", 0.0)
            if "model_selection_score" not in metrics:
                _add_model_selection_metrics(metrics, args)
            val_row = {
                "epoch": epoch,
                "step": global_step,
                "epoch_val_mode": args.epoch_val_mode,
                **publication_metric_row(metrics),
            }
            _append_jsonl(val_log, val_row)
            _append_jsonl(
                lc_patch_val_log,
                {
                    "epoch": epoch,
                    "step": global_step,
                    "epoch_val_mode": args.epoch_val_mode,
                    **landcover_diagnostic_row(metrics),
                },
            )
            if tb_logger is not None and tb_logger.enabled:
                tb_logger.log_scalars(step=global_step, metrics=val_row, prefix="validate")
            if debug_sample is not None:
                _maybe_log_debug_visuals(
                    args=args,
                    tb_logger=tb_logger,
                    prefix="validate",
                    step=global_step,
                    outputs={
                        "boundary_logits": debug_sample["boundary_logits"],
                        "z_all": debug_sample["z_all"],
                    },
                    landcover=debug_sample["landcover"],
                    vegetation=debug_sample["vegetation"],
                    climate=debug_sample["climate"],
                    climate_stats=climate_stats,
                    image_name=f"val_epoch_{epoch:03d}.png",
                    overlay_name=f"val_patch_overlay_epoch_{epoch:03d}_step_{global_step:06d}.png",
                    valid_mask=debug_sample.get("clean_valid_mask"),
                )
            print(
                f"[{_timestamp()}]"
                f"epoch={epoch} "
                f"train_total_loss={train_means.get('total_loss', float('nan')):.6f} "
                f"ecotone={train_means.get('ecotone_belt_loss', 0.0):.6f} "
                f"veg_grad={train_means.get('vegetation_gradient_loss', 0.0):.6f} "
                f"embed_grad={train_means.get('embedding_gradient_loss', 0.0):.6f} "
                f"physics={train_means.get('physics_gradient_loss', 0.0):.6f} "
                f"smooth={train_means.get('smoothness_loss', 0.0):.6f} "
                f"sparse={train_means.get('sparsity_loss', 0.0):.6f} "
                f"multi={train_means.get('multiscale_consistency_loss', 0.0):.6f}"
            )
            print(
                f"[{_timestamp()}]"
                f"  pearson={metrics['ecological_pearson']:.4f} "
                f"spearman={metrics['ecological_spearman']:.4f} "
                f"topk={metrics['topk_overlap']:.4f} "
                f"contrast={metrics['boundary_contrast']:.4f} "
                f"selection={metrics['model_selection_score']:.4f}"
            )
            if args.use_ecotone_prior:
                print(
                    f"[{_timestamp()}]"
                    f"  val_ecotone soft_iou={metrics.get('ecotone_soft_iou', 0.0):.4f} "
                    f"center_recall={metrics.get('ecotone_center_recall', 0.0):.4f} "
                    f"stable_fp={metrics.get('stable_region_false_positive_rate', 0.0):.4f} "
                    f"belt_ratio={metrics.get('predicted_belt_ratio', metrics.get('predicted_boundary_ratio', 0.0)):.4f} "
                    f"main_cc={metrics.get('main_component_ratio', 0.0):.4f} "
                    f"frag={metrics.get('fragmentation_index', 0.0):.4f}"
                )
            if "val_boundary_prob_mean" in metrics:
                print(
                    f"[{_timestamp()}]"
                    f"  val_diag prob_mean={metrics['val_boundary_prob_mean']:.4f} "
                    f"prob_max={metrics['val_boundary_prob_max']:.4f} "
                    f"valid_ratio={metrics['val_valid_ratio']:.4f} "
                    f"pred_ratio={metrics['predicted_boundary_ratio']:.4f} "
                    f"components={metrics['connected_components']:.1f} "
                    f"small_ratio={metrics['small_component_ratio']:.4f} "
                    f"width={metrics['mean_boundary_width']:.2f} "
                    f"spatial_penalty={metrics['spatial_penalty']:.4f} "
                    f"eco_max={metrics['val_ecological_target_max']:.4f} "
                    f"scanned={metrics['val_scanned_batches']:.0f} "
                    f"skipped={metrics['val_skipped_batches']:.0f}"
                )
                if args.use_ecotone_prior and "val_ecotone_label_mean" in metrics:
                    print(
                        f"[{_timestamp()}]"
                        f"  val_prior ecotone_label_mean={metrics['val_ecotone_label_mean']:.4f} "
                        f"ecotone_mask_valid={metrics['val_ecotone_mask_valid_ratio']:.4f}"
                    )
            current_selection_score = float(metrics["model_selection_score"])
            is_best_patch = current_selection_score >= best_patch_selection_score
            if is_best_patch:
                best_patch_selection_score = current_selection_score
            _write_epoch_validation_metrics(
                output_paths,
                epoch,
                val_row,
                is_best=is_best_patch,
                prefix="patch_val",
                best_filename="best_patch_metrics.json",
            )
            if is_best_patch:
                _save_checkpoint(
                    output_paths["checkpoints"] / "best_patch.pt",
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    global_step=global_step,
                    args=args,
                    climate_stats=climate_stats,
                    best_lc_diagnostic_f1=best_lc_diagnostic_f1,
                    best_selection_score=best_selection_score,
                    best_patch_selection_score=best_patch_selection_score,
                    best_full_map_selection_score=best_full_map_selection_score,
                    best_full_map_lc_f1_score=best_full_map_lc_f1_score,
                    best_full_map_lc_tolerant_f1_score=best_full_map_lc_tolerant_f1_score,
                )

            should_run_full_map = full_map_eval_interval > 0 and (
                epoch % full_map_eval_interval == 0 or epoch == int(args.epochs)
            )
            if should_run_full_map:
                full_args = _full_map_eval_args(args)
                print(
                    f"[{_timestamp()}]"
                    f"epoch={epoch} global_step={global_step}; running full-map threshold-sweep-lite "
                    f"(patch_size={full_args.patch_size}, stride={full_args.stride}, "
                    f"merge={full_args.merge_mode})..."
                )
                _full_metrics, full_probability, _full_dataset, _full_debug_sample, full_base_maps = (
                    evaluate_sliding_windows(
                        model=model,
                        args=full_args,
                        years=args.val_years,
                        climate_stats=climate_stats,
                        device=device,
                        reference_cache=full_map_reference_cache,
                    )
                )
                full_rows = _threshold_sweep_rows_from_maps(full_args, full_probability, full_base_maps)
                best_full_f1, best_full_tolerant, best_full_selection = _best_threshold_rows(
                    full_rows,
                    main_probability_threshold=float(full_args.boundary_threshold),
                )
                best_lc_diagnostic_f1 = max(
                    best_lc_diagnostic_f1,
                    float(best_full_f1["lc_diagnostic_f1"]),
                )
                full_metrics_all = dict(best_full_selection)
                full_threshold_rows_all = [dict(row) for row in full_rows]
                sweep_path = _write_full_map_lite_sweep_metrics(
                    output_paths=output_paths,
                    epoch=epoch,
                    global_step=global_step,
                    rows=full_rows,
                    best_lc_f1=best_full_f1,
                    best_lc_tolerant_f1=best_full_tolerant,
                    best_selection=best_full_selection,
                )
                full_row = {
                    "epoch": epoch,
                    "step": global_step,
                    "epoch_val_mode": "full_map_threshold_sweep_lite",
                    "full_map_patch_size": int(full_args.patch_size),
                    "full_map_stride": int(full_args.stride),
                    "full_map_merge_mode": str(full_args.merge_mode),
                    "selected_threshold": float(best_full_selection["threshold"]),
                    "sweep_metrics_path": str(sweep_path),
                    **publication_metric_row(best_full_selection),
                }
                _append_jsonl(full_map_val_log, full_row)
                full_score = float(best_full_selection["model_selection_score"])
                full_f1_score = float(best_full_f1["lc_diagnostic_f1"])
                full_tolerant_score = float(best_full_tolerant["lc_diagnostic_tolerant_f1"])
                selection_metadata = _full_map_checkpoint_metadata(
                    criterion="model_selection_score",
                    epoch=epoch,
                    global_step=global_step,
                    best_row=best_full_selection,
                    rows=full_rows,
                    full_args=full_args,
                    sweep_path=sweep_path,
                )
                epoch_validation_metadata = selection_metadata
                is_best_full_map = full_score >= best_full_map_selection_score
                if is_best_full_map:
                    best_full_map_selection_score = full_score
                    best_selection_score = full_score
                is_best_full_map_f1 = full_f1_score >= best_full_map_lc_f1_score
                if is_best_full_map_f1:
                    best_full_map_lc_f1_score = full_f1_score
                is_best_full_map_tolerant = (
                    full_tolerant_score >= best_full_map_lc_tolerant_f1_score
                )
                if is_best_full_map_tolerant:
                    best_full_map_lc_tolerant_f1_score = full_tolerant_score
                _write_epoch_validation_metrics(
                    output_paths,
                    epoch,
                    full_row,
                    is_best=is_best_full_map,
                    prefix="full_map_val",
                    best_filename="best_full_map_metrics.json",
                )
                if is_best_full_map:
                    (output_paths["metrics"] / "best_metrics.json").write_text(
                        json.dumps(_json_value(full_row), indent=2, sort_keys=True),
                        encoding="utf-8",
                    )
                if is_best_full_map_f1:
                    (output_paths["landcover_diagnostics"] / "best_lc_f1_metrics.json").write_text(
                        json.dumps(
                            _json_value(
                                {
                                    **full_row,
                                    "selection_criterion": "lc_diagnostic_f1",
                                    **landcover_diagnostic_row(best_full_f1),
                                }
                            ),
                            indent=2,
                            sort_keys=True,
                        ),
                        encoding="utf-8",
                    )
                if is_best_full_map_tolerant:
                    (output_paths["landcover_diagnostics"] / "best_lc_tolerant_f1_metrics.json").write_text(
                        json.dumps(
                            _json_value(
                                {
                                    **full_row,
                                    "selection_criterion": "lc_diagnostic_tolerant_f1",
                                    **landcover_diagnostic_row(best_full_tolerant),
                                }
                            ),
                            indent=2,
                            sort_keys=True,
                        ),
                        encoding="utf-8",
                    )
                print(
                    f"[{_timestamp()}]"
                    f"  full_map selection={full_score:.4f} "
                    f"threshold={best_full_selection['threshold']:.2f} "
                    f"soft_iou={best_full_selection.get('ecotone_soft_iou', 0.0):.4f} "
                    f"center_recall={best_full_selection.get('ecotone_center_recall', 0.0):.4f} "
                    f"stable_fp={best_full_selection.get('stable_region_false_positive_rate', 0.0):.4f} "
                    f"belt_ratio={best_full_selection.get('predicted_belt_ratio', best_full_selection.get('predicted_boundary_ratio', 0.0)):.4f} "
                    f"main_cc={best_full_selection.get('main_component_ratio', 0.0):.4f} "
                    f"frag={best_full_selection.get('fragmentation_index', 0.0):.4f}"
                )
                if is_best_full_map:
                    for checkpoint_name in ("best_full_map_selection.pt", "best_full_map.pt", "best.pt"):
                        _save_checkpoint(
                            output_paths["checkpoints"] / checkpoint_name,
                            model=model,
                            optimizer=optimizer,
                            epoch=epoch,
                            global_step=global_step,
                            args=args,
                            climate_stats=climate_stats,
                            best_lc_diagnostic_f1=best_lc_diagnostic_f1,
                            best_selection_score=best_selection_score,
                            best_patch_selection_score=best_patch_selection_score,
                            best_full_map_selection_score=best_full_map_selection_score,
                            best_full_map_lc_f1_score=best_full_map_lc_f1_score,
                            best_full_map_lc_tolerant_f1_score=best_full_map_lc_tolerant_f1_score,
                            validation_metadata=selection_metadata,
                        )
                del _full_metrics, full_probability, _full_dataset, _full_debug_sample, full_base_maps
                _cleanup_memory()
            complete_metrics_path = output_paths["metrics"] / f"epoch_{epoch:03d}_complete.json"
            complete_metrics_payload = {
                "created_at": created_at(),
                "epoch": int(epoch),
                "step": int(global_step),
                "training": {
                    "steps_completed": int(len(tracker.get("total_loss", []))),
                    **train_means,
                },
                "patch_validation": {
                    "summary": val_row,
                    "all_metrics": metrics,
                },
                "full_map_validation": (
                    None
                    if full_row is None
                    else {
                        "summary": full_row,
                        "all_metrics": full_metrics_all,
                        "threshold_sweep_rows": full_threshold_rows_all,
                    }
                ),
                "sampler": sampler_summary,
                "model_selection": {
                    "primary_metric": str(args.model_selection_primary_metric),
                    "best_patch_score_so_far": float(best_patch_selection_score),
                    "best_full_map_score_so_far": float(best_full_map_selection_score),
                },
            }
            complete_metrics_path.write_text(
                json.dumps(_json_value(complete_metrics_payload), indent=2, sort_keys=True),
                encoding="utf-8",
            )
            epoch_checkpoint_metadata = {
                "complete_metrics_path": str(complete_metrics_path),
                "patch_validation": val_row,
                "full_map_validation": full_row,
                "full_map_selection": epoch_validation_metadata,
            }
            _save_checkpoint(
                output_paths["checkpoints"] / f"epoch_{epoch:03d}.pt",
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                global_step=global_step,
                args=args,
                climate_stats=climate_stats,
                best_lc_diagnostic_f1=best_lc_diagnostic_f1,
                best_selection_score=best_selection_score,
                best_patch_selection_score=best_patch_selection_score,
                best_full_map_selection_score=best_full_map_selection_score,
                best_full_map_lc_f1_score=best_full_map_lc_f1_score,
                best_full_map_lc_tolerant_f1_score=best_full_map_lc_tolerant_f1_score,
                validation_metadata=epoch_checkpoint_metadata,
            )
            _save_checkpoint(
                output_paths["checkpoints"] / "last.pt",
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                global_step=global_step,
                args=args,
                climate_stats=climate_stats,
                best_lc_diagnostic_f1=best_lc_diagnostic_f1,
                best_selection_score=best_selection_score,
                best_patch_selection_score=best_patch_selection_score,
                best_full_map_selection_score=best_full_map_selection_score,
                best_full_map_lc_f1_score=best_full_map_lc_f1_score,
                best_full_map_lc_tolerant_f1_score=best_full_map_lc_tolerant_f1_score,
            )
            _save_checkpoint(
                output_paths["checkpoints"] / "latest_step.pt",
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                global_step=global_step,
                args=args,
                climate_stats=climate_stats,
                best_lc_diagnostic_f1=best_lc_diagnostic_f1,
                best_selection_score=best_selection_score,
                best_patch_selection_score=best_patch_selection_score,
                best_full_map_selection_score=best_full_map_selection_score,
                best_full_map_lc_f1_score=best_full_map_lc_f1_score,
                best_full_map_lc_tolerant_f1_score=best_full_map_lc_tolerant_f1_score,
            )
            _cleanup_memory()
        completion_path = _write_training_completion(
            output_paths,
            args,
            global_step=global_step,
        )
        print(f"[{_timestamp()}] Saved training completion proof: {completion_path}")
    finally:
        _export_training_plot_tables(output_paths, run_identifier=args.run_id)
        if tb_logger is not None:
            tb_logger.close()


def run_threshold_sweep(
    args: argparse.Namespace,
    *,
    precomputed_evaluation: tuple[
        dict[str, Any],
        Tensor,
        Any,
        dict[str, Tensor],
    ]
    | None = None,
) -> None:
    """Run or reuse one full-map prediction and evaluate multiple thresholds."""
    if not args.checkpoint:
        raise ValueError("--checkpoint is required for threshold-sweep mode.")
    years = args.years or list(args.val_years or DEFAULT_VAL_YEARS)
    freezes_final_test = _is_validation_threshold_selection(args, years)
    flat_predictions = bool(args.checkpoint and not _output_dir_was_explicit(args))
    _prepare_validation_output_args(args)
    output_paths = _threshold_sweep_paths(args.output_dir, flat_predictions=flat_predictions)
    frozen_path = _frozen_final_test_path(output_paths)
    if freezes_final_test and frozen_path.exists():
        raise FileExistsError(
            f"Frozen final-test manifest already exists: {frozen_path}. "
            "Do not re-select after freezing; use a new output directory for a new experiment."
        )
    _write_resolved_config(output_paths, args)
    if precomputed_evaluation is None:
        device = _resolve_device(args.device)
        model = build_model(args, device)
        checkpoint = _load_checkpoint(args.checkpoint, model=model, device=device)
        climate_stats = checkpoint.get("climate_stats")
        if climate_stats is None:
            raise KeyError("Threshold sweep checkpoint has no climate_stats.")
        metrics, merged_probability, vegetation_dataset, _debug_sample, base_maps = evaluate_sliding_windows(
            model=model,
            args=args,
            years=years,
            climate_stats=climate_stats,
            device=device,
        )
        del metrics
    else:
        checkpoint, merged_probability, vegetation_dataset, base_maps = precomputed_evaluation

    rows = _threshold_sweep_rows_from_maps(args, merged_probability, base_maps)
    best_f1, best_tolerant, best_selection = _best_threshold_rows(
        rows,
        main_probability_threshold=float(args.boundary_threshold),
    )
    json_path, csv_path = _write_threshold_sweep_outputs(output_paths, args.city, rows)
    selected_path = _write_selected_thresholds(output_paths, best_f1, best_tolerant, best_selection)
    frozen_manifest_path: Path | None = None
    if freezes_final_test:
        frozen_manifest_path = _write_frozen_final_test_manifest(
            path=frozen_path,
            args=args,
            checkpoint_path=args.checkpoint,
            checkpoint=checkpoint,
            selection_years=years,
            best_selection=best_selection,
        )
    quality_target = _clean_probability_target_from_base_maps(base_maps)
    probability_quality = probability_quality_metrics(
        probability=merged_probability,
        ecological_target=quality_target,
        valid_mask=base_maps["clean_valid_mask"],
    )
    probability_quality_json = output_paths["metrics"] / "probability_quality.json"
    probability_quality_csv = output_paths["metrics"] / "probability_quality.csv"
    probability_quality_payload = {"created_at": created_at(), **probability_quality}
    probability_quality_json.write_text(
        json.dumps(_json_value(probability_quality_payload), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    with probability_quality_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(probability_quality_payload.keys()))
        writer.writeheader()
        writer.writerow(probability_quality_payload)

    export_probability = _mask_probability_to_clean_domain(
        merged_probability,
        base_maps["clean_valid_mask"],
    )
    probability_npy = output_paths["predictions"] / f"{args.city}_boundary_prob.npy"
    np.save(probability_npy, export_probability.numpy().astype("float32"))
    heatmap_png = output_paths["predictions"] / f"{args.city}_boundary_prob.png"
    save_boundary_heatmap(
        output_path=heatmap_png,
        boundary_prob=export_probability,
        title=f"{args.city} boundary probability",
    )
    save_boundary_heatmap(
        output_path=output_paths["predictions"] / "boundary_prob.png",
        boundary_prob=export_probability,
        title=f"{args.city} boundary probability",
    )
    _write_probability_tif(
        output_paths["predictions"] / f"{args.city}_boundary_prob.tif",
        probability=export_probability,
        vegetation_dataset=vegetation_dataset,
    )

    _print_threshold_sweep(rows)
    print(
        f"[{_timestamp()}]"
        f"Recommended display threshold: {best_selection['threshold']:.2f} "
        f"display_score={best_selection.get('display_threshold_score', 0.0):.4f} "
        f"continuous_clean_score={best_selection['model_selection_score']:.4f}"
    )
    print(f"[{_timestamp()}] Saved threshold sweep JSON: {json_path}")
    print(f"[{_timestamp()}] Saved threshold sweep CSV: {csv_path}")
    print(f"[{_timestamp()}] Saved selected thresholds: {selected_path}")
    print(
        f"[{_timestamp()}] Saved LC-only F1/Tol-F1 diagnostics separately under: "
        f"{output_paths['landcover_diagnostics']}"
    )
    if frozen_manifest_path is not None:
        print(f"[{_timestamp()}] Frozen 2025 final-test manifest: {frozen_manifest_path}")
    print(f"[{_timestamp()}] Saved probability quality JSON: {probability_quality_json}")
    print(f"[{_timestamp()}] Saved probability quality CSV: {probability_quality_csv}")
    print(f"[{_timestamp()}] Saved boundary probability: {probability_npy}")
    print(f"[{_timestamp()}] Saved boundary probability PNG: {heatmap_png}")


def _checkpoint_epoch_sort_key(path: Path) -> tuple[int, str]:
    """Sort epoch_NNN checkpoints numerically, with a stable filename fallback."""
    suffix = path.stem.rsplit("_", 1)[-1]
    try:
        epoch = int(suffix)
    except ValueError:
        epoch = 1_000_000_000
    return epoch, path.name


def run_reselect_checkpoint(args: argparse.Namespace) -> None:
    """Re-evaluate epoch checkpoints on 2024 and freeze the best clean-score model."""
    if not args.checkpoint_dir:
        raise ValueError("--checkpoint-dir is required for reselect-checkpoint mode.")
    checkpoint_dir = Path(args.checkpoint_dir)
    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {checkpoint_dir}")
    candidates = sorted(
        (path for path in checkpoint_dir.glob(str(args.checkpoint_glob)) if path.is_file()),
        key=_checkpoint_epoch_sort_key,
    )
    if not candidates:
        raise FileNotFoundError(
            f"No checkpoints matched {args.checkpoint_glob!r} under {checkpoint_dir}."
        )
    years = args.years or list(args.val_years or DEFAULT_VAL_YEARS)
    if not _is_validation_threshold_selection(args, years):
        raise ValueError(
            "Checkpoint reselection must use exactly val_years and must never use final-test years."
        )

    _prepare_validation_output_args(args)
    output_paths = _mkdirs(args.output_dir)
    frozen_path = _frozen_final_test_path(output_paths)
    if frozen_path.exists():
        raise FileExistsError(
            f"Frozen final-test manifest already exists: {frozen_path}. "
            "Use a new output directory for metric-version reselection."
        )
    device = _resolve_device(args.device)
    model = build_model(args, device)
    records: list[dict[str, Any]] = []
    best_evaluation: tuple[dict[str, Any], Tensor, Any, dict[str, Tensor]] | None = None
    best_key: tuple[float, int] | None = None
    for index, checkpoint_path in enumerate(candidates, start=1):
        print(
            f"[{_timestamp()}] Reselecting checkpoint {index}/{len(candidates)}: "
            f"{checkpoint_path}",
            flush=True,
        )
        checkpoint = _load_checkpoint(checkpoint_path, model=model, device=device)
        climate_stats = checkpoint.get("climate_stats")
        if climate_stats is None:
            raise KeyError(f"Checkpoint has no climate_stats: {checkpoint_path}")
        _metrics, merged_probability, vegetation_dataset, _debug, base_maps = evaluate_sliding_windows(
            model=model,
            args=args,
            years=years,
            climate_stats=climate_stats,
            device=device,
        )
        del _metrics, _debug
        rows = _threshold_sweep_rows_from_maps(
            args,
            merged_probability,
            base_maps,
            thresholds=[float(args.boundary_threshold)],
        )
        selected_row = rows[0]
        record = {
            "checkpoint": str(checkpoint_path.resolve()),
            "checkpoint_sha256": _sha256_file(checkpoint_path),
            "epoch": int(checkpoint.get("epoch", _checkpoint_epoch_sort_key(checkpoint_path)[0])),
            "global_step": int(checkpoint.get("global_step", 0) or 0),
            "validation_years": [int(year) for year in years],
            "clean_score_version": CLEAN_SCORE_VERSION,
            "generalized_ecotone_clean_score": float(
                selected_row["generalized_ecotone_clean_score"]
            ),
            "morphology_quality_score": float(
                selected_row["morphology_quality_score"]
            ),
            "process_rank_score": float(selected_row["process_rank_score"]),
            "process_topk_score": float(selected_row["process_topk_score"]),
            "process_monotonicity_score": float(
                selected_row["process_monotonicity_score"]
            ),
            "process_contrast_score": float(selected_row["process_contrast_score"]),
            "clean_probability_score": float(selected_row["clean_probability_score"]),
            "multiscale_small_component_ratio_mean": float(
                selected_row["multiscale_small_component_ratio_mean"]
            ),
            "multiscale_mean_boundary_width": float(
                selected_row["multiscale_mean_boundary_width"]
            ),
            "predicted_boundary_ratio": float(
                selected_row["predicted_boundary_ratio"]
            ),
            "small_component_ratio": float(selected_row["small_component_ratio"]),
            "connected_components": float(selected_row["connected_components"]),
        }
        records.append(record)
        candidate_key = (
            float(record["generalized_ecotone_clean_score"]),
            -int(record["epoch"]),
        )
        if best_key is None or candidate_key > best_key:
            best_evaluation = (
                checkpoint,
                merged_probability,
                vegetation_dataset,
                base_maps,
            )
            best_key = candidate_key
        else:
            del checkpoint, merged_probability, vegetation_dataset, base_maps
        print(
            f"[{_timestamp()}] epoch={record['epoch']} "
            f"clean={record['generalized_ecotone_clean_score']:.6f} "
            f"morphology={record['morphology_quality_score']:.6f}",
            flush=True,
        )
        del rows, selected_row
        _cleanup_memory()

    selected = max(
        records,
        key=lambda row: (
            float(row["generalized_ecotone_clean_score"]),
            -int(row["epoch"]),
        ),
    )
    reselection_json = output_paths["metrics"] / "checkpoint_reselection.json"
    reselection_csv = output_paths["metrics"] / "checkpoint_reselection.csv"
    reselection_payload = {
        "created_at": created_at(),
        "clean_score_version": CLEAN_SCORE_VERSION,
        "selection_split": "validation",
        "selection_years": [int(year) for year in years],
        "criterion": "generalized_ecotone_clean_score",
        "selected": selected,
        "candidates": records,
    }
    reselection_json.write_text(
        json.dumps(_json_value(reselection_payload), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    with reselection_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    args.checkpoint = str(selected["checkpoint"])
    args.checkpoint_reselection_path = str(reselection_json.resolve())
    print(
        f"[{_timestamp()}] Selected epoch={selected['epoch']} checkpoint={args.checkpoint} "
        f"clean={selected['generalized_ecotone_clean_score']:.6f}",
        flush=True,
    )
    del model
    _cleanup_memory()
    if best_evaluation is None:
        raise RuntimeError("Checkpoint reselection did not retain a best validation result.")
    run_threshold_sweep(args, precomputed_evaluation=best_evaluation)


def run_final_test(args: argparse.Namespace) -> None:
    """Evaluate the frozen checkpoint once on test_years at one validation-selected threshold."""
    manifest = _apply_frozen_final_test_args(args)
    manifest_path = Path(args.frozen_evaluation).resolve()
    receipt_path, lock_path = _acquire_final_test_lock(manifest_path)
    try:
        _prepare_validation_output_args(args)
        output_paths = _mkdirs(args.output_dir)
        result_json = output_paths["metrics"] / "final_test_metrics.json"
        result_csv = output_paths["metrics"] / "final_test_metrics.csv"
        if result_json.exists() or result_csv.exists():
            raise FileExistsError(
                f"Final-test metrics already exist under {output_paths['metrics']}; refusing to overwrite them."
            )
        _write_resolved_config(output_paths, args)

        device = _resolve_device(args.device)
        model = build_model(args, device)
        checkpoint = _load_checkpoint(args.checkpoint, model=model, device=device)
        climate_stats = checkpoint.get("climate_stats")
        if climate_stats is None:
            raise KeyError("Frozen final-test checkpoint has no climate_stats.")

        test_years = _normalized_years(args.years, name="final-test years")
        expected_test_years = _normalized_years(manifest["final_test"]["years"], name="manifest test years")
        if test_years != expected_test_years:
            raise ValueError(
                f"Final-test years changed after freezing: expected {expected_test_years}, got {test_years}."
            )
        _metrics, merged_probability, vegetation_dataset, _debug_sample, base_maps = evaluate_sliding_windows(
            model=model,
            args=args,
            years=test_years,
            climate_stats=climate_stats,
            device=device,
        )
        del _metrics

        frozen_threshold = float(manifest["selection"]["threshold"])
        rows = _threshold_sweep_rows_from_maps(
            args,
            merged_probability,
            base_maps,
            thresholds=[frozen_threshold],
        )
        if len(rows) != 1 or float(rows[0]["threshold"]) != frozen_threshold:
            raise RuntimeError("Final test must produce exactly one row at the frozen validation threshold.")
        final_metrics = rows[0]
        publication_final_metrics = publication_metric_row(final_metrics)
        quality_target = _clean_probability_target_from_base_maps(base_maps)
        probability_quality = probability_quality_metrics(
            probability=merged_probability,
            ecological_target=quality_target,
            valid_mask=base_maps["clean_valid_mask"],
        )
        result_payload = {
            "schema_version": "ecoregion.final_test/v1",
            "artifact_type": "final_test_result",
            "created_at": created_at(),
            "status": "complete",
            "evaluation_role": "final_test_only",
            "years": test_years,
            "threshold": frozen_threshold,
            "checkpoint": manifest["checkpoint"],
            "frozen_manifest": str(manifest_path),
            "frozen_manifest_sha256": _sha256_file(manifest_path),
            "run": {
                "family": "proposed",
                "method": "ecological_boundary_pipeline",
                "ablation_group": getattr(args, "ablation_group", None),
                "seed": int(args.seed),
                "city": str(args.city),
                "source_city": str(getattr(args, "source_city", args.city)),
                "target_city": str(getattr(args, "target_city", args.city)),
                "is_cross_region": bool(
                    getattr(args, "is_cross_region", False)
                ),
            },
            "protocol": {
                "name": str(getattr(args, "experiment_protocol", "custom")),
                "selected_checkpoint_optimizer_step": manifest.get("checkpoint", {}).get("global_step"),
                "training_budget": training_budget_record(
                    args,
                    family="proposed",
                    actual_optimizer_steps=(
                        manifest.get("training_completion", {})
                        .get("training_budget", {})
                        .get("actual_optimizer_steps")
                    ),
                ),
                "train_years": [int(year) for year in args.train_years],
                "validation_years": [int(year) for year in args.val_years],
                "test_years": test_years,
                "target": str(getattr(args, "ecotone_prior_variant", "L4")),
            },
            "metrics": _json_value(publication_final_metrics),
            "probability_quality": _json_value(probability_quality),
            "diagnostics": {
                "landcover": str(output_paths["landcover_diagnostics"].resolve()),
            },
        }
        result_json.write_text(json.dumps(result_payload, indent=2, sort_keys=True), encoding="utf-8")
        with result_csv.open("w", newline="", encoding="utf-8") as handle:
            csv_row = {"created_at": result_payload["created_at"], **publication_final_metrics}
            writer = csv.DictWriter(handle, fieldnames=list(csv_row.keys()))
            writer.writeheader()
            writer.writerow(csv_row)
        write_table_bundle(
            output_dir=output_paths["landcover_diagnostics"],
            stem="final_test_lc_diagnostics",
            rows=[landcover_diagnostic_row(final_metrics)],
            artifact_type="landcover_final_test_diagnostic",
            metadata={
                "split": "test",
                "years": test_years,
                "target_source": "vegetation_filtered_worldcover_boundary",
                "paper_table_eligible": False,
            },
        )
        canonical_result_path = write_final_test_artifact(
            output_paths=output_paths,
            run=result_payload["run"],
            protocol=result_payload["protocol"],
            selection={
                "threshold": frozen_threshold,
                "selected_on": "validation",
                "criterion": "predefined_boundary_threshold",
                "role": "frozen_binary_display",
            },
            metrics=publication_final_metrics,
            probability_quality=probability_quality,
            artifacts={"legacy_result": str(result_json.resolve())},
        )

        receipt_payload = {
            "status": "complete",
            "completed_at": _timestamp(),
            "frozen_manifest": str(manifest_path),
            "frozen_manifest_sha256": _sha256_file(manifest_path),
            "checkpoint_sha256": manifest["checkpoint"]["sha256"],
            "years": test_years,
            "threshold": frozen_threshold,
            "result_json": str(result_json.resolve()),
            "result_json_sha256": _sha256_file(result_json),
        }
        temporary_receipt = receipt_path.with_suffix(".tmp")
        temporary_receipt.write_text(
            json.dumps(receipt_payload, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        temporary_receipt.replace(receipt_path)

        export_probability = _mask_probability_to_clean_domain(
            merged_probability,
            base_maps["clean_valid_mask"],
        )
        year_tag = "-".join(str(year) for year in test_years)
        probability_npy = output_paths["predictions"] / f"{args.city}_{year_tag}_boundary_prob.npy"
        np.save(probability_npy, export_probability.numpy().astype("float32"))
        heatmap_png = output_paths["predictions"] / f"{args.city}_{year_tag}_boundary_prob.png"
        save_boundary_heatmap(
            output_path=heatmap_png,
            boundary_prob=export_probability,
            title=f"{args.city} {year_tag} frozen final-test boundary probability",
        )
        _write_probability_tif(
            output_paths["predictions"] / f"{args.city}_{year_tag}_boundary_prob.tif",
            probability=export_probability,
            vegetation_dataset=vegetation_dataset,
        )

        print(
            f"[{_timestamp()}] Final test complete: years={test_years}, "
            f"threshold={frozen_threshold:.6f}, "
            f"clean_score={float(final_metrics['model_selection_score']):.4f}"
        )
        print(f"[{_timestamp()}] Saved immutable final-test receipt: {receipt_path}")
        print(f"[{_timestamp()}] Saved final-test metrics: {result_json}")
        print(f"[{_timestamp()}] Saved canonical plotting result: {canonical_result_path}")
        print(f"[{_timestamp()}] Saved final-test probability: {probability_npy}")
    finally:
        lock_path.unlink(missing_ok=True)


def _synchronize_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _efficiency_inputs(
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Create one reproducible synthetic batch with the model's real tensor contract."""
    batch_size = max(int(args.profile_batch_size), 1)
    time_steps = (
        max(int(args.profile_time_steps), 1)
        if args.profile_time_steps is not None
        else max(12 * len(args.train_years or DEFAULT_TRAIN_YEARS), 1)
    )
    if bool(args.use_physics_alignment) and bool(args.use_lagged_physics) and time_steps <= 2:
        raise ValueError(
            "--profile-time-steps must be at least 3 when physics alignment uses "
            "the configured 0-2 month lag descriptors."
        )
    height = max(int(args.patch_size), 1)
    width = height
    climate_height = max(int(args.climate_patch_size), 1)
    climate_width = climate_height
    generator = torch.Generator(device="cpu").manual_seed(int(args.seed))
    vegetation = torch.randn(
        (batch_size, time_steps, len(VEGETATION_FEATURE_ORDER), height, width),
        generator=generator,
        dtype=torch.float32,
    )
    # Keep QA channels inside their expected semantic ranges.
    vegetation[:, :, VEGETATION_FEATURE_ORDER.index("VALID_OBS_COUNT")] = 1.0
    vegetation[:, :, VEGETATION_FEATURE_ORDER.index("FILL_METHOD")] = 0.0
    vegetation[:, :, VEGETATION_FEATURE_ORDER.index("TEMPORAL_GAP_LENGTH")] = 0.0
    vegetation[:, :, VEGETATION_FEATURE_ORDER.index("MASK_REASON")] = 0.0
    climate = torch.randn(
        (batch_size, time_steps, 6, climate_height, climate_width),
        generator=generator,
        dtype=torch.float32,
    )
    process_climate = torch.randn(
        (batch_size, time_steps, 6, height, width),
        generator=generator,
        dtype=torch.float32,
    )
    landcover = torch.randint(
        0,
        13,
        (batch_size, height, width),
        generator=generator,
        dtype=torch.long,
    )
    climate_validity = torch.ones(
        (batch_size, time_steps, 6, climate_height, climate_width),
        dtype=torch.bool,
    )
    process_validity = torch.ones(
        (batch_size, time_steps, 6, height, width),
        dtype=torch.bool,
    )
    return (
        vegetation.to(device),
        climate.to(device),
        landcover.to(device),
        climate_validity.to(device),
        process_climate.to(device),
        process_validity.to(device),
    )


def _time_full_map_inference(
    *,
    model: EcologicalBoundaryPipeline,
    args: argparse.Namespace,
    years: Sequence[int],
    climate_stats: dict[str, dict[str, float]],
    device: torch.device,
) -> dict[str, Any]:
    """Time the common end-to-end map inference path without metric targets."""
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    _synchronize_device(device)
    started = time.perf_counter()
    vegetation_loader, landcover_loader, climate_loader, _windows, grid = _build_eval_loaders(
        args=args,
        years=years,
        climate_stats=climate_stats,
    )
    probability_patches: list[Tensor] = []
    used_windows: list[dict[str, int]] = []
    model.eval()
    with torch.inference_mode():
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
            vegetation, climate, landcover = _move_inputs(
                veg_batch,
                climate_batch,
                landcover_batch,
                device,
            )
            climate_validity = climate_batch["aligned_valid_mask"].to(device=device)
            aligned_climate = climate_batch["aligned_climate"].to(
                device=device,
                dtype=torch.float32,
            )
            (
                encoder_climate,
                encoder_validity,
                process_climate,
                process_validity,
            ) = _co_registered_climate_inputs(
                aligned_climate,
                climate_validity,
                encoder_size=tuple(climate.shape[-2:]),
            )
            outputs = model(
                veg=vegetation,
                climate=encoder_climate,
                landcover=landcover,
                climate_stats=climate_stats,
                climate_valid_mask=encoder_validity,
                process_climate=process_climate,
                process_climate_valid_mask=process_validity,
            )
            probability = torch.sigmoid(outputs["boundary_logits"]).detach().cpu()
            for index, window in enumerate(batch_windows):
                probability_patches.append(probability[index])
                used_windows.append(window)
    merged = merge_sliding_window_predictions(
        predictions=probability_patches,
        windows=used_windows,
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
        "full_map_timing_scope": "data_loading+model_input_pipeline+model_forward+sliding_merge",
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
    """Measure publication-table efficiency statistics for the resolved model."""
    warmup = max(int(args.profile_warmup), 0)
    iterations = int(args.profile_iterations)
    if iterations <= 0:
        raise ValueError("profile_iterations must be positive.")
    output_paths = _mkdirs(args.output_dir)
    _write_resolved_config(output_paths, args)
    device = _resolve_device(args.device)
    model = build_model(args, device)
    climate_stats: dict[str, dict[str, float]] | None = None
    if args.checkpoint:
        checkpoint = _load_checkpoint(args.checkpoint, model=model, device=device)
        climate_stats = checkpoint.get("climate_stats")
    model.eval()
    (
        vegetation,
        climate,
        landcover,
        climate_validity,
        process_climate,
        process_validity,
    ) = _efficiency_inputs(args, device)

    def forward_once() -> dict[str, Tensor]:
        return model(
            veg=vegetation,
            climate=climate,
            landcover=landcover,
            climate_stats=climate_stats,
            climate_valid_mask=climate_validity,
            process_climate=process_climate,
            process_climate_valid_mask=process_validity,
        )

    with torch.inference_mode():
        for _ in range(warmup):
            forward_once()
        _synchronize_device(device)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        latencies_ms: list[float] = []
        for _ in range(iterations):
            _synchronize_device(device)
            started = time.perf_counter()
            outputs = forward_once()
            _synchronize_device(device)
            latencies_ms.append((time.perf_counter() - started) * 1000.0)
        _model_outputs_finite(outputs)

        supported_flops: int | None = None
        profiler_error: str | None = None
        try:
            from torch.profiler import ProfilerActivity, profile

            activities = [ProfilerActivity.CPU]
            if device.type == "cuda":
                activities.append(ProfilerActivity.CUDA)
            with profile(activities=activities, with_flops=True) as profiler:
                forward_once()
                _synchronize_device(device)
            recognized = int(
                sum(int(event.flops or 0) for event in profiler.key_averages())
            )
            if recognized > 0:
                supported_flops = recognized
            else:
                profiler_error = "torch.profiler did not report FLOPs for any recognized operator"
        except Exception as exc:  # pragma: no cover - profiler support is build-specific.
            profiler_error = f"{type(exc).__name__}: {exc}"

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameter_count = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    state_bytes = sum(
        tensor.numel() * tensor.element_size()
        for tensor in list(model.parameters()) + list(model.buffers())
    )
    report: dict[str, Any] = {
        "created_at": created_at(),
        **runtime_metadata(device),
        "device": str(device),
        "checkpoint": None if not args.checkpoint else str(Path(args.checkpoint).resolve()),
        "weights": "trained_checkpoint" if args.checkpoint else "random_initialization",
        "input": {
            "batch_size": int(vegetation.shape[0]),
            "time_steps": int(vegetation.shape[1]),
            "spatial_height": int(vegetation.shape[-2]),
            "spatial_width": int(vegetation.shape[-1]),
            "climate_height": int(climate.shape[-2]),
            "climate_width": int(climate.shape[-1]),
            "vegetation_shape": list(vegetation.shape),
            "climate_shape": list(climate.shape),
            "process_climate_shape": list(process_climate.shape),
            "landcover_shape": list(landcover.shape),
        },
        "parameter_count": int(parameter_count),
        "trainable_parameter_count": int(trainable_parameter_count),
        "model_state_bytes": int(state_bytes),
        "model_state_megabytes": float(state_bytes / (1024.0**2)),
        "supported_operator_flops_per_forward": supported_flops,
        "flops_scope": (
            "torch_profiler_recognized_operators_for_one_representative_forward; "
            "not_exact_theoretical_flops"
        ),
        "latency_ms_mean": float(np.mean(latencies_ms)),
        "latency_ms_std": float(np.std(latencies_ms, ddof=1)) if len(latencies_ms) > 1 else 0.0,
        "latency_ms_median": float(np.median(latencies_ms)),
        "latency_ms_p95": float(np.percentile(latencies_ms, 95)),
        "warmup_iterations": int(warmup),
        "timed_iterations": int(iterations),
        "inference_peak_cuda_allocated_megabytes": (
            float(torch.cuda.max_memory_allocated(device) / (1024.0**2))
            if device.type == "cuda"
            else None
        ),
        "inference_peak_cuda_reserved_megabytes": (
            float(torch.cuda.max_memory_reserved(device) / (1024.0**2))
            if device.type == "cuda"
            else None
        ),
        "inference_peak_cuda_allocated_bytes": (
            int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
        ),
        "inference_peak_cuda_reserved_bytes": (
            int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else None
        ),
        "profiler_error": profiler_error,
    }

    training_memory_error: str | None = None
    training_peak_allocated_bytes: int | None = None
    training_peak_reserved_bytes: int | None = None
    try:
        model.train()
        model.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        training_outputs = forward_once()
        training_loss = training_outputs["boundary_logits"].float().square().mean()
        training_loss.backward()
        _synchronize_device(device)
        if device.type == "cuda":
            training_peak_allocated_bytes = int(torch.cuda.max_memory_allocated(device))
            training_peak_reserved_bytes = int(torch.cuda.max_memory_reserved(device))
        model.zero_grad(set_to_none=True)
    except Exception as exc:  # pragma: no cover - model/backend specific.
        training_memory_error = f"{type(exc).__name__}: {exc}"
    finally:
        model.eval()
    report.update(
        {
            "training_step_peak_cuda_allocated_bytes": training_peak_allocated_bytes,
            "training_step_peak_cuda_reserved_bytes": training_peak_reserved_bytes,
            "training_memory_scope": (
                "one representative forward+backward; excludes optimizer state and data-loader memory"
            ),
            "training_memory_error": training_memory_error,
        }
    )

    if bool(args.profile_full_map):
        if not args.checkpoint:
            raise ValueError("--profile-full-map requires --checkpoint.")
        if climate_stats is None:
            raise KeyError("Full-map efficiency profiling requires checkpoint climate_stats.")
        years = args.years or list(args.val_years or DEFAULT_VAL_YEARS)
        report.update(
            _time_full_map_inference(
                model=model,
                args=args,
                years=years,
                climate_stats=climate_stats,
                device=device,
            )
        )

    canonical_path = write_efficiency_artifact(
        output_paths=output_paths,
        run={
            "run_id": run_id(),
            "family": "proposed",
            "method": "ecological_boundary_pipeline",
            "variant": str(getattr(args, "ablation_group", None) or "full"),
            "seed": int(args.seed),
            "city": str(args.city),
        },
        protocol={
            "name": str(getattr(args, "experiment_protocol", "custom")),
            "training_budget": training_budget_record(args, family="proposed"),
            "profile_patch_size": int(args.patch_size),
        },
        profile=report,
    )
    # Keep the historical flat files for scripts written before the canonical
    # ecoregion.efficiency/v1 artifact was introduced.
    json_path = output_paths["metrics"] / "efficiency_profile.json"
    csv_path = output_paths["metrics"] / "efficiency_profile.csv"
    json_path.write_text(json.dumps(_json_value(report), indent=2, sort_keys=True), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("metric", "value"))
        for key, value in report.items():
            writer.writerow((key, json.dumps(_json_value(value), sort_keys=True)))
    print(f"[{_timestamp()}] Saved canonical efficiency profile: {canonical_path}")
    print(
        f"[{_timestamp()}] parameters={parameter_count:,} "
        f"profiler_flops={supported_flops if supported_flops is not None else 'NA'} "
        f"latency_median_ms={report['latency_ms_median']:.3f}"
    )


def main() -> None:
    """Run requested staged training mode."""
    args = parse_args()
    _prime_final_test_checkpoint(args)
    if args.checkpoint:
        args.checkpoint = str(_resolve_checkpoint_path(args.checkpoint))
    _load_validation_config_if_needed(args)
    if args.mode == "final-test":
        _apply_frozen_final_test_args(args)
    _apply_ablation_group(args)
    if args.use_ecotone_patch_filter is None:
        args.use_ecotone_patch_filter = bool(args.use_ecotone_prior)
    _set_seed(args.seed)
    if args.mode == "overfit":
        run_overfit(args)
    elif args.mode == "train":
        run_train(args)
    elif args.mode == "freeze-selection":
        run_freeze_selection(args)
    elif args.mode == "reselect-checkpoint":
        run_reselect_checkpoint(args)
    elif args.mode == "threshold-sweep":
        run_threshold_sweep(args)
    elif args.mode == "final-test":
        run_final_test(args)
    elif args.mode == "profile":
        run_efficiency_profile(args)
    else:
        raise ValueError(f"Unsupported mode {args.mode!r}.")


if __name__ == "__main__":
    main()
