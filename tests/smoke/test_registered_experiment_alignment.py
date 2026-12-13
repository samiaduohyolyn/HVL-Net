"""Paper-registry invariants shared by proposed, ablation and comparison runs."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from classical_ml_baselines import MAIN_TABLE_METHODS as CLASSICAL_METHODS
from experiments.ablation_registry import REGISTERED_PROCESS_DESCRIPTOR_ANCHOR_SCALE
from experiments.protocol import PAPER_PROTOCOL
from semantic_segmentation_baselines import MAIN_TABLE_METHODS as DEEP_METHODS
from train_boundary import (
    CHECKPOINT_SELECTION_PROTOCOL,
    CLEAN_SCORE_VERSION,
    CONFIG_DEFAULTS,
    PROCESS_FUSION_VERSION,
)
from utils.frozen_comparison import CLEAN_SCORE_DEFINITION


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MAIN_CONFIG = PROJECT_ROOT / "configs" / "experiments" / "main_ecotone_refined.yaml"


def _yaml(path: Path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_public_experiment_identifiers_are_stable_and_versionless() -> None:
    identifiers = (
        PAPER_PROTOCOL.name,
        CLEAN_SCORE_VERSION,
        CHECKPOINT_SELECTION_PROTOCOL,
        PROCESS_FUSION_VERSION,
    )
    assert all(re.search(r"(?:^|_)v\d+(?:_|$)", value) is None for value in identifiers)
    assert CLEAN_SCORE_VERSION == CLEAN_SCORE_DEFINITION


def test_main_config_is_the_lc_free_registered_m3_contract() -> None:
    config = _yaml(MAIN_CONFIG)
    assert config["data"] == {
        "train_years": [2018, 2019, 2020, 2021, 2022, 2023],
        "val_years": [2024],
        "test_years": [2025],
    }
    assert config["supervision"] == {
        "use_ecotone_prior": True,
        "ecotone_prior_variant": "L4",
    }
    assert config["model"]["use_landcover"] is False
    assert config["model"]["use_landcover_prior_fusion"] is False
    assert config["model"]["fusion_mode"] == "full"
    assert config["model"]["use_lagged_physics"] is True
    assert config["model"]["process_descriptor_anchor_scale"] == 0.0
    assert CONFIG_DEFAULTS["process_descriptor_anchor_scale"] == (
        REGISTERED_PROCESS_DESCRIPTOR_ANCHOR_SCALE
    )
    assert config["sampler"]["use_reliability_aware_sampling"] is True
    assert config["sampler"]["use_spatially_balanced_sampling"] is True
    assert config["model_selection"]["primary_metric"] == "generalized_ecotone_clean_score"
    assert config["metrics"]["boundary_threshold"] == 0.3


def test_comparison_overlays_register_only_the_paper_methods() -> None:
    deep = _yaml(PROJECT_ROOT / "configs" / "experiments" / "main_table_deep_baselines.yaml")
    classical = _yaml(
        PROJECT_ROOT / "configs" / "experiments" / "main_table_classical_baselines.yaml"
    )
    assert tuple(deep["methods"]) == DEEP_METHODS
    assert deep["official_pretrained"] is False
    assert deep["training"] == {
        "epochs": 16,
        "steps_per_epoch": 500,
        "batch_size": 1,
        "patch_size": 64,
        "climate_patch_size": 32,
        "lr": 0.0001,
        "weight_decay": 0.0001,
        "grad_max_norm": 1.0,
    }
    assert deep["evaluation"] == {
        "full_map_eval_patch_size": 64,
        "full_map_eval_stride": 32,
        "full_map_eval_merge_mode": "gaussian",
        "merge_sigma_scale": 0.25,
    }
    assert tuple(classical["methods"]) == CLASSICAL_METHODS
    assert classical["train_patches"] == 4000
    assert classical["pixels_per_patch"] == 75
    assert classical["max_train_samples"] == 300000
    assert classical["sampler"] == {
        "use_stratified_ecotone_sampler": True,
        "use_reliability_aware_sampling": True,
        "use_spatially_balanced_sampling": True,
        "use_ecotone_patch_filter": True,
        "stratified_index_stride": 16,
    }
