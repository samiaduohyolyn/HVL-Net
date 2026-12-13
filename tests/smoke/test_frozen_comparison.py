"""Regression tests for comparison threshold parity and frozen final testing."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pytest

import classical_ml_baselines
import semantic_segmentation_baselines
import train_boundary
from experiments.protocol import PAPER_PROTOCOL
from train_boundary import _threshold_values
from utils.frozen_comparison import (
    CLEAN_SCORE_DEFINITION,
    DEFAULT_THRESHOLD_GRID,
    acquire_final_test_lock,
    apply_frozen_comparison_args,
    load_frozen_comparison_manifest,
    validate_validation_sweep,
    write_final_test_receipt,
    write_frozen_comparison_manifest,
)


def test_shared_threshold_grid_is_001_to_099() -> None:
    assert len(DEFAULT_THRESHOLD_GRID) == 99
    assert DEFAULT_THRESHOLD_GRID[0] == 0.01
    assert DEFAULT_THRESHOLD_GRID[-1] == 0.99
    assert all(
        right - left == pytest.approx(0.01)
        for left, right in zip(DEFAULT_THRESHOLD_GRID, DEFAULT_THRESHOLD_GRID[1:])
    )
    assert _threshold_values(argparse.Namespace(thresholds=None)) == list(DEFAULT_THRESHOLD_GRID)


@pytest.mark.parametrize(
    "module",
    (classical_ml_baselines, semantic_segmentation_baselines),
)
def test_comparison_parsers_use_shared_validation_grid(module, monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", [module.__file__])
    args = module.parse_args()
    assert args.thresholds == list(DEFAULT_THRESHOLD_GRID)
    assert args.years == [2024]


def test_deep_parser_defaults_to_registered_paper_budget(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", [semantic_segmentation_baselines.__file__])
    args = semantic_segmentation_baselines.parse_args()
    assert args.epochs == PAPER_PROTOCOL.epochs == 16
    assert args.steps_per_epoch == PAPER_PROTOCOL.steps_per_epoch == 500


@pytest.mark.parametrize(
    "module",
    (classical_ml_baselines, semantic_segmentation_baselines),
)
def test_comparison_runners_have_no_shared_mutable_root_summaries(module) -> None:
    source = Path(module.__file__).read_text(encoding="utf-8")
    forbidden = (
        "_write_summary(root",
        "root_paths = _mkdirs(root)",
        "segmentation_baseline_summary",
        "ml_baseline_summary",
        "segmentation_probability_quality_summary",
        "ml_probability_quality_summary",
    )
    assert all(value not in source for value in forbidden)
    assert '["efficiency"] / "metadata"' in source


@pytest.mark.parametrize(
    "module",
    (train_boundary, classical_ml_baselines, semantic_segmentation_baselines),
)
def test_model_entrypoints_export_probability_products_only(module) -> None:
    source = Path(module.__file__).read_text(encoding="utf-8")
    forbidden_export_calls = (
        "save_binary_boundary_geotiff",
        "save_boundary_contours",
        "save_geospatial_overlay_png",
        "_save_threshold_binary_geotiffs",
        "_save_threshold_overlays",
    )
    assert all(name not in source for name in forbidden_export_calls)
    assert "np.save(" in source
    assert "save_boundary_heatmap(" in source
    assert "_write_probability_tif(" in source


def test_comparison_sweep_rejects_test_years_and_partial_validation() -> None:
    assert validate_validation_sweep([2024], [2024], [2025]) == [2024]
    with pytest.raises(ValueError, match="final-test years is forbidden"):
        validate_validation_sweep([2025], [2024], [2025])
    with pytest.raises(ValueError, match="must use exactly"):
        validate_validation_sweep([2023], [2024], [2025])


def test_method_manifest_freezes_artifact_split_threshold_and_settings(tmp_path) -> None:
    artifact = tmp_path / "model.bin"
    artifact.write_bytes(b"frozen-model")
    manifest_path = tmp_path / "method" / "metrics" / "frozen_final_test.json"
    write_frozen_comparison_manifest(
        path=manifest_path,
        family="classical_ml_baseline",
        method="random_forest_full",
        city="IM",
        selection_years=[2024],
        val_years=[2024],
        test_years=[2025],
        best_selection={"threshold": 0.37, "model_selection_score": 0.6},
        evaluation={
            "patch_size": 64,
            "stride": 32,
            "merge_mode": "gaussian",
            "clean_score_version": CLEAN_SCORE_DEFINITION,
        },
        artifact_path=artifact,
        artifact_kind="pickle_estimator",
    )
    manifest = load_frozen_comparison_manifest(
        manifest_path,
        expected_family="classical_ml_baseline",
    )
    on_disk_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert on_disk_manifest["artifact"]["relative_to_manifest"] == "../../model.bin"
    args = argparse.Namespace()
    apply_frozen_comparison_args(args, manifest)
    assert args.methods == ["random_forest_full"]
    assert args.val_years == [2024]
    assert args.test_years == [2025]
    assert args.years == [2025]
    assert args.thresholds is None
    assert args.boundary_threshold == pytest.approx(0.37)
    assert args.patch_size == 64
    assert manifest["selection"]["threshold_grid"] == list(DEFAULT_THRESHOLD_GRID)
    assert manifest["selection"]["threshold_criterion"] == "predefined_boundary_threshold"
    assert CLEAN_SCORE_DEFINITION == train_boundary.CLEAN_SCORE_VERSION

    with pytest.raises(FileExistsError, match="already exists"):
        write_frozen_comparison_manifest(
            path=manifest_path,
            family="classical_ml_baseline",
            method="random_forest_full",
            city="IM",
            selection_years=[2024],
            val_years=[2024],
            test_years=[2025],
            best_selection={"threshold": 0.5, "model_selection_score": 0.1},
            evaluation={},
            artifact_path=artifact,
            artifact_kind="pickle_estimator",
        )


def test_artifact_hash_and_receipt_block_reuse(tmp_path) -> None:
    artifact = tmp_path / "model.pt"
    artifact.write_bytes(b"checkpoint")
    manifest_path = tmp_path / "metrics" / "frozen_final_test.json"
    write_frozen_comparison_manifest(
        path=manifest_path,
        family="semantic_segmentation_baseline",
        method="unet_full",
        city="IM",
        selection_years=[2024],
        val_years=[2024],
        test_years=[2025],
        best_selection={"threshold": 0.41, "model_selection_score": 0.8},
        evaluation={"clean_score_version": CLEAN_SCORE_DEFINITION},
        artifact_path=artifact,
        artifact_kind="torch_checkpoint",
    )
    artifact.write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_frozen_comparison_manifest(manifest_path)

    artifact.write_bytes(b"checkpoint")
    result_path = tmp_path / "final_test_metrics.json"
    result_path.write_text(json.dumps({"clean_score": 0.5}), encoding="utf-8")
    receipt_path, lock_path = acquire_final_test_lock(manifest_path)
    lock_path.unlink()
    write_final_test_receipt(
        receipt_path=receipt_path,
        manifest_path=manifest_path,
        result_path=result_path,
        years=[2025],
        threshold=0.41,
    )
    with pytest.raises(FileExistsError, match="already complete"):
        acquire_final_test_lock(manifest_path)


def test_legacy_frozen_manifest_relocates_a_verified_method_artifact(tmp_path) -> None:
    method_dir = tmp_path / "utae_full"
    artifact = method_dir / "checkpoints" / "best_clean_score.pt"
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b"portable-checkpoint")
    manifest_path = method_dir / "metrics" / "frozen_final_test.json"
    write_frozen_comparison_manifest(
        path=manifest_path,
        family="semantic_segmentation_baseline",
        method="utae_full",
        city="IM",
        selection_years=[2024],
        val_years=[2024],
        test_years=[2025],
        best_selection={"threshold": 0.3, "model_selection_score": 0.5},
        evaluation={"clean_score_version": CLEAN_SCORE_DEFINITION},
        artifact_path=artifact,
        artifact_kind="torch_checkpoint",
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["artifact"].pop("relative_to_manifest")
    payload["artifact"]["path"] = "/missing/server/run/checkpoints/best_clean_score.pt"
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    loaded = load_frozen_comparison_manifest(
        manifest_path,
        expected_family="semantic_segmentation_baseline",
    )

    assert Path(loaded["artifact"]["path"]) == artifact.resolve()
    on_disk = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert on_disk["artifact"]["path"].startswith("/missing/server/")
