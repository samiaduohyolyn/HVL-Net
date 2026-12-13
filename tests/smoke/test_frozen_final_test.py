"""Regression tests for validation-frozen, single-pass final testing."""

from __future__ import annotations

import argparse
import json

import pytest
import torch

import train_boundary as boundary_training

from train_boundary import (
    CLEAN_SCORE_VERSION,
    PROCESS_FUSION_VERSION,
    _acquire_final_test_lock,
    _apply_frozen_final_test_args,
    _checkpoint_full_map_selection,
    _final_test_receipt_paths,
    _is_validation_threshold_selection,
    _prime_final_test_checkpoint,
    _write_frozen_final_test_manifest,
    run_freeze_selection,
)


def _args(**overrides: object) -> argparse.Namespace:
    values: dict[str, object] = {
        "mode": "threshold-sweep",
        "city": "IM",
        "seed": 17,
        "train_years": [2018, 2019, 2020, 2021, 2022, 2023],
        "val_years": [2024],
        "test_years": [2025],
        "experiment_protocol": "paper",
        "epochs": 16,
        "steps_per_epoch": 500,
        "ecotone_prior_variant": "L4",
        "patch_size": 64,
        "stride": 32,
        "merge_mode": "gaussian",
        "merge_sigma_scale": 0.25,
        "eval_batch_size": 4,
        "tolerance_radius": 1,
        "topk_percent": 10.0,
        "small_component_pixels": 9,
        "spatial_connectivity": 8,
        "min_contour_length_pixels": 3,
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
        "frozen_evaluation": None,
        "checkpoint": None,
        "years": None,
        "thresholds": None,
        "boundary_threshold": 0.3,
        "explicit_cli_dests": [],
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def _write_manifest(tmp_path, *, target_city: str = "IM") -> tuple[object, object]:
    checkpoint_path = tmp_path / "checkpoints" / "best.pt"
    checkpoint_path.parent.mkdir()
    checkpoint_path.write_bytes(b"validation-selected-checkpoint")
    metadata_dir = tmp_path / "metadata"
    metadata_dir.mkdir()
    (metadata_dir / "training_completion.json").write_text(
        json.dumps(
            {
                "schema_version": "ecoregion.training_completion/v1",
                "status": "complete",
                "family": "proposed",
                "method": "ecological_boundary_pipeline",
                "variant": "M1",
                "seed": 29,
                "city": "IM",
                "training_budget": {
                    "planned_optimizer_steps": 8000,
                    "actual_optimizer_steps": 8000,
                    "completed_as_planned": True,
                },
            }
        ),
        encoding="utf-8",
    )
    manifest_path = tmp_path / "metrics" / "frozen_final_test.json"
    manifest_path.parent.mkdir()
    checkpoint = {
        "epoch": 9,
        "global_step": 900,
        "config": {
            "experiment_protocol": "paper",
            "epochs": 16,
            "steps_per_epoch": 500,
            "val_years": [2024],
            "model_selection_primary_metric": "clean_score",
            "process_fusion_version": PROCESS_FUSION_VERSION,
        },
        "validation_metadata": {
            "criterion": "model_selection_score",
            "best_row": {"clean_score": 0.7, "threshold": 0.42},
        },
    }
    _write_frozen_final_test_manifest(
        path=manifest_path,
        args=_args(city=target_city),
        checkpoint_path=checkpoint_path,
        checkpoint=checkpoint,
        selection_years=[2024],
        best_selection={
            "threshold": 0.42,
            "model_selection_score": 0.7,
            "clean_score": 0.7,
        },
    )
    return manifest_path, checkpoint_path


def test_threshold_sweep_rejects_final_test_years() -> None:
    args = _args()
    assert _is_validation_threshold_selection(args, [2024]) is True
    with pytest.raises(ValueError, match="Threshold sweeping.*forbidden"):
        _is_validation_threshold_selection(args, [2025])
    with pytest.raises(ValueError, match="Threshold sweeping.*forbidden"):
        _is_validation_threshold_selection(args, [2024, 2025])


def test_frozen_manifest_binds_checkpoint_threshold_and_test_year(tmp_path) -> None:
    manifest_path, checkpoint_path = _write_manifest(tmp_path)
    args = _args(
        mode="final-test",
        frozen_evaluation=str(manifest_path),
        checkpoint="wrong.pt",
        years=[1999],
        thresholds=[0.1, 0.9],
        boundary_threshold=0.9,
    )

    manifest = _apply_frozen_final_test_args(args)

    assert args.checkpoint == str(checkpoint_path.resolve())
    assert args.val_years == [2024]
    assert args.test_years == [2025]
    assert args.years == [2025]
    assert args.boundary_threshold == pytest.approx(0.42)
    assert args.thresholds is None
    assert args.patch_size == 64
    assert args.stride == 32
    assert args.seed == 29
    assert args.ablation_group == "M1"
    assert args.source_city == "IM"
    assert args.target_city == "IM"
    assert args.is_cross_region is False
    assert manifest["final_test"]["single_threshold_only"] is True


def test_frozen_manifest_supports_cross_region_final_test(tmp_path) -> None:
    manifest_path, checkpoint_path = _write_manifest(tmp_path, target_city="XJ")
    args = _args(mode="final-test", frozen_evaluation=str(manifest_path))

    manifest = _apply_frozen_final_test_args(args)

    assert args.checkpoint == str(checkpoint_path.resolve())
    assert args.city == "XJ"
    assert args.source_city == "IM"
    assert args.target_city == "XJ"
    assert args.is_cross_region is True
    assert args.years == [2025]
    assert args.seed == 29
    assert args.ablation_group == "M1"
    assert manifest["domain_transfer"] == {
        "source_city": "IM",
        "target_city": "XJ",
        "evaluation_type": "cross_region_transfer",
    }


def test_legacy_cross_region_manifest_remains_runnable(tmp_path) -> None:
    manifest_path, _checkpoint_path = _write_manifest(tmp_path, target_city="GX")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload.pop("domain_transfer")
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    args = _args(mode="final-test", frozen_evaluation=str(manifest_path))

    _apply_frozen_final_test_args(args)

    assert args.city == "GX"
    assert args.source_city == "IM"
    assert args.target_city == "GX"
    assert args.is_cross_region is True


def test_final_test_rejects_cli_selection_overrides(tmp_path) -> None:
    manifest_path, _checkpoint_path = _write_manifest(tmp_path)
    args = _args(
        mode="final-test",
        frozen_evaluation=str(manifest_path),
        explicit_cli_dests=["boundary_threshold"],
    )
    with pytest.raises(ValueError, match="only from the frozen manifest"):
        _prime_final_test_checkpoint(args)


def test_frozen_checkpoint_hash_mismatch_fails_before_evaluation(tmp_path) -> None:
    manifest_path, checkpoint_path = _write_manifest(tmp_path)
    checkpoint_path.write_bytes(b"modified-after-freeze")
    args = _args(mode="final-test", frozen_evaluation=str(manifest_path))
    with pytest.raises(ValueError, match="hash mismatch"):
        _prime_final_test_checkpoint(args)


def test_checkpoint_path_relocates_a_copied_artifacts_tree(tmp_path, monkeypatch) -> None:
    checkpoint_path = (
        tmp_path
        / "artifacts"
        / "runs"
        / "process"
        / "M3"
        / "seed_17"
        / "checkpoints"
        / "best_full_map_selection.pt"
    )
    checkpoint_path.parent.mkdir(parents=True)
    checkpoint_path.write_bytes(b"portable-checkpoint")
    monkeypatch.chdir(tmp_path)

    resolved = boundary_training._resolve_checkpoint_path(
        "/home/remote/EcoRegion/artifacts/runs/process/M3/seed_17/"
        "checkpoints/best_full_map_selection.pt"
    )

    assert resolved == checkpoint_path.resolve()


def test_completed_final_test_cannot_run_again(tmp_path) -> None:
    manifest_path, _checkpoint_path = _write_manifest(tmp_path)
    receipt_path, lock_path = _acquire_final_test_lock(manifest_path)
    with pytest.raises(RuntimeError, match="already running"):
        _acquire_final_test_lock(manifest_path)
    lock_path.unlink()

    receipt_path.write_text(json.dumps({"status": "complete"}), encoding="utf-8")
    with pytest.raises(FileExistsError, match="already complete"):
        _acquire_final_test_lock(manifest_path)
    assert _final_test_receipt_paths(manifest_path)[0] == receipt_path


def test_frozen_manifest_cannot_be_overwritten(tmp_path) -> None:
    manifest_path, checkpoint_path = _write_manifest(tmp_path)
    with pytest.raises(FileExistsError, match="already exists"):
        _write_frozen_final_test_manifest(
            path=manifest_path,
            args=_args(),
            checkpoint_path=checkpoint_path,
            checkpoint={
                "config": {"val_years": [2024], "model_selection_primary_metric": "clean_score"},
                "validation_metadata": {"criterion": "model_selection_score"},
            },
            selection_years=[2024],
            best_selection={"threshold": 0.5, "model_selection_score": 0.1},
        )


def test_freeze_selection_uses_checkpoint_metadata_without_full_map_inference(
    tmp_path,
    monkeypatch,
) -> None:
    run_dir = tmp_path / "M3" / "seed_17"
    checkpoint_path = run_dir / "checkpoints" / "best_full_map_selection.pt"
    checkpoint_path.parent.mkdir(parents=True)
    metadata_dir = run_dir / "metadata"
    metadata_dir.mkdir()
    (metadata_dir / "training_completion.json").write_text(
        json.dumps(
            {
                "schema_version": "ecoregion.training_completion/v1",
                "status": "complete",
                "training_budget": {
                    "planned_optimizer_steps": 8000,
                    "actual_optimizer_steps": 8000,
                    "completed_as_planned": True,
                },
            }
        ),
        encoding="utf-8",
    )
    best_row = {
        "threshold": 0.3,
        "model_selection_score": 0.61,
        "generalized_ecotone_clean_score": 0.61,
        "clean_score_version": CLEAN_SCORE_VERSION,
        "morphology_quality_score": 0.72,
    }
    torch.save(
        {
            "epoch": 5,
            "global_step": 2500,
            "selection_metric": "generalized_ecotone_clean_score",
            "best_full_map_selection_score": 0.61,
            "config": {
                "experiment_protocol": "paper",
                "epochs": 16,
                "steps_per_epoch": 500,
                "val_years": [2024],
                "test_years": [2025],
                "model_selection_primary_metric": "generalized_ecotone_clean_score",
                "clean_score_version": CLEAN_SCORE_VERSION,
                "process_fusion_version": PROCESS_FUSION_VERSION,
            },
            "validation_metadata": {
                "criterion": "model_selection_score",
                "epoch": 5,
                "global_step": 2500,
                "threshold": 0.3,
                "model_selection_score": 0.61,
                "best_row": best_row,
                "eval_config": {
                    "patch_size": 64,
                    "stride": 32,
                    "merge_mode": "gaussian",
                    "merge_sigma_scale": 0.25,
                    "tolerance_radius": 1,
                    "topk_percent": 10.0,
                    "small_component_pixels": 9,
                    "spatial_connectivity": 8,
                },
            },
        },
        checkpoint_path,
    )
    monkeypatch.setattr(
        boundary_training,
        "evaluate_sliding_windows",
        lambda **_kwargs: pytest.fail("freeze-selection must not run full-map inference"),
    )
    args = _args(
        mode="freeze-selection",
        checkpoint=str(checkpoint_path),
        output_dir=str(run_dir),
        years=None,
    )

    run_freeze_selection(args)

    payload = json.loads(
        (run_dir / "metrics" / "frozen_final_test.json").read_text(encoding="utf-8")
    )
    assert payload["freeze"] == {
        "selection_source": "checkpoint_validation_metadata",
        "full_map_inference_performed": False,
    }
    assert payload["checkpoint"]["epoch"] == 5
    assert payload["selection"]["score"] == pytest.approx(0.61)
    assert payload["selection"]["threshold"] == pytest.approx(0.3)
    assert payload["evaluation"]["patch_size"] == 64
    assert payload["evaluation"]["stride"] == 32


def test_freeze_selection_rejects_legacy_clean_score_checkpoint(tmp_path) -> None:
    checkpoint_path = tmp_path / "checkpoints" / "best_full_map_selection.pt"
    checkpoint_path.parent.mkdir()
    torch.save(
        {
            "selection_metric": "generalized_ecotone_clean_score",
            "best_full_map_selection_score": 0.5,
            "config": {
                "val_years": [2024],
                "process_fusion_version": PROCESS_FUSION_VERSION,
            },
            "validation_metadata": {
                "criterion": "model_selection_score",
                "threshold": 0.3,
                "best_row": {
                    "threshold": 0.3,
                    "model_selection_score": 0.5,
                    "generalized_ecotone_clean_score": 0.5,
                    "clean_score_version": "legacy_clean_definition",
                },
                "eval_config": {},
            },
        },
        checkpoint_path,
    )
    args = _args(
        mode="freeze-selection",
        checkpoint=str(checkpoint_path),
        output_dir=str(tmp_path),
    )

    with pytest.raises(ValueError, match="Metadata-only freezing is allowed only"):
        run_freeze_selection(args)


def test_metadata_freeze_accepts_unversioned_frozen_2024_2025_score() -> None:
    signature = {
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
    best_row = {
        "threshold": 0.3,
        "model_selection_score": 0.33319111049604716,
        "generalized_ecotone_clean_score": 0.33319111049604716,
        "morphology_ratio_score": 1.0,
        "morphology_fragmentation_score": 1.0,
        "morphology_width_score": 1.0,
        "morphology_shape_score": 1.0,
        "morphology_quality_score": 1.0,
    }
    checkpoint = {
        "selection_metric": "generalized_ecotone_clean_score",
        "best_full_map_selection_score": 0.33319111049604716,
        "config": {
            "val_years": [2024],
            "process_fusion_version": PROCESS_FUSION_VERSION,
            **signature,
        },
        "validation_metadata": {
            "criterion": "model_selection_score",
            "threshold": 0.3,
            "best_row": best_row,
            "eval_config": {
                "patch_size": 64,
                "stride": 32,
                "merge_mode": "gaussian",
                "merge_sigma_scale": 0.25,
                "tolerance_radius": 1,
                "topk_percent": 10.0,
                "small_component_pixels": 9,
                "spatial_connectivity": 8,
            },
        },
    }

    _metadata, selected, _eval_config = _checkpoint_full_map_selection(checkpoint)

    assert selected["model_selection_score"] == pytest.approx(0.33319111049604716)


def test_reselect_checkpoint_uses_new_clean_score_on_validation_only(tmp_path, monkeypatch) -> None:
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    for epoch in (1, 2, 3):
        (checkpoint_dir / f"epoch_{epoch:03d}.pt").write_bytes(f"epoch-{epoch}".encode())
    output_dir = tmp_path / "reselected"
    args = _args(
        mode="reselect-checkpoint",
        checkpoint_dir=str(checkpoint_dir),
        checkpoint_glob="epoch_*.pt",
        output_dir=str(output_dir),
        device="cpu",
        explicit_cli_dests=["output_dir"],
    )
    current_epoch = {"value": 0}
    selected_checkpoint: list[str] = []
    scores = {1: 0.40, 2: 0.60, 3: 0.50}

    monkeypatch.setattr(boundary_training, "build_model", lambda _args, _device: object())

    def fake_load(path, **_kwargs):
        epoch = int(path.stem.rsplit("_", 1)[-1])
        current_epoch["value"] = epoch
        return {
            "epoch": epoch,
            "global_step": epoch * 500,
            "climate_stats": {"dummy": {"mean": 0.0, "std": 1.0}},
        }

    def fake_evaluate(**_kwargs):
        probability = torch.full((2, 2), 0.3)
        return {}, probability, object(), None, {"clean_valid_mask": torch.ones((2, 2), dtype=torch.bool)}

    def fake_rows(*_args, **_kwargs):
        score = scores[current_epoch["value"]]
        return [{
            "generalized_ecotone_clean_score": score,
            "morphology_quality_score": 0.5,
            "process_rank_score": 0.5,
            "process_topk_score": 0.5,
            "process_monotonicity_score": 0.5,
            "process_contrast_score": 0.5,
            "clean_probability_score": 0.5,
            "multiscale_small_component_ratio_mean": 0.1,
            "multiscale_mean_boundary_width": 2.0,
            "predicted_boundary_ratio": 0.05,
            "small_component_ratio": 0.1,
            "connected_components": 10.0,
        }]

    monkeypatch.setattr(boundary_training, "_load_checkpoint", fake_load)
    monkeypatch.setattr(boundary_training, "evaluate_sliding_windows", fake_evaluate)
    monkeypatch.setattr(boundary_training, "_threshold_sweep_rows_from_maps", fake_rows)
    monkeypatch.setattr(boundary_training, "_cleanup_memory", lambda: None)
    monkeypatch.setattr(
        boundary_training,
        "run_threshold_sweep",
        lambda sweep_args, **_kwargs: selected_checkpoint.append(str(sweep_args.checkpoint)),
    )

    boundary_training.run_reselect_checkpoint(args)

    assert selected_checkpoint == [str((checkpoint_dir / "epoch_002.pt").resolve())]
    payload = json.loads(
        (output_dir / "metrics" / "checkpoint_reselection.json").read_text(encoding="utf-8")
    )
    assert payload["selected"]["epoch"] == 2
    assert payload["selection_years"] == [2024]


def test_final_test_evaluates_test_years_once_at_frozen_threshold(tmp_path, monkeypatch) -> None:
    manifest_path, _checkpoint_path = _write_manifest(tmp_path)
    output_dir = tmp_path / "final-output"
    args = _args(
        mode="final-test",
        frozen_evaluation=str(manifest_path),
        output_dir=str(output_dir),
        device="cpu",
        save_geospatial_outputs=False,
        explicit_cli_dests=["output_dir"],
    )
    calls: list[list[int]] = []
    seen_thresholds: list[list[float]] = []

    monkeypatch.setattr(boundary_training, "build_model", lambda _args, _device: object())
    monkeypatch.setattr(
        boundary_training,
        "_load_checkpoint",
        lambda *_args, **_kwargs: {"climate_stats": {"dummy": {"mean": 0.0, "std": 1.0}}},
    )

    def fake_evaluate(*, years, **_kwargs):
        calls.append(list(years))
        probability = torch.full((4, 4), 0.42, dtype=torch.float32)
        base_maps = {
            "ecological_target": probability.clone(),
            "clean_valid_mask": torch.ones((4, 4), dtype=torch.bool),
        }
        return {}, probability, object(), None, base_maps

    def fake_metric_rows(_args, _probability, _base_maps, thresholds=None):
        seen_thresholds.append(list(thresholds or []))
        return [{"threshold": 0.42, "model_selection_score": 0.7, "clean_score": 0.7}]

    monkeypatch.setattr(boundary_training, "evaluate_sliding_windows", fake_evaluate)
    monkeypatch.setattr(boundary_training, "_threshold_sweep_rows_from_maps", fake_metric_rows)
    monkeypatch.setattr(boundary_training, "probability_quality_metrics", lambda **_kwargs: {"brier": 0.1})
    monkeypatch.setattr(boundary_training, "save_boundary_heatmap", lambda **_kwargs: None)
    monkeypatch.setattr(boundary_training, "_write_probability_tif", lambda *_args, **_kwargs: None)

    boundary_training.run_final_test(args)

    assert calls == [[2025]]
    assert seen_thresholds == [[0.42]]
    receipt_path, _lock_path = _final_test_receipt_paths(manifest_path)
    assert receipt_path.exists()
    with pytest.raises(FileExistsError, match="already complete"):
        boundary_training.run_final_test(args)
    assert calls == [[2025]]
