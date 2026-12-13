"""Checks that LC boundaries cannot leak into process-prior variants."""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pytest
import torch
from affine import Affine
from torch import nn

import run as project_run
import train_boundary as boundary_training
from diagnostics.landcover import prior as landcover_prior
from train_boundary import (
    CONFIG_DEFAULTS,
    EcologicalBoundaryPipeline,
    _apply_ablation_group,
    _ecotone_prior_paths,
    build_loss,
    run_train,
)
from utils import ecotone_prior
from utils.ecotone_prior import build_weak_label_reliability


def test_prior_loader_recovers_soft_abstention_domain_from_reliability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = {
        "ecotone_label": boundary_training.Path("label.tif"),
        "ecotone_mask": boundary_training.Path("legacy_mask.tif"),
        "ecotone_reliability": boundary_training.Path("reliability.tif"),
    }
    arrays = {
        "label.tif": torch.tensor([[[0.2, 0.8]]]),
        "legacy_mask.tif": torch.tensor([[[1.0, 0.0]]]),
        "reliability.tif": torch.tensor([[[0.9, 0.1]]]),
    }
    monkeypatch.setattr(boundary_training, "_ecotone_prior_paths", lambda _args: paths)
    monkeypatch.setattr(
        boundary_training,
        "_read_prior_window",
        lambda path, _window: arrays[path.name],
    )

    batch = boundary_training._ecotone_prior_batch_for_windows(
        argparse.Namespace(),
        [{"row_off": 0, "col_off": 0, "height": 1, "width": 2}],
    )
    assert torch.equal(batch["ecotone_mask"], torch.ones_like(batch["ecotone_mask"]))


def test_l0_outputs_are_outside_the_process_prior_namespace(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ecotone_prior, "DATA_DIR", tmp_path)
    with pytest.raises(ValueError, match="diagnostics/landcover"):
        ecotone_prior._output_paths("im", "L0")
    l4_paths = ecotone_prior._output_paths("im", "L4")
    assert "landcover" not in l4_paths
    assert "region" not in l4_paths
    diagnostic_paths = landcover_prior._diagnostic_output_paths("im", tmp_path)
    assert diagnostic_paths["prior"].name == "landcover_transition_diagnostic_IM_L0.tif"
    assert diagnostic_paths["prior"].parent.parts[-2:] == ("diagnostics", "landcover")


def test_public_prior_cli_exposes_only_canonical_process_prior(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["run.py", "--stage", "build-ecotone-prior", "--ecotone-prior-variant", "L4"],
    )
    args = project_run.parse_args()
    assert not hasattr(args, "ecotone_landcover_transition_weight")
    assert not hasattr(args, "ecotone_region_boundary_weight")
    assert not hasattr(args, "ecotone_vegetation_gradient_weight")
    assert not hasattr(args, "ecotone_climate_gradient_weight")
    assert not hasattr(args, "ecotone_coupling_weight")
    assert args.ecotone_conflict_strength == pytest.approx(2.0)
    assert args.ecotone_lag_gradient_weight == pytest.approx(0.0)

    for retired in ("L0", "L1", "L5", "ALL"):
        monkeypatch.setattr(
            sys,
            "argv",
            ["run.py", "--stage", "build-ecotone-prior", "--ecotone-prior-variant", retired],
        )
        with pytest.raises(SystemExit):
            project_run.parse_args()


def test_l4_training_paths_include_only_process_targets_and_task_domain(tmp_path) -> None:
    root = tmp_path / "ecotone_prior" / "IM" / "processed"
    root.mkdir(parents=True)
    (root / "ecotone_soft_label_IM.tif").touch()
    (root / "ecotone_supervision_mask_IM.tif").touch()
    (root / "ecotone_reliability_IM.tif").touch()
    (root / "non_built_task_domain_mask_IM.tif").touch()
    args = argparse.Namespace(city="IM", root_dir=tmp_path, ecotone_prior_variant="L4")
    paths = _ecotone_prior_paths(args)
    assert set(paths) == {
        "ecotone_label",
        "ecotone_mask",
        "ecotone_reliability",
        "task_domain_mask",
    }


def test_sliding_window_evaluation_rejects_stale_prior_before_loader_build(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "ecotone_prior" / "IM"
    root.mkdir(parents=True)
    for stem in ("ecotone_soft_label", "ecotone_supervision_mask", "ecotone_reliability"):
        (root / f"{stem}_IM.tif").touch()
    args = argparse.Namespace(
        city="IM",
        root_dir=tmp_path,
        ecotone_prior_variant="L4",
        use_ecotone_prior=True,
    )
    monkeypatch.setattr(
        boundary_training,
        "_build_eval_loaders",
        lambda **_kwargs: pytest.fail("loaders must not be built before prior preflight"),
    )

    with pytest.raises(FileNotFoundError) as exc_info:
        boundary_training.evaluate_sliding_windows(
            model=None,
            args=args,
            years=[2024],
            climate_stats={},
            device=torch.device("cpu"),
        )

    message = str(exc_info.value)
    assert "predate the required non-built task-domain isolation" in message
    assert "--overwrite" in message


@pytest.mark.parametrize("variant", ("L1", "L2", "L3", "L5", "L6"))
def test_training_rejects_retired_prior_variants(tmp_path, variant: str) -> None:
    args = argparse.Namespace(city="IM", root_dir=tmp_path, ecotone_prior_variant=variant)
    with pytest.raises(ValueError, match="Only the canonical L4"):
        _ecotone_prior_paths(args)


def test_canonical_landcover_placeholder_is_written_as_all_zero(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    monkeypatch.setattr(ecotone_prior, "DATA_DIR", tmp_path)
    profile = {
        "driver": "GTiff",
        "height": 3,
        "width": 4,
        "count": 1,
        "dtype": "float32",
        "transform": from_origin(0.0, 3.0, 1.0, 1.0),
        "crs": "EPSG:4326",
    }
    path = ecotone_prior._write_zero_canonical_landcover("IM", profile)
    with rasterio.open(path) as dataset:
        values = dataset.read(1)
    assert np.count_nonzero(values) == 0


def test_l0_diagnostic_builder_writes_only_isolated_timestamped_artifacts(tmp_path) -> None:
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    city = "IM"
    profile = {
        "driver": "GTiff",
        "height": 8,
        "width": 8,
        "count": 1,
        "dtype": "float32",
        "transform": from_origin(0.0, 8.0, 1.0, 1.0),
        "crs": "EPSG:4326",
    }
    reference_dir = tmp_path / "ndvi_evi_filled" / city
    reference_dir.mkdir(parents=True)
    reference_path = reference_dir / "S2_NDVI_EVI_2018_01_IM_filled.tif"
    with rasterio.open(reference_path, "w", **profile) as dataset:
        dataset.write(np.ones((8, 8), dtype="float32"), 1)

    worldcover_dir = tmp_path / "worldcover" / city
    worldcover_dir.mkdir(parents=True)
    worldcover_path = worldcover_dir / "WorldCover_IM.tif"
    worldcover = np.full((8, 8), 10, dtype="uint8")
    worldcover[:, 4:] = 30
    worldcover_profile = profile.copy()
    worldcover_profile["dtype"] = "uint8"
    with rasterio.open(worldcover_path, "w", **worldcover_profile) as dataset:
        dataset.write(worldcover, 1)

    payload = landcover_prior.build_landcover_diagnostic_prior_for_city(
        city,
        overwrite=True,
        data_dir=tmp_path,
    )
    paths = landcover_prior._diagnostic_output_paths(city, tmp_path)
    assert payload["created_at"]
    assert payload["diagnostic_role"] == "lc_only_l0_not_training_target"
    assert all(path.exists() for path in paths.values())
    assert not list(paths["prior"].parent.glob("ecotone_soft_label*.tif"))
    assert not list(paths["prior"].parent.glob("ecotone_supervision_mask*.tif"))
    with rasterio.open(paths["prior"]) as dataset:
        assert dataset.tags()["created_at"]
        assert dataset.tags()["artifact_role"] == "lc_only_l0_diagnostic_not_training_target"


def test_l0_training_ablation_is_explicitly_rejected() -> None:
    args = argparse.Namespace(ablation_group="L0")
    with pytest.raises(ValueError, match="Unknown or retired"):
        _apply_ablation_group(args)

    with pytest.raises(ValueError, match="cannot be used to train"):
        run_train(
            argparse.Namespace(
                ecotone_prior_variant="L0",
                experiment_protocol="custom",
                epochs=1,
                steps_per_epoch=1,
            )
        )


def test_paper_prior_rejects_nonzero_lc_derived_loss() -> None:
    args = argparse.Namespace(
        ecotone_prior_variant="L4",
        aux_landcover_weight=0.1,
        weak_landcover_weight=0.0,
    )
    with pytest.raises(ValueError, match="diagnostic-only"):
        build_loss(args, device="cpu")


def test_m_groups_keep_the_complete_objective_fixed() -> None:
    main_model = argparse.Namespace(ablation_group="M3")
    _apply_ablation_group(main_model)
    assert main_model.use_landcover is False
    assert main_model.use_landcover_prior_fusion is False

    structure_only = argparse.Namespace(ablation_group="M1", physics_gradient_weight=0.5)
    _apply_ablation_group(structure_only)
    assert structure_only.physics_gradient_weight == pytest.approx(0.1)

    m0_args = argparse.Namespace(**CONFIG_DEFAULTS)
    m0_args.ablation_group = "M0"
    _apply_ablation_group(m0_args)
    criterion = build_loss(m0_args, device="cpu")
    assert criterion.physics_gradient_weight == pytest.approx(CONFIG_DEFAULTS["physics_gradient_weight"])


def test_l4_uses_one_fusion_rule_and_process_domain() -> None:
    rng = np.random.default_rng(41)
    shape = (16, 16)
    vegetation = rng.random(shape, dtype=np.float32)
    climate = rng.random(shape, dtype=np.float32)
    coupling = rng.random(shape, dtype=np.float32)
    valid = np.ones(shape, dtype=bool)
    result = ecotone_prior.combine_gradient_ecotone_prior(
        vegetation,
        climate,
        valid_mask=valid,
        coupling_strength=coupling,
        **ecotone_prior.ECOTONE_PRIOR_VARIANT_WEIGHTS["L4"],
    )
    diagnostics = result[-1]
    assert diagnostics["fusion_rule"] == "reliability_weighted_probability_consensus"
    assert 0.0 <= diagnostics["process_gate_ratio"] <= 1.0
    assert diagnostics["supervision_mask_source"] == "process_observation_validity_only"
    assert diagnostics["abstention_mode"] == "continuous_reliability_weighting"


def test_probability_consensus_soft_abstains_without_punching_mask_holes() -> None:
    shape = (4, 4)
    vegetation = np.zeros(shape, dtype="float32")
    climate = np.zeros(shape, dtype="float32")
    coupling = np.zeros(shape, dtype="float32")
    vegetation[0, 0] = 1.0
    result = ecotone_prior.combine_gradient_ecotone_prior(
        vegetation,
        climate,
        coupling_strength=coupling,
        valid_mask=np.ones(shape, dtype=bool),
        vegetation_observation_fraction=np.ones(shape, dtype="float32"),
        climate_observation_fraction=np.ones(shape, dtype="float32"),
        lag_reliability=np.ones(shape, dtype="float32"),
    )
    soft, mask, reliability, conflict = result[:4]
    diagnostics = result[-1]

    assert soft[0, 0] == pytest.approx(0.30 / 0.85)
    assert conflict[0, 0] > 0.5
    assert reliability[0, 0] < 0.35
    assert np.all(mask == 1)
    assert diagnostics["consensus_abstain_ratio"] > 0.0
    assert "not_hard_masked" in diagnostics["consensus_abstain_ratio_role"]
    assert diagnostics["regional_prevalence_forcing"] is False
    assert diagnostics["morphological_label_rewriting"] is False


def test_probability_consensus_only_hard_masks_invalid_observations() -> None:
    valid = np.ones((3, 3), dtype=bool)
    valid[1, 1] = False
    result = ecotone_prior.combine_gradient_ecotone_prior(
        np.ones((3, 3), dtype="float32"),
        np.zeros((3, 3), dtype="float32"),
        coupling_strength=np.zeros((3, 3), dtype="float32"),
        valid_mask=valid,
    )
    soft, mask, reliability = result[:3]

    assert mask[1, 1] == 0
    assert reliability[1, 1] == 0.0
    assert soft[1, 1] == 0.0
    assert np.all(mask[valid] == 1)


def test_process_evidence_calibration_uses_one_edge_safe_robust_domain() -> None:
    shape = (12, 12)
    valid = np.zeros(shape, dtype=bool)
    valid[1:-1, 1:-1] = True
    ramp = np.linspace(0.0, 1.0, num=shape[0] * shape[1], dtype=np.float32).reshape(shape)
    vegetation = 0.02 * ramp
    climate = 4.0 + 8.0 * ramp
    coupling = 100.0 + 50.0 * ramp
    # An invalid-domain outlier must not define the vegetation scale.
    vegetation[0, 0] = 1.0e6

    vegetation_cal, climate_cal, coupling_cal, calibration_mask, diagnostics = (
        ecotone_prior.calibrate_process_evidence(
            vegetation,
            climate,
            coupling,
            valid,
            edge_buffer_pixels=1,
        )
    )

    assert calibration_mask[2:-2, 2:-2].all()
    assert not calibration_mask[1, 1]
    for calibrated in (vegetation_cal, climate_cal, coupling_cal):
        values = calibrated[calibration_mask]
        assert np.quantile(values, 0.02) == pytest.approx(0.0, abs=0.03)
        assert np.quantile(values, 0.98) == pytest.approx(1.0, abs=0.03)
        assert np.all(calibrated[~calibration_mask] == 0.0)
    assert vegetation_cal[0, 0] == 0.0
    assert diagnostics["prevalence_forcing"] is False
    assert diagnostics["rank_transform"] is False


def test_consensus_diagnostics_use_valid_pixels_and_report_effective_contributions() -> None:
    vegetation = np.zeros((4, 4), dtype="float32")
    climate = np.zeros((4, 4), dtype="float32")
    coupling = np.zeros((4, 4), dtype="float32")
    valid = np.zeros((4, 4), dtype=bool)
    valid[1:3, 1:3] = True
    vegetation[valid] = np.asarray((0.0, 0.2, 0.8, 1.0), dtype="float32")
    climate[valid] = np.asarray((1.0, 0.8, 0.2, 0.0), dtype="float32")
    coupling[valid] = 0.5

    result = ecotone_prior.combine_gradient_ecotone_prior(
        vegetation,
        climate,
        coupling_strength=coupling,
        valid_mask=valid,
        vegetation_observation_fraction=np.ones((4, 4), dtype="float32"),
        climate_observation_fraction=np.ones((4, 4), dtype="float32"),
        lag_reliability=np.ones((4, 4), dtype="float32"),
    )
    diagnostics = result[-1]

    assert diagnostics["correlation_domain"] == "process_valid_pixels_only"
    assert set(diagnostics["mean_effective_weight_share"]) == {
        "vegetation",
        "climate",
        "coupling",
    }
    assert sum(diagnostics["mean_effective_weight_share"].values()) == pytest.approx(1.0)
    assert sum(diagnostics["mean_probability_contribution"].values()) == pytest.approx(
        float(result[0][valid].mean())
    )
    assert diagnostics["final_label_mean"] == pytest.approx(float(result[0][valid].mean()))
    assert diagnostics["final_label_mean_all_grid"] == pytest.approx(float(result[0].mean()))


def test_low_quality_coupling_outlier_cannot_dominate_conflict() -> None:
    shape = (5, 6)
    vegetation = np.full(shape, 0.8, dtype="float32")
    climate = np.full(shape, 0.8, dtype="float32")
    coupling = np.zeros(shape, dtype="float32")
    common = {
        "valid_mask": np.ones(shape, dtype=bool),
        "coupling_strength": coupling,
        "vegetation_observation_fraction": np.ones(shape, dtype="float32"),
        "climate_observation_fraction": np.ones(shape, dtype="float32"),
        "conflict_strength": 2.0,
    }
    low_quality = ecotone_prior.combine_gradient_ecotone_prior(
        vegetation,
        climate,
        lag_reliability=np.full(shape, 1.0e-4, dtype="float32"),
        **common,
    )
    high_quality = ecotone_prior.combine_gradient_ecotone_prior(
        vegetation,
        climate,
        lag_reliability=np.ones(shape, dtype="float32"),
        **common,
    )

    assert float(low_quality[3].mean()) < 1.0e-3
    assert float(high_quality[3].mean()) > 100.0 * float(low_quality[3].mean())
    assert float(low_quality[2].mean()) > float(high_quality[2].mean())


def test_conflict_strength_changes_reliability_only() -> None:
    vegetation = np.asarray([[0.9, 0.7], [0.8, 0.6]], dtype="float32")
    climate = np.asarray([[0.1, 0.2], [0.3, 0.4]], dtype="float32")
    coupling = np.asarray([[0.5, 0.4], [0.2, 0.1]], dtype="float32")
    common = {
        "valid_mask": np.ones((2, 2), dtype=bool),
        "coupling_strength": coupling,
        "vegetation_observation_fraction": np.ones((2, 2), dtype="float32"),
        "climate_observation_fraction": np.ones((2, 2), dtype="float32"),
        "lag_reliability": np.ones((2, 2), dtype="float32"),
    }
    weak_penalty = ecotone_prior.combine_gradient_ecotone_prior(
        vegetation,
        climate,
        conflict_strength=1.0,
        **common,
    )
    strong_penalty = ecotone_prior.combine_gradient_ecotone_prior(
        vegetation,
        climate,
        conflict_strength=3.0,
        **common,
    )

    for index in (0, 1, 3):
        np.testing.assert_allclose(weak_penalty[index], strong_penalty[index])
    assert np.all(strong_penalty[2] <= weak_penalty[2])
    assert np.any(strong_penalty[2] < weak_penalty[2])


def test_observation_reliability_ablation_preserves_target_and_conflict() -> None:
    vegetation = np.asarray([[0.9, 0.7], [0.8, 0.6]], dtype="float32")
    climate = np.asarray([[0.1, 0.2], [0.3, 0.4]], dtype="float32")
    coupling = np.asarray([[0.5, 0.4], [0.2, 0.1]], dtype="float32")
    common = {
        "valid_mask": np.ones((2, 2), dtype=bool),
        "coupling_strength": coupling,
        "vegetation_observation_fraction": np.full((2, 2), 0.8, dtype="float32"),
        "climate_observation_fraction": np.full((2, 2), 0.7, dtype="float32"),
        "lag_reliability": np.full((2, 2), 0.6, dtype="float32"),
    }
    l4 = ecotone_prior.combine_gradient_ecotone_prior(
        vegetation,
        climate,
        use_observation_reliability=True,
        **common,
    )
    l6 = ecotone_prior.combine_gradient_ecotone_prior(
        vegetation,
        climate,
        use_observation_reliability=False,
        **common,
    )

    for index in (0, 1, 3):
        np.testing.assert_allclose(l4[index], l6[index])
    assert np.all(l6[2] >= l4[2])
    assert np.any(l6[2] > l4[2])


def test_mask_aware_reprojection_preserves_constant_values_at_valid_edge() -> None:
    source = np.full((5, 5), 7.0, dtype="float32")
    source_mask = np.zeros((5, 5), dtype=bool)
    source_mask[1:-1, 1:-1] = True
    source_profile = {
        "height": 5,
        "width": 5,
        "transform": Affine.translation(0.0, 5.0) * Affine.scale(1.0, -1.0),
        "crs": "EPSG:3857",
    }
    reference_profile = {
        "height": 10,
        "width": 10,
        "transform": Affine.translation(0.0, 5.0) * Affine.scale(0.5, -0.5),
        "crs": "EPSG:3857",
    }

    resampled, support, valid = ecotone_prior._resample_to_reference_mask_aware(
        source,
        source_profile,
        reference_profile,
        source_mask=source_mask,
    )

    assert np.any(valid)
    np.testing.assert_allclose(resampled[valid], 7.0, atol=1.0e-5)
    assert np.all(resampled[~valid] == 0.0)
    assert np.all(support[valid] >= ecotone_prior.MASK_AWARE_MINIMUM_SUPPORT)


@pytest.mark.parametrize(
    ("group", "expected"),
    (
        ("M0", (False, False, "none", False, False)),
        ("M1", (True, False, "concat", False, False)),
        ("M2", (True, False, "full", True, False)),
        ("M3", (True, False, "full", True, False)),
    ),
)
def test_paper_model_ablation_mapping(group: str, expected: tuple[bool, bool, str, bool, bool]) -> None:
    args = argparse.Namespace(ablation_group=group)
    _apply_ablation_group(args)
    actual = (
        args.use_climate,
        args.use_landcover,
        args.fusion_mode,
        args.use_physics_alignment,
        args.use_landcover_prior_fusion,
    )
    assert actual == expected
    assert args.ecotone_prior_variant == "L4"


@pytest.mark.parametrize(
    ("fusion_mode", "use_physics", "use_lc_fusion", "active"),
    (
        ("concat", False, False, (False, True, False, False)),
        ("full", False, True, (True, False, False, True)),
        ("full", True, True, (True, False, True, True)),
    ),
)
def test_pipeline_only_instantiates_modules_on_the_active_fusion_path(
    fusion_mode: str,
    use_physics: bool,
    use_lc_fusion: bool,
    active: tuple[bool, bool, bool, bool],
) -> None:
    model = EcologicalBoundaryPipeline(
        embed_dim=8,
        d_model=8,
        vegetation_depth=1,
        climate_depth=1,
        num_heads=2,
        use_climate=True,
        use_landcover=True,
        fusion_mode=fusion_mode,
        use_physics_alignment=use_physics,
        use_landcover_prior_fusion=use_lc_fusion,
    )
    actual = (
        not isinstance(model.veg_climate_fusion, nn.Identity),
        not isinstance(model.concat_fusion, nn.Identity),
        not isinstance(model.physics_alignment, nn.Identity),
        not isinstance(model.landcover_fusion, nn.Identity),
    )
    assert actual == active


def test_single_evidence_reliability_does_not_leak_disabled_evidence() -> None:
    shape = (3, 4)
    common = {
        "valid_mask": np.ones(shape, dtype=bool),
        "vegetation_observation_fraction": np.full(shape, 0.8, dtype="float32"),
        "climate_observation_fraction": np.full(shape, 0.7, dtype="float32"),
        "vegetation_evidence": np.linspace(0.0, 1.0, num=12, dtype="float32").reshape(shape),
        "lag_reliability": np.full(shape, 0.9, dtype="float32"),
        "evidence_weights": {
            "vegetation_gradient_weight": 1.0,
            "climate_gradient_weight": 0.0,
            "coupling_weight": 0.0,
        },
    }
    reliability_a, diagnostics_a = build_weak_label_reliability(
        climate_evidence=np.zeros(shape, dtype="float32"),
        coupling_evidence=np.zeros(shape, dtype="float32"),
        **common,
    )
    reliability_b, diagnostics_b = build_weak_label_reliability(
        climate_evidence=np.ones(shape, dtype="float32"),
        coupling_evidence=np.ones(shape, dtype="float32"),
        **common,
    )
    assert np.array_equal(reliability_a, reliability_b)
    assert diagnostics_a["active_agreement_evidence"] == ["vegetation"]
    assert diagnostics_b["q_lag_enabled"] is False
