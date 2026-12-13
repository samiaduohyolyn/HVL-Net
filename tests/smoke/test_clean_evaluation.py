"""Regression tests for process-clean evaluation inside the non-built task domain."""

from __future__ import annotations

import argparse
import csv
import math

import pytest
import torch

from diagnostics.landcover.evaluation import publication_metric_row
from experiments.artifacts import write_final_test_artifact
from metrics.ecological_metrics import probability_decile_monotonicity, soft_boundary_contrast
from metrics.probability_quality_metrics import probability_quality_metrics
from train_boundary import (
    CONFIG_DEFAULTS,
    _add_model_selection_metrics,
    _apply_observation_month_dropout,
    _best_score_from_log,
    _best_threshold_rows,
    _build_clean_evaluation_patch,
    _clean_valid_mask,
    _co_registered_climate_inputs,
    _ecotone_training_mask,
    _metrics_from_merged_maps,
    _mask_probability_to_clean_domain,
    _model_selection_score,
    _normalize_clean_full_map_references,
    _spatial_penalty,
    _threshold_sweep_rows_from_maps,
    _training_process_validity,
    _config_key_to_dest,
)


def test_shared_clean_evaluation_contract_excludes_only_the_predeclared_built_domain() -> None:
    generator = torch.Generator().manual_seed(211)
    vegetation = torch.rand(1, 12, 12, 5, 5, generator=generator)
    vegetation[:, :, 8] = 1.0
    vegetation[:, :, 9] = 0.0
    vegetation[:, :, 11] = 0.0
    climate = torch.rand(1, 12, 6, 5, 5, generator=generator)
    validity = torch.ones_like(climate)
    landcover = torch.zeros(1, 5, 5, dtype=torch.long)
    landcover[:, 2, 3] = 5
    args = argparse.Namespace(
        clean_vegetation_min_original_fraction=0.5,
        physics_broad_gradient_weight=0.5,
        physics_heterogeneity_weight=1.0,
        physics_local_kernel_size=3,
    )

    patch = _build_clean_evaluation_patch(
        vegetation=vegetation,
        climate=climate,
        aligned_climate_validity=validity,
        landcover=landcover,
        climate_stats=None,
        args=args,
    )

    assert patch["clean_valid_mask"].shape == (1, 1, 5, 5)
    assert not bool(patch["clean_valid_mask"][0, 0, 2, 3])
    assert int(patch["clean_valid_mask"].sum()) == 24
    assert set(patch) == {
        "clean_valid_mask",
        "veg_gradient_target",
        "climate_gradient_target",
        "veg_climate_coupling_target",
    }


def test_shared_full_map_reference_normalization_uses_one_common_valid_domain() -> None:
    valid = torch.ones(4, 4)
    valid[0, 0] = 0.0
    base = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    vegetation, climate, coupling = _normalize_clean_full_map_references(
        clean_valid_mask=valid,
        vegetation_gradient_target=base,
        climate_gradient_target=2.0 * base,
        coupling_target=3.0 * base,
    )

    assert vegetation[0, 0] == 0.0
    assert torch.allclose(vegetation, climate)
    assert torch.allclose(vegetation, coupling)
    assert float(vegetation.max()) == pytest.approx(1.0)


def test_encoder_climate_is_downsampled_from_the_same_process_extent() -> None:
    aligned = torch.arange(1 * 3 * 6 * 8 * 10, dtype=torch.float32).reshape(1, 3, 6, 8, 10)
    validity = torch.ones_like(aligned)

    encoder, encoder_validity, process, process_validity = _co_registered_climate_inputs(
        aligned,
        validity,
        encoder_size=(4, 5),
    )

    assert encoder.shape == (1, 3, 6, 4, 5)
    assert encoder_validity.shape == encoder.shape
    assert process.data_ptr() == aligned.data_ptr()
    assert process_validity.shape == aligned.shape
    assert torch.all(encoder_validity == 1.0)


def test_co_registered_climate_contract_rejects_misaligned_validity() -> None:
    aligned = torch.ones(1, 3, 6, 8, 10)
    validity = torch.ones(1, 3, 6, 7, 10)
    with pytest.raises(ValueError, match="exact"):
        _co_registered_climate_inputs(aligned, validity, encoder_size=(4, 5))


def test_default_clean_score_is_process_dominant_and_morphology_is_a_sanity_term() -> None:
    weights = {
        "rank": CONFIG_DEFAULTS["selection_rank_weight"],
        "topk": CONFIG_DEFAULTS["selection_topk_weight"],
        "monotonicity": CONFIG_DEFAULTS["selection_monotonicity_weight"],
        "contrast": CONFIG_DEFAULTS["selection_contrast_weight"],
        "probability": CONFIG_DEFAULTS["selection_probability_weight"],
        "morphology": CONFIG_DEFAULTS["selection_morphology_weight"],
    }
    assert sum(weights.values()) == pytest.approx(1.0)
    assert weights["morphology"] == pytest.approx(0.05)
    assert CONFIG_DEFAULTS["selection_probability_skill_weight"] == pytest.approx(1.0)


def test_soft_boundary_contrast_is_continuous_and_rejects_constant_maps() -> None:
    gradient = torch.linspace(0.0, 1.0, 64).reshape(1, 1, 8, 8)
    constant = torch.full_like(gradient, 0.5)
    aligned = gradient.clone()
    assert soft_boundary_contrast(constant, gradient) == pytest.approx(0.0, abs=1.0e-6)
    assert soft_boundary_contrast(aligned, gradient) > 0.0


def test_final_test_table_preserves_selected_spatial_metrics(tmp_path) -> None:
    metrics = {
        "predicted_boundary_ratio": 0.11,
        "small_component_ratio": 0.12,
        "mean_boundary_width": 1.3,
        "lc_diagnostic_f1": 0.9,
    }
    paths = {name: tmp_path / name for name in ("metrics", "tables")}
    paths["metrics"].mkdir()
    write_final_test_artifact(
        output_paths=paths,
        run={"method": "dummy_full"},
        protocol={},
        selection={"threshold": 0.3},
        metrics=publication_metric_row(metrics),
    )
    csv_path = paths["tables"] / "final_metrics_wide.csv"
    with csv_path.open(newline="", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    assert "lc_diagnostic_f1" not in row
    assert float(row["threshold"]) == pytest.approx(0.3)
    assert float(row["predicted_boundary_ratio"]) == pytest.approx(0.11)
    assert float(row["small_component_ratio"]) == pytest.approx(0.12)
    assert float(row["mean_boundary_width"]) == pytest.approx(1.3)


def test_legacy_lc_f1_cannot_restore_clean_checkpoint_score(tmp_path) -> None:
    log_path = tmp_path / "legacy.jsonl"
    log_path.write_text('{"f1": 0.99}\n', encoding="utf-8")
    assert _best_score_from_log(log_path, "generalized_ecotone_clean_score") == float("-inf")
    log_path.write_text('{"f1": 0.99, "generalized_ecotone_clean_score": 0.41}\n', encoding="utf-8")
    assert _best_score_from_log(log_path, "generalized_ecotone_clean_score") == pytest.approx(0.41)


def test_unknown_nested_config_key_is_rejected() -> None:
    with pytest.raises(KeyError, match="Unknown nested config key"):
        _config_key_to_dest("ecotone_prior.vegetation_gradient_weight")


def _selection_args() -> argparse.Namespace:
    return argparse.Namespace(
        selection_min_boundary_ratio=0.10,
        selection_max_boundary_ratio=0.30,
        selection_max_small_component_ratio=0.50,
        selection_min_mean_component_pixels=64.0,
        selection_max_mean_boundary_width=10.0,
        selection_max_overlap_disagreement=0.10,
        selection_rank_weight=0.25,
        selection_topk_weight=0.15,
        selection_monotonicity_weight=0.10,
        selection_contrast_weight=0.15,
        selection_probability_weight=0.15,
        selection_morphology_weight=0.20,
        selection_source_min_weight=0.30,
        selection_probability_skill_weight=0.70,
        topk_percent=10.0,
        tolerance_radius=1,
        small_component_pixels=4,
        spatial_connectivity=8,
        model_selection_primary_metric="generalized_ecotone_clean_score",
        use_ecotone_prior=True,
    )


def test_clean_valid_mask_uses_raw_vegetation_and_climate_support() -> None:
    vegetation = torch.zeros((1, 2, 12, 2, 2), dtype=torch.float32)
    vegetation[:, :, 9] = 255.0
    vegetation[:, :, 11] = 255.0

    # Two pixels have one genuine raw observation.
    for row, col in ((0, 0), (1, 0)):
        vegetation[0, 0, 8, row, col] = 1.0
        vegetation[0, 0, 9, row, col] = 0.0
        vegetation[0, 0, 11, row, col] = 0.0

    # This pixel is reconstructed-only and must not enter the clean domain.
    vegetation[0, 0, 8, 0, 1] = 1.0
    vegetation[0, 0, 9, 0, 1] = 2.0
    vegetation[0, 0, 11, 0, 1] = 5.0

    climate_validity = torch.ones((1, 2, 6, 2, 2), dtype=torch.float32)
    climate_validity[0, 0, 0, 1, 0] = 0.0
    clean = _clean_valid_mask(vegetation, climate_validity)

    expected = torch.tensor([[[[True, False], [False, False]]]])
    assert torch.equal(clean, expected)


def test_clean_valid_mask_requires_minimum_original_observation_fraction() -> None:
    vegetation = torch.zeros((1, 4, 12, 1, 2), dtype=torch.float32)
    vegetation[:, :, 9] = 2.0
    vegetation[:, :, 11] = 1.0
    for month in (0, 1):
        vegetation[0, month, 8, 0, 0] = 1.0
        vegetation[0, month, 9, 0, 0] = 0.0
        vegetation[0, month, 11, 0, 0] = 0.0
    vegetation[0, 0, 8, 0, 1] = 1.0
    vegetation[0, 0, 9, 0, 1] = 0.0
    vegetation[0, 0, 11, 0, 1] = 0.0
    climate_validity = torch.ones((1, 4, 6, 1, 2), dtype=torch.float32)

    clean = _clean_valid_mask(
        vegetation,
        climate_validity,
        min_vegetation_original_fraction=0.5,
    )

    assert torch.equal(clean, torch.tensor([[[[True, False]]]]))


def test_clean_valid_mask_excludes_built_up_but_keeps_cropland() -> None:
    vegetation = torch.zeros((1, 2, 12, 1, 2), dtype=torch.float32)
    vegetation[:, :, 8] = 1.0
    vegetation[:, :, 9] = 0.0
    vegetation[:, :, 11] = 0.0
    climate_validity = torch.ones((1, 2, 6, 1, 2), dtype=torch.float32)
    landcover = torch.tensor([[[4, 5]]], dtype=torch.long)

    clean = _clean_valid_mask(
        vegetation,
        climate_validity,
        landcover=landcover,
    )

    assert torch.equal(clean, torch.tensor([[[[True, False]]]]))


def test_probability_export_masks_pixels_outside_clean_domain() -> None:
    probability = torch.tensor([[[0.1, 0.9], [0.3, 0.7]]])
    clean = torch.tensor([[True, False], [False, True]])
    exported = _mask_probability_to_clean_domain(probability, clean)

    assert exported.shape == probability.shape
    assert float(exported[0, 0, 0]) == pytest.approx(0.1)
    assert float(exported[0, 1, 1]) == pytest.approx(0.7)
    assert torch.isnan(exported[0, 0, 1])
    assert torch.isnan(exported[0, 1, 0])


def test_threshold_sweep_carries_clean_overlap_metrics() -> None:
    probability = torch.linspace(0.0, 1.0, 64).reshape(1, 8, 8)
    clean = torch.ones_like(probability)
    overlap_count = torch.ones_like(probability)
    overlap_count[:, :4] = 2.0
    disagreement = torch.zeros_like(probability)
    disagreement[:, :4] = 0.2
    base_maps = {
        "weak_boundary": (probability > 0.5).float(),
        "clean_valid_mask": clean,
        "lc_diagnostic_mask": torch.zeros_like(probability),
        "ecological_target": probability,
        "veg_gradient_target": probability,
        "climate_gradient_target": probability,
        "veg_climate_coupling_target": probability,
        "crop_overlap_disagreement": disagreement,
        "crop_overlap_count": overlap_count,
    }

    row = _threshold_sweep_rows_from_maps(
        _selection_args(),
        probability,
        base_maps,
        thresholds=[0.5],
    )[0]

    assert row["crop_overlap_disagreement_mean"] == pytest.approx(0.2)
    assert row["crop_overlap_consistency"] == pytest.approx(0.8)
    assert row["crop_overlap_valid_ratio"] == pytest.approx(0.5)


def test_training_process_mask_and_observation_fractions_are_lc_independent() -> None:
    vegetation = torch.zeros((1, 2, 12, 1, 2), dtype=torch.float32)
    vegetation[:, :, 9] = 255.0
    vegetation[:, :, 11] = 255.0
    vegetation[0, 0, 8, 0, 0] = 1.0
    vegetation[0, 0, 9, 0, 0] = 0.0
    vegetation[0, 0, 11, 0, 0] = 0.0
    climate_validity = torch.zeros((1, 2, 6, 1, 2), dtype=torch.float32)
    climate_validity[0, 0, 0, 0, 0] = 1.0
    climate_validity[..., 0, 1] = 1.0

    valid, q_obs, q_clim = _training_process_validity(vegetation, climate_validity)
    assert torch.equal(valid, torch.tensor([[[[True, False]]]]))
    assert float(q_obs[0, 0, 0, 0]) == 0.5
    assert math.isclose(float(q_clim[0, 0, 0, 0]), 1.0 / 12.0, rel_tol=1.0e-6)

    supervision = torch.ones((1, 1, 1, 2), dtype=torch.bool)
    assert torch.equal(
        _ecotone_training_mask(vegetation, climate_validity, supervision),
        valid,
    )


def test_observation_dropout_is_repeatable_with_fixed_evaluation_seed() -> None:
    vegetation = torch.ones((2, 10, 12, 2, 2), dtype=torch.float32)
    climate = torch.ones((2, 10, 6, 1, 1), dtype=torch.float32)
    aligned = torch.ones((2, 10, 6, 2, 2), dtype=torch.float32)
    validity = torch.ones_like(aligned)

    generator_a = torch.Generator().manual_seed(2027)
    generator_b = torch.Generator().manual_seed(2027)
    outputs_a = _apply_observation_month_dropout(
        vegetation,
        climate,
        aligned,
        validity,
        0.3,
        generator=generator_a,
    )
    outputs_b = _apply_observation_month_dropout(
        vegetation,
        climate,
        aligned,
        validity,
        0.3,
        generator=generator_b,
    )
    for first, second in zip(outputs_a, outputs_b):
        assert torch.equal(first, second)


def test_clean_score_is_invariant_to_lc_and_l4_diagnostics() -> None:
    grid = torch.linspace(0.0, 1.0, 256, dtype=torch.float32).reshape(1, 1, 16, 16)
    boundary_prob = grid
    ecological = torch.flip(grid, dims=(-1,))
    vegetation_target = grid.square()
    climate_target = torch.sqrt(grid.clamp_min(1.0e-6))
    coupling_target = 0.5 * (vegetation_target + climate_target)
    clean_mask = torch.ones_like(grid, dtype=torch.bool)

    weak_a = (grid > 0.75).float()
    weak_b = (grid < 0.25).float()
    lc_mask_a = torch.ones_like(clean_mask)
    lc_mask_b = torch.zeros_like(clean_mask)
    lc_mask_b[..., :8, :] = True

    common = dict(
        boundary_prob=boundary_prob,
        clean_valid_mask=clean_mask,
        ecological_target=ecological,
        veg_gradient_target=vegetation_target,
        climate_gradient_target=climate_target,
        veg_climate_coupling_target=coupling_target,
        threshold=0.5,
        tolerance=1,
        topk_percent=10.0,
    )
    metrics_a = _metrics_from_merged_maps(
        weak_boundary=weak_a,
        lc_diagnostic_mask=lc_mask_a,
        ecotone_label=grid,
        ecotone_mask=torch.ones_like(clean_mask),
        landcover_transition_diagnostic=weak_a,
        **common,
    )
    metrics_b = _metrics_from_merged_maps(
        weak_boundary=weak_b,
        lc_diagnostic_mask=lc_mask_b,
        ecotone_label=None,
        ecotone_mask=None,
        landcover_transition_diagnostic=None,
        **common,
    )
    _add_model_selection_metrics(metrics_a, _selection_args())
    _add_model_selection_metrics(metrics_b, _selection_args())

    assert metrics_a["lc_diagnostic_f1"] != metrics_b["lc_diagnostic_f1"]
    clean_keys = (
        "veg_gradient_spearman",
        "veg_gradient_topk_overlap",
        "climate_gradient_spearman",
        "climate_gradient_topk_overlap",
        "veg_climate_coupling_topk_overlap",
        "veg_gradient_decile_monotonicity",
        "climate_gradient_decile_monotonicity",
        "veg_climate_coupling_decile_monotonicity",
        "veg_climate_coupling_soft_boundary_contrast",
        "clean_proxy_brier_score",
        "clean_proxy_probability_mass_alignment",
        "multiscale_small_component_ratio_mean",
        "soft_boundary_contrast_norm",
        "predicted_boundary_ratio",
        "small_component_ratio",
        "mean_boundary_width",
        "spatial_penalty",
        "generalized_ecotone_clean_score",
    )
    for key in clean_keys:
        assert metrics_a[key] == metrics_b[key], key


def test_spatial_penalty_ignores_prior_domain_belt_diagnostics() -> None:
    args = _selection_args()
    clean_metrics = {
        "predicted_boundary_ratio": 0.1,
        "small_component_ratio": 0.1,
        "mean_boundary_width": 2.0,
    }
    diagnostics_a = {**clean_metrics, "predicted_belt_ratio": 0.0, "mean_belt_width": 1.0}
    diagnostics_b = {**clean_metrics, "predicted_belt_ratio": 1.0, "mean_belt_width": 100.0}
    assert _spatial_penalty(diagnostics_a, args) == _spatial_penalty(diagnostics_b, args)


def test_morphology_penalizes_many_tiny_connected_components() -> None:
    args = _selection_args()
    coherent = {
        "predicted_boundary_ratio": 0.2,
        "small_component_ratio": 0.1,
        "multiscale_small_component_ratio_mean": 0.1,
        "mean_boundary_width": 2.0,
        "multiscale_mean_boundary_width": 2.0,
        "clean_proxy_valid_pixel_count": 10_000.0,
        "connected_components": 10.0,
    }
    fragmented = {**coherent, "connected_components": 1_000.0}

    assert _spatial_penalty(fragmented, args) > _spatial_penalty(coherent, args)
    assert fragmented["morphology_component_size_score"] < coherent[
        "morphology_component_size_score"
    ]


def test_lc_composite_cannot_select_checkpoint_or_threshold() -> None:
    args = _selection_args()
    args.model_selection_primary_metric = "composite"
    with pytest.raises(ValueError, match="process-clean"):
        _model_selection_score({"clean_score": 0.5}, args)


def test_clean_score_includes_fixed_and_multiscale_morphology() -> None:
    args = _selection_args()
    common = {
        "veg_climate_coupling_topk_overlap": 0.6,
        "veg_gradient_topk_overlap": 0.5,
        "climate_gradient_topk_overlap": 0.4,
        "veg_gradient_spearman": 0.3,
        "climate_gradient_spearman": 0.2,
        "veg_climate_coupling_spearman": 0.1,
        "veg_gradient_decile_monotonicity": 0.8,
        "climate_gradient_decile_monotonicity": 0.7,
        "veg_climate_coupling_decile_monotonicity": 0.6,
        "veg_gradient_soft_boundary_contrast": 0.2,
        "climate_gradient_soft_boundary_contrast": 0.1,
        "veg_gradient_standardized_soft_contrast": 0.7,
        "climate_gradient_standardized_soft_contrast": 0.4,
        "veg_climate_coupling_standardized_soft_contrast": 0.6,
        "veg_climate_coupling_boundary_contrast": 0.2,
        "veg_climate_coupling_soft_boundary_contrast": 0.3,
        "clean_proxy_probability_quality_score": 0.9,
        "clean_proxy_probability_mass_alignment": 0.8,
        "small_component_ratio": 0.1,
        "multiscale_small_component_ratio_mean": 0.1,
        "mean_boundary_width": 2.0,
        "multiscale_mean_boundary_width": 2.0,
        "crop_overlap_disagreement_mean": 0.01,
    }
    row_a = {
        **common,
        "threshold": 0.3,
        "predicted_boundary_ratio": 0.2,
        "lc_diagnostic_f1": 0.1,
        "lc_diagnostic_tolerant_f1": 0.1,
    }
    row_b = {
        **common,
        "threshold": 0.8,
        "predicted_boundary_ratio": 0.9,
        "lc_diagnostic_f1": 0.2,
        "lc_diagnostic_tolerant_f1": 0.2,
    }
    _add_model_selection_metrics(row_a, args)
    _add_model_selection_metrics(row_b, args)
    assert row_a["morphology_quality_score"] > row_b["morphology_quality_score"]
    assert row_a["generalized_ecotone_clean_score"] > row_b["generalized_ecotone_clean_score"]
    assert row_a["display_threshold_score"] > row_b["display_threshold_score"]
    assert _best_threshold_rows([row_a, row_b])[2]["threshold"] == 0.3
    assert (
        _best_threshold_rows(
            [row_a, row_b],
            main_probability_threshold=0.8,
        )[2]["threshold"]
        == 0.8
    )


def test_monotonicity_requires_a_material_decile_effect() -> None:
    probability = torch.linspace(0.0, 1.0, 1000).reshape(1, 1, 20, 50)
    material = probability.clone()
    negligible = 0.5 + probability * 1.0e-5
    assert probability_decile_monotonicity(probability, material) > 0.9
    assert probability_decile_monotonicity(probability, negligible) < 0.1


def test_probability_quality_penalizes_underprediction_and_uses_skill_score() -> None:
    target = torch.linspace(0.0, 0.8, 400).reshape(1, 1, 20, 20)
    calibrated = target.clone()
    under = target * 0.25
    calibrated_metrics = probability_quality_metrics(calibrated, target)
    under_metrics = probability_quality_metrics(under, target)
    assert calibrated_metrics["probability_mass_alignment"] == pytest.approx(1.0)
    assert under_metrics["probability_mass_deficit"] > 0.0
    assert under_metrics["probability_mass_alignment"] < 1.0
    assert calibrated_metrics["brier_skill_score"] > under_metrics["brier_skill_score"]
