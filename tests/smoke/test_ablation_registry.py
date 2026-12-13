from __future__ import annotations

import argparse

import pytest

from experiments.ablation_registry import (
    MAIN_MODEL_GROUP,
    REGISTERED_PROCESS_DESCRIPTOR_ANCHOR_SCALE,
    apply_ablation_group,
    paper_ablation_groups,
)


def _args(group: str, **values: object) -> argparse.Namespace:
    defaults: dict[str, object] = {
        "weak_label_shift_pixels": 0,
        "weak_label_mask_dropout": 0.0,
        "observation_month_dropout": 0.0,
    }
    defaults.update(values)
    return argparse.Namespace(ablation_group=group, **defaults)


def test_paper_ablation_matrix_is_minimal_and_stable() -> None:
    assert MAIN_MODEL_GROUP == "M3"
    assert paper_ablation_groups() == (
        "M0",
        "M1",
        "M2",
        "M3",
        "WS-SOFT",
        "WS-RELIABILITY",
        "WS-FULL",
        "ROBUST-SHIFT",
        "ROBUST-MASK",
        "ROBUST-MISSING",
    )


@pytest.mark.parametrize("group", paper_ablation_groups())
def test_every_registered_group_disables_descriptor_anchor_even_with_legacy_input(
    group: str,
) -> None:
    args = _args(group, process_descriptor_anchor_scale=0.25)

    apply_ablation_group(args)

    assert args.process_descriptor_anchor_scale == pytest.approx(
        REGISTERED_PROCESS_DESCRIPTOR_ANCHOR_SCALE
    )


@pytest.mark.parametrize(
    ("group", "expected"),
    [
        ("M0", (False, "none", False, False, 0.0)),
        ("M1", (True, "concat", False, False, 0.0)),
        ("M2", (True, "full", True, False, 0.0)),
        ("M3", (True, "full", True, True, 0.0)),
    ],
)
def test_m0_to_m3_change_only_the_model_path(
    group: str,
    expected: tuple[bool, str, bool, bool, float],
) -> None:
    args = _args(group.lower())
    apply_ablation_group(args)

    assert args.ablation_group == group
    assert args.ecotone_prior_variant == "L4"
    assert args.use_ecotone_prior is True
    assert args.use_landcover is False
    assert args.use_landcover_prior_fusion is False
    assert (
        args.use_climate,
        args.fusion_mode,
        args.use_physics_alignment,
        args.use_lagged_physics,
        args.process_descriptor_anchor_scale,
    ) == expected


def test_ws_soft_and_reliability_differ_only_in_bce_weighting() -> None:
    soft = _args("ws_soft")
    reliability = _args("WS-Reliability")
    apply_ablation_group(soft)
    apply_ablation_group(reliability)

    assert soft.ablation_group == "WS-SOFT"
    assert reliability.ablation_group == "WS-RELIABILITY"
    assert soft.ecotone_loss_type == "soft_bce"
    assert reliability.ecotone_loss_type == "reliability_weighted"

    ignored = {"ablation_group", "ecotone_loss_type"}
    assert {
        key: value for key, value in vars(soft).items() if key not in ignored
    } == {
        key: value for key, value in vars(reliability).items() if key not in ignored
    }
    for name in (
        "aux_landcover_weight",
        "weak_landcover_weight",
        "vegetation_gradient_weight",
        "embedding_gradient_weight",
        "physics_gradient_weight",
        "smoothness_weight",
        "sparsity_weight",
        "probability_mass_weight",
        "multiscale_consistency_weight",
        "weak_consistency_weight",
    ):
        assert getattr(soft, name) == 0.0
    assert soft.ecotone_belt_weight == pytest.approx(1.0)
    assert soft.use_stratified_ecotone_sampler is True
    assert soft.use_reliability_aware_sampling is False
    assert soft.use_spatially_balanced_sampling is False


def test_ws_full_restores_complete_objective_and_sampling() -> None:
    args = _args(
        "WS-Full",
        weak_label_shift_pixels=9,
        weak_label_mask_dropout=0.8,
        observation_month_dropout=0.7,
    )
    apply_ablation_group(args)

    assert args.ecotone_loss_type == "reliability_weighted"
    assert args.vegetation_gradient_weight == pytest.approx(0.1)
    assert args.physics_gradient_weight == pytest.approx(0.1)
    assert args.smoothness_weight == pytest.approx(0.03)
    assert args.probability_mass_weight == pytest.approx(0.05)
    assert args.multiscale_consistency_weight == pytest.approx(0.05)
    assert args.weak_consistency_weight == pytest.approx(0.1)
    assert args.use_reliability_aware_sampling is True
    assert args.use_spatially_balanced_sampling is True
    assert args.use_landcover is False
    assert args.ecotone_prior_variant == "L4"
    assert args.weak_label_shift_pixels == 0
    assert args.weak_label_mask_dropout == 0.0
    assert args.observation_month_dropout == 0.0


def test_ws_full_is_exactly_the_m3_reference() -> None:
    m3 = _args("M3")
    full = _args("WS-FULL")
    apply_ablation_group(m3)
    apply_ablation_group(full)

    ignored = {"ablation_group"}
    assert {key: value for key, value in vars(m3).items() if key not in ignored} == {
        key: value for key, value in vars(full).items() if key not in ignored
    }


@pytest.mark.parametrize(
    ("group", "field", "value"),
    [
        ("ROBUST-SHIFT", "weak_label_shift_pixels", 2),
        ("ROBUST-MASK", "weak_label_mask_dropout", 0.30),
        ("ROBUST-MISSING", "observation_month_dropout", 0.30),
    ],
)
def test_robustness_groups_apply_one_corruption_to_ws_full(
    group: str,
    field: str,
    value: float,
) -> None:
    full = _args("WS-FULL")
    perturbed = _args(group)
    apply_ablation_group(full)
    apply_ablation_group(perturbed)

    assert getattr(perturbed, field) == pytest.approx(value)
    ignored = {"ablation_group", field}
    assert {
        key: value for key, value in vars(full).items() if key not in ignored
    } == {
        key: value for key, value in vars(perturbed).items() if key not in ignored
    }


@pytest.mark.parametrize(
    "retired",
    ["L1", "L5", "P1", "O6", "S3", "N4", "D2", "R9", "M4", "M5", "M6", "A5", "W4"],
)
def test_retired_groups_are_rejected(retired: str) -> None:
    with pytest.raises(ValueError, match="Unknown or retired ablation group"):
        apply_ablation_group(_args(retired))
