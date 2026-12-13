"""Author-source and unified-protocol checks for deep comparison models."""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest
import torch

from classical_ml_baselines import (
    MAIN_TABLE_METHODS as CLASSICAL_MAIN_TABLE_METHODS,
    _extract_full_features,
    _feature_names,
    _validate_unified_comparison_protocol as validate_ml_protocol,
    reliability_sample_weights,
)
from models.official_baselines import (
    OFFICIAL_SOURCE_SPECS,
    _adapt_utae_binary_logit_head,
    build_official_baseline,
    default_official_source_root,
)
from losses.boundary_losses import EcologicalBoundaryLoss
from semantic_segmentation_baselines import (
    MAIN_TABLE_METHODS as DEEP_MAIN_TABLE_METHODS,
    _validate_unified_comparison_protocol as validate_deep_protocol,
    _shared_full_objective_forward,
    UNetBaseline,
    build_full_feature_tensor,
    build_full_temporal_tensor,
    feature_names,
    masked_bce_dice_loss,
    temporal_feature_names,
)


def test_utae_binary_adapter_removes_only_the_final_relu() -> None:
    core = torch.nn.Module()
    core.out_conv = torch.nn.Module()
    core.out_conv.conv = torch.nn.Module()
    core.out_conv.conv.conv = torch.nn.Sequential(
        torch.nn.Conv2d(4, 4, 1),
        torch.nn.ReLU(),
        torch.nn.Conv2d(4, 1, 1),
        torch.nn.ReLU(),
    )

    _adapt_utae_binary_logit_head(core)

    assert isinstance(core.out_conv.conv.conv[-2], torch.nn.Conv2d)
    assert isinstance(core.out_conv.conv.conv[-1], torch.nn.Identity)
    assert isinstance(core.out_conv.conv.conv[1], torch.nn.ReLU)


def _protocol_namespace(**overrides: object) -> argparse.Namespace:
    values: dict[str, object] = {
        "training_target": "ecotone_label",
        "ecotone_prior_variant": "L4",
        "baseline_loss": "reliability_weighted",
        "ecotone_loss_type": "reliability_weighted",
        "dice_weight": 0.0,
        "experiment_protocol": "paper",
        "epochs": 16,
        "steps_per_epoch": 500,
        "batch_size": 1,
        "train_patch_size": 64,
        "patch_size": 64,
        "climate_patch_size": 32,
        "full_map_eval_patch_size": 64,
        "full_map_eval_stride": 32,
        "full_map_eval_merge_mode": "gaussian",
        "stride": 32,
        "merge_mode": "gaussian",
        "merge_sigma_scale": 0.25,
        "boundary_threshold": 0.3,
        "temporal_model_input_size": 64,
        "lr": 0.0001,
        "weight_decay": 0.0001,
        "grad_max_norm": 1.0,
        "ecotone_belt_weight": 1.0,
        "vegetation_gradient_weight": 0.1,
        "embedding_gradient_weight": 0.0,
        "physics_gradient_weight": 0.1,
        "smoothness_weight": 0.03,
        "sparsity_weight": 0.0,
        "probability_mass_weight": 0.05,
        "multiscale_consistency_weight": 0.05,
        "multiscale_consistency_scales": [1, 2, 4],
        "weak_consistency_weight": 0.1,
        "weak_consistency_month_dropout": 0.15,
        "aux_landcover_weight": 0.0,
        "weak_landcover_weight": 0.0,
        "seed": 17,
        "train_patches": 4000,
        "pixels_per_patch": 75,
        "max_train_samples": 300000,
        "stratified_index_stride": 16,
        "use_stratified_ecotone_sampler": True,
        "use_reliability_aware_sampling": True,
        "use_spatially_balanced_sampling": True,
        "use_ecotone_patch_filter": True,
        "train_years": [2018, 2019, 2020, 2021, 2022, 2023],
        "val_years": [2024],
        "test_years": [2025],
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def test_unified_protocol_rejects_config_bypasses() -> None:
    validate_deep_protocol(_protocol_namespace())
    validate_ml_protocol(_protocol_namespace())
    with pytest.raises(ValueError, match="training_target"):
        validate_deep_protocol(_protocol_namespace(training_target="weak_boundary"))
    with pytest.raises(ValueError, match="ecotone_prior_variant"):
        validate_deep_protocol(_protocol_namespace(ecotone_prior_variant="L1"))
    with pytest.raises(ValueError, match="baseline_loss"):
        validate_deep_protocol(_protocol_namespace(baseline_loss="soft_bce"))
    with pytest.raises(ValueError, match="physics_gradient_weight"):
        validate_deep_protocol(_protocol_namespace(physics_gradient_weight=0.0))
    with pytest.raises(ValueError, match="lr"):
        validate_deep_protocol(_protocol_namespace(lr=0.0003))
    with pytest.raises(ValueError, match="test_years"):
        validate_ml_protocol(_protocol_namespace(test_years=[2024]))
    with pytest.raises(ValueError, match="train_patches"):
        validate_ml_protocol(_protocol_namespace(train_patches=512))
    with pytest.raises(ValueError, match="pixels_per_patch"):
        validate_ml_protocol(_protocol_namespace(pixels_per_patch=512))
    with pytest.raises(ValueError, match="trained from scratch"):
        validate_deep_protocol(_protocol_namespace(official_pretrained=True))
    with pytest.raises(ValueError, match="fixed main-table set"):
        validate_deep_protocol(_protocol_namespace(methods=["unsupported_method"]))


def test_main_table_method_sets_are_frozen() -> None:
    assert CLASSICAL_MAIN_TABLE_METHODS == ("random_forest_full", "xgboost_full")
    assert DEEP_MAIN_TABLE_METHODS == (
        "unet_full",
        "segformer_b2_full",
        "utae_full",
        "tsvit_full",
        "vistaformer_full",
        "unetformer_full",
        "unetmamba_full",
    )


def test_official_source_manifest_pins_requested_papers() -> None:
    assert OFFICIAL_SOURCE_SPECS["unetformer_full"].doi == "10.1016/j.isprsjprs.2022.06.008"
    assert OFFICIAL_SOURCE_SPECS["unetmamba_full"].doi == "10.1109/LGRS.2024.3505193"
    assert OFFICIAL_SOURCE_SPECS["vistaformer_full"].repository.endswith("/VistaFormer")
    assert OFFICIAL_SOURCE_SPECS["tsvit_full"].doi == "10.1109/CVPR52729.2023.01004"
    assert OFFICIAL_SOURCE_SPECS["utae_full"].doi == "10.1109/ICCV48922.2021.00483"
    assert all(len(spec.commit) == 40 for spec in OFFICIAL_SOURCE_SPECS.values())


def test_shared_full_temporal_adapter_contract() -> None:
    vegetation = torch.rand(2, 6, 12, 8, 10)
    vegetation[:, :, 9] = 0.0
    vegetation[:, :, 11] = 0.0
    climate = torch.rand(2, 3, 6, 4, 5)
    landcover = torch.randint(0, 13, (2, 8, 10))
    features = build_full_temporal_tensor(vegetation, climate, landcover)
    assert features.shape == (2, 6, len(temporal_feature_names()), 8, 10)
    assert torch.isfinite(features).all()


def test_main_table_feature_adapters_are_landcover_invariant() -> None:
    vegetation = torch.rand(1, 6, 12, 8, 10)
    vegetation[:, :, 9] = 0.0
    vegetation[:, :, 11] = 0.0
    climate = torch.rand(1, 3, 6, 4, 5)
    lc_a = torch.zeros(1, 8, 10, dtype=torch.long)
    lc_b = torch.full((1, 8, 10), 12, dtype=torch.long)

    static_a = build_full_feature_tensor(vegetation, climate, lc_a)
    static_b = build_full_feature_tensor(vegetation, climate, lc_b)
    temporal_a = build_full_temporal_tensor(vegetation, climate, lc_a)
    temporal_b = build_full_temporal_tensor(vegetation, climate, lc_b)
    classical_a = _extract_full_features(vegetation, climate, lc_a)
    classical_b = _extract_full_features(vegetation, climate, lc_b)

    assert static_a.shape[1] == len(feature_names())
    assert temporal_a.shape[2] == len(temporal_feature_names())
    assert classical_a.shape[-1] == len(_feature_names())
    assert torch.equal(static_a, static_b)
    assert torch.equal(temporal_a, temporal_b)
    assert (classical_a == classical_b).all()


def test_unified_deep_baseline_loss_preserves_probability_scale() -> None:
    logits = torch.zeros(1, 1, 2, 3, requires_grad=True)
    target = torch.tensor([[[[0.0, 0.2, 1.0], [1.0, 0.8, 0.0]]]])
    mask = torch.ones_like(target, dtype=torch.bool)
    reliability = torch.tensor([[[[1.0, 0.5, 0.8], [0.9, 0.4, 1.0]]]])
    args = argparse.Namespace(baseline_loss="reliability_weighted", dice_weight=0.0, bce_weight=1.0)
    loss, diagnostics = masked_bce_dice_loss(logits, target, mask, args, reliability=reliability)
    loss.backward()
    assert torch.isfinite(loss)
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert diagnostics["dice_loss"] == 0.0
    assert diagnostics["reliability_weighted_bce_loss"] > 0.0


def test_deep_baseline_full_objective_has_shared_output_components() -> None:
    generator = torch.Generator().manual_seed(37)
    vegetation = torch.rand(1, 4, 12, 16, 16, generator=generator)
    vegetation[:, :, 8] = 1.0
    vegetation[:, :, 9] = 0.0
    vegetation[:, :, 10] = 0.0
    vegetation[:, :, 11] = 0.0
    climate = torch.rand(1, 4, 6, 16, 16, generator=generator)
    landcover = torch.zeros(1, 16, 16, dtype=torch.long)
    target = torch.rand(1, 1, 16, 16, generator=generator)
    mask = torch.ones_like(target, dtype=torch.bool)
    reliability = torch.rand(1, 1, 16, 16, generator=generator)
    model = UNetBaseline(in_channels=len(feature_names()), base_channels=2).train()
    loss_fn = EcologicalBoundaryLoss(
        weak_consistency_weight=0.0,
        multiscale_consistency_scales=(1, 2),
    )
    features = build_full_feature_tensor(vegetation, climate, landcover)

    logits, loss, parts = _shared_full_objective_forward(
        model=model,
        method="unet_full",
        loss_fn=loss_fn,
        vegetation=vegetation,
        climate=climate,
        landcover=landcover,
        complete_features=features,
        aligned_climate_validity=torch.ones_like(climate),
        target=target,
        train_mask=mask,
        reliability=reliability,
        climate_stats={},
    )

    loss.backward()
    assert logits.shape == target.shape
    assert torch.isfinite(loss)
    assert parts["ecotone_belt_loss"] > 0.0
    assert parts["vegetation_gradient_loss"] >= 0.0
    assert parts["physics_gradient_loss"] >= 0.0
    assert parts["smoothness_loss"] >= 0.0
    assert parts["multiscale_consistency_loss"] >= 0.0


def test_classical_regressors_use_reliability_without_rebalancing_label_mass() -> None:
    reliability = torch.tensor([1.0, 0.0, 0.5, 1.0]).numpy()
    weights = reliability_sample_weights(reliability)
    assert weights.shape == reliability.shape
    assert weights[1] == 0.0
    assert weights.mean() == pytest.approx(1.0)
    assert (weights >= 0.0).all()


def _require_official_source(method: str) -> Path:
    spec = OFFICIAL_SOURCE_SPECS[method]
    source = default_official_source_root() / spec.key
    if not (source / ".official-source.json").exists():
        pytest.skip("Pinned author source was not fetched in this checkout.")
    return source


@pytest.mark.parametrize(
    ("method", "input_shape", "input_size", "extra"),
    (
        ("unetformer_full", (1, 20, 64, 64), 64, {"unetformer_window_size": 2}),
        ("utae_full", (1, 4, 24, 32, 32), 32, {}),
        ("vistaformer_full", (1, 4, 20, 8, 8), 8, {}),
        ("tsvit_full", (1, 4, 20, 8, 8), 8, {"tsvit_patch_size": 2}),
    ),
)
def test_available_official_models_return_one_logit_map(
    method: str,
    input_shape: tuple[int, ...],
    input_size: int,
    extra: dict[str, int],
) -> None:
    _require_official_source(method)
    model = build_official_baseline(
        method,
        in_channels=int(input_shape[2] if len(input_shape) == 5 else input_shape[1]),
        input_size=input_size,
        source_root=default_official_source_root(),
        pretrained=False,
        **extra,
    ).eval()
    with torch.no_grad():
        output = model(torch.rand(*input_shape))
    assert output.shape == (1, 1, input_shape[-2], input_shape[-1])
    assert torch.isfinite(output).all()


def test_unetformer_rejects_a_32_pixel_training_input() -> None:
    source = _require_official_source("unetformer_full")
    with pytest.raises(ValueError, match="input_size > 32"):
        build_official_baseline(
            "unetformer_full",
            in_channels=20,
            input_size=32,
            source_root=source.parent,
            pretrained=False,
            unetformer_window_size=1,
        )
