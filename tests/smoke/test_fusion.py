"""Dummy-tensor fusion smoke checks."""

from __future__ import annotations

import pytest
import torch


def test_climate_encoder_masks_invalid_values_and_weights_temporal_support() -> None:
    from models.encoders.climate.encoder import ClimateEncoder

    torch.manual_seed(31)
    encoder = ClimateEncoder(
        d_model=8,
        embed_dim=8,
        depth=1,
        num_heads=2,
        dropout=0.0,
        max_pixels_per_chunk=2,
    ).eval()
    climate = torch.randn(1, 6, 6, 2, 2)
    altered = climate.clone()
    altered[:, 2] = 1.0e4
    validity = torch.ones(1, 6, 6, 4, 4)
    validity[:, 2] = 0.0

    with torch.no_grad():
        reference = encoder(climate, valid_mask=validity)
        candidate = encoder(altered, valid_mask=validity)
        unmasked = encoder(altered)

    assert torch.allclose(reference, candidate, atol=1.0e-6, rtol=1.0e-6)
    assert not torch.allclose(reference, unmasked, atol=1.0e-5, rtol=1.0e-5)


def run_physics_fusion_smoke_check(device: str = "cpu") -> None:
    """Run vegetation-climate physics-guided fusion smoke checks."""
    from models.fusion.physics_guided_alignment import run_physics_guided_alignment_smoke_test

    run_physics_guided_alignment_smoke_test(device=device)


def run_landcover_fusion_smoke_check(device: str = "cpu") -> None:
    """Run static landcover-prior fusion smoke checks."""
    from models.fusion.landcover_prior_fusion import run_landcover_prior_fusion_smoke_test

    run_landcover_prior_fusion_smoke_test(device=device)


def test_physics_fusion_cpu() -> None:
    """Pytest-friendly CPU physics fusion smoke check."""
    run_physics_fusion_smoke_check(device="cpu")


def test_process_fusion_uses_a_reliability_bounded_descriptor_residual() -> None:
    from models.ecotone_pipeline import EcologicalBoundaryPipeline
    from train_boundary import _process_fusion_stats

    torch.manual_seed(61)
    model = EcologicalBoundaryPipeline(
        embed_dim=8,
        d_model=8,
        vegetation_depth=1,
        climate_depth=1,
        num_heads=2,
        use_climate=True,
        use_landcover=False,
        fusion_mode="full",
        use_physics_alignment=True,
        use_landcover_prior_fusion=False,
        # Exercise the optional adapter explicitly; paper runs keep it at 0.
        process_descriptor_anchor_scale=0.25,
    ).eval()
    vegetation = torch.rand(1, 8, 12, 8, 8)
    vegetation[:, :, 9] = 0.0
    vegetation[:, :, 11] = 0.0
    climate = torch.rand(1, 8, 6, 4, 4)
    process_climate = torch.rand(1, 8, 6, 8, 8)
    process_validity = torch.ones_like(process_climate)
    landcover = torch.zeros(1, 8, 8, dtype=torch.long)
    with torch.no_grad():
        outputs = model(
            vegetation,
            climate,
            landcover,
            process_climate=process_climate,
            process_climate_valid_mask=process_validity,
        )
        expected = model.veg_climate_fusion(outputs["z_veg"], outputs["z_climate"])

    assert outputs["process_reliability"].shape == (1, 8, 8, 1)
    assert outputs["process_raw_gate"].shape == (1, 8, 8, 1)
    assert outputs["process_attention_delta"].shape == expected.shape
    assert outputs["process_descriptor_delta"].shape == expected.shape
    assert outputs["process_gated_delta"].shape == expected.shape
    assert outputs["process_effective_delta"].shape == expected.shape
    assert outputs["process_residual_cap_scale"].shape == (1, 8, 8, 1)
    assert outputs["process_base_state"].shape == expected.shape
    assert torch.allclose(
        outputs["z_vc"],
        expected + outputs["process_effective_delta"],
        atol=1.0e-6,
        rtol=1.0e-6,
    )
    residual_rms = outputs["process_effective_delta"].square().mean(dim=-1).sqrt()
    state_rms = expected.square().mean(dim=-1).sqrt()
    assert torch.all(residual_rms <= 0.25 * state_rms + 1.0e-6)
    assert torch.all(outputs["process_residual_cap_scale"] > 0.0)
    assert torch.all(outputs["process_residual_cap_scale"] <= 1.0)

    stats = _process_fusion_stats(outputs)
    expected_diagnostics = {
        "process_attention_delta_to_state_norm_ratio",
        "process_descriptor_delta_to_state_norm_ratio",
        "process_raw_gate_low_saturation_ratio",
        "process_raw_gate_high_saturation_ratio",
        "process_gate_p05",
        "process_gate_p50",
        "process_gate_p95",
        "process_gate_low_saturation_ratio",
        "process_gate_high_saturation_ratio",
        "process_delta_cap_hit_ratio",
        "process_lag_ppt_0_mean_weight",
        "process_lag_water_balance_1_mean_weight",
        "process_lag_soil_2_mean_weight",
        "process_lag_neg_vpd_mean_month",
    }
    assert expected_diagnostics <= set(stats)


def test_process_descriptor_anchor_defaults_to_disabled() -> None:
    from models.ecotone_pipeline import EcologicalBoundaryPipeline
    from models.fusion.physics_guided_alignment import PhysicsGuidedAlignmentUnit

    unit = PhysicsGuidedAlignmentUnit(embed_dim=8, num_heads=2)
    pipeline = EcologicalBoundaryPipeline(
        embed_dim=8,
        d_model=8,
        vegetation_depth=1,
        climate_depth=1,
        num_heads=2,
        use_climate=True,
        use_landcover=False,
        fusion_mode="full",
        use_physics_alignment=True,
        use_landcover_prior_fusion=False,
    )

    assert unit.descriptor_anchor_scale == pytest.approx(0.0)
    assert pipeline.physics_alignment.descriptor_anchor_scale == pytest.approx(0.0)


def test_lag_attention_is_anchored_to_observed_response_strength() -> None:
    from models.fusion.physics_guided_alignment import ClimatePhysicalDescriptor

    descriptor = ClimatePhysicalDescriptor(
        embed_dim=8,
        hidden_dim=8,
        lag_months=(0, 1, 2),
        lag_response_prior_strength=1.0,
        lag_attention_temperature=0.75,
    )
    for parameter in descriptor.lag_score_mlp.parameters():
        parameter.data.zero_()
    indicators = torch.zeros(
        1,
        3,
        1,
        1,
        descriptor.driver_count,
        descriptor.driver_feature_dim,
    )
    # Both vegetation indices agree with every positively oriented driver at lag 2.
    indicators[:, 2, :, :, :, 1:] = 1.0

    _pooled, weights = descriptor._pool_lag_indicators(indicators)

    assert weights is not None
    assert torch.all(weights[0, :, 0, 0].argmax(dim=0) == 2)
    assert torch.all(weights[0, 2, 0, 0].detach() > 0.5)


def test_landcover_fusion_cpu() -> None:
    """Pytest-friendly CPU landcover fusion smoke check."""
    run_landcover_fusion_smoke_check(device="cpu")


def test_landcover_context_is_initialized_as_exact_residual_fallback() -> None:
    from models.fusion.landcover_prior_fusion import LandcoverPriorFusion

    torch.manual_seed(67)
    fusion = LandcoverPriorFusion(embed_dim=8, num_heads=2).eval()
    vegetation_climate = torch.randn(1, 5, 7, 8)
    landcover = torch.randn_like(vegetation_climate)
    with torch.no_grad():
        result = fusion(vegetation_climate, landcover, return_aux=True)

    assert torch.count_nonzero(result["delta_land"]) == 0
    assert torch.allclose(result["z_all"], vegetation_climate, atol=1.0e-7, rtol=0.0)


def test_pipeline_exposes_landcover_gate_and_delta_for_redundancy_audit() -> None:
    from models.ecotone_pipeline import EcologicalBoundaryPipeline

    torch.manual_seed(71)
    model = EcologicalBoundaryPipeline(
        embed_dim=8,
        d_model=8,
        vegetation_depth=1,
        climate_depth=1,
        num_heads=2,
        use_climate=True,
        use_landcover=True,
        fusion_mode="full",
        use_physics_alignment=False,
        use_landcover_prior_fusion=True,
    ).eval()
    vegetation = torch.rand(1, 8, 12, 8, 8)
    climate = torch.rand(1, 8, 6, 4, 4)
    landcover = torch.randint(0, 6, (1, 8, 8))

    with torch.no_grad():
        outputs = model(vegetation, climate, landcover)

    assert outputs["landcover_gate"].shape == (1, 8, 8, 1)
    assert outputs["landcover_delta"].shape == outputs["z_vc"].shape
    assert outputs["landcover_normalized_delta"].shape == outputs["z_vc"].shape
    assert outputs["landcover_effective_delta"].shape == outputs["z_vc"].shape
    assert torch.allclose(outputs["z_all"], outputs["z_vc"], atol=1.0e-7, rtol=0.0)


def test_landcover_context_is_uncertainty_conditioned_and_residual_bounded() -> None:
    from models.fusion.landcover_prior_fusion import LandcoverPriorFusion

    torch.manual_seed(72)
    fusion = LandcoverPriorFusion(
        embed_dim=8,
        num_heads=2,
        max_gate=0.20,
        max_residual_ratio=0.10,
        uncertainty_floor=0.0,
        uncertainty_power=2.0,
    ).eval()
    torch.nn.init.normal_(fusion.cross_attention.output[0].weight, std=0.02)
    state = torch.randn(1, 7, 7, 8)
    landcover = torch.randn_like(state)
    reliable = torch.ones(1, 7, 7, 1)
    uncertain = torch.zeros_like(reliable)
    with torch.no_grad():
        high_quality = fusion(state, landcover, reliable, return_aux=True)
        low_quality = fusion(state, landcover, uncertain, return_aux=True)

    assert torch.count_nonzero(high_quality["gate_land"]) == 0
    assert torch.count_nonzero(high_quality["effective_delta_land"]) == 0
    assert torch.all(low_quality["gate_land"] <= 0.20 + 1.0e-7)
    assert float(high_quality["gate_land"].mean()) < float(low_quality["gate_land"].mean())
    residual_rms = low_quality["effective_delta_land"].square().mean(dim=-1).sqrt()
    state_rms = state.square().mean(dim=-1).sqrt()
    assert torch.all(residual_rms <= 0.10 * state_rms + 1.0e-6)


def test_landcover_raw_delta_cannot_bypass_the_gate_by_growing() -> None:
    from models.fusion.landcover_prior_fusion import LandcoverPriorFusion

    torch.manual_seed(74)
    fusion = LandcoverPriorFusion(
        embed_dim=8,
        num_heads=2,
        max_gate=0.20,
        max_residual_ratio=0.10,
        uncertainty_floor=0.0,
    ).eval()
    torch.nn.init.normal_(fusion.cross_attention.output[0].weight, std=100.0)
    torch.nn.init.normal_(fusion.cross_attention.output[0].bias, std=100.0)
    state = torch.randn(2, 6, 7, 8)
    landcover = torch.randn_like(state)
    uncertain = torch.zeros(2, 6, 7, 1)

    with torch.no_grad():
        result = fusion(state, landcover, uncertain, return_aux=True)

    raw_rms = result["delta_land"].square().mean(dim=-1).sqrt()
    normalized_rms = result["normalized_delta_land"].square().mean(dim=-1).sqrt()
    effective_rms = result["effective_delta_land"].square().mean(dim=-1).sqrt()
    state_rms = state.square().mean(dim=-1).sqrt()
    assert float(raw_rms.mean()) > 10.0 * float(state_rms.mean())
    assert torch.all(normalized_rms <= state_rms + 1.0e-5)
    assert torch.all(effective_rms <= 0.10 * state_rms + 1.0e-6)


def test_landcover_context_does_not_backpropagate_into_process_trunk() -> None:
    from models.fusion.landcover_prior_fusion import LandcoverPriorFusion

    torch.manual_seed(75)
    fusion = LandcoverPriorFusion(embed_dim=8, num_heads=2).train()
    torch.nn.init.normal_(fusion.cross_attention.output[0].weight, std=0.02)
    state = torch.randn(1, 5, 6, 8, requires_grad=True)
    landcover = torch.randn_like(state, requires_grad=True)
    result = fusion(
        state,
        landcover,
        dynamic_reliability=torch.zeros(1, 5, 6, 1),
        return_aux=True,
    )

    context_gradient = torch.autograd.grad(
        result["effective_delta_land"].sum(),
        state,
        allow_unused=True,
    )[0]
    assert context_gradient is None or torch.count_nonzero(context_gradient) == 0


def test_landcover_only_shortcut_baseline_ignores_vegetation_values() -> None:
    from models.ecotone_pipeline import EcologicalBoundaryPipeline

    torch.manual_seed(73)
    model = EcologicalBoundaryPipeline(
        embed_dim=8,
        d_model=8,
        vegetation_depth=1,
        climate_depth=1,
        num_heads=2,
        use_climate=False,
        use_landcover=True,
        fusion_mode="landcover_only",
        use_physics_alignment=False,
        use_landcover_prior_fusion=False,
    ).eval()
    vegetation_a = torch.rand(1, 8, 12, 8, 8)
    vegetation_b = torch.rand_like(vegetation_a) * 100.0
    climate = torch.rand(1, 8, 6, 4, 4)
    landcover = torch.randint(0, 6, (1, 8, 8))

    with torch.no_grad():
        output_a = model(vegetation_a, climate, landcover)["boundary_logits"]
        output_b = model(vegetation_b, climate, landcover)["boundary_logits"]

    assert torch.allclose(output_a, output_b, atol=0.0, rtol=0.0)


def test_physical_descriptor_ablation_masks_only_requested_descriptor_family() -> None:
    """Optional descriptor masks keep capacity fixed when diagnosing the module."""
    from models.fusion.physics_guided_alignment import ClimatePhysicalDescriptor

    common = {
        "embed_dim": 16,
        "hidden_dim": 16,
        "lag_months": (0, 1, 2),
        "use_lagged_physics": True,
    }
    full = ClimatePhysicalDescriptor(**common)
    no_balance = ClimatePhysicalDescriptor(
        **common,
        use_hydrothermal_balance_descriptor=False,
    )
    no_stress = ClimatePhysicalDescriptor(
        **common,
        use_water_stress_descriptor=False,
    )
    no_memory = ClimatePhysicalDescriptor(
        **common,
        use_cumulative_water_memory_descriptor=False,
    )
    parameter_counts = {
        sum(parameter.numel() for parameter in module.parameters())
        for module in (full, no_balance, no_stress, no_memory)
    }
    assert len(parameter_counts) == 1

    climate = torch.rand(2, 8, 6, 6, 8) + 0.1
    vegetation = torch.rand(2, 8, 12, 6, 8)
    vegetation[:, :, 9] = 0.0
    vegetation[:, :, 11] = 0.0
    balance_indicators, _ = no_balance._physical_indicators(climate, vegetation, climate_stats=None)
    stress_indicators, _ = no_stress._physical_indicators(climate, vegetation, climate_stats=None)
    memory_indicators, _ = no_memory._physical_indicators(climate, vegetation, climate_stats=None)
    balance_driver_features = balance_indicators[..., : full.lag_indicator_dim].reshape(
        *balance_indicators.shape[:-1],
        full.driver_count,
        full.driver_feature_dim,
    )
    stress_driver_features = stress_indicators[..., : full.lag_indicator_dim].reshape(
        *stress_indicators.shape[:-1],
        full.driver_count,
        full.driver_feature_dim,
    )
    assert torch.count_nonzero(balance_driver_features[..., 1, :]) == 0
    assert torch.count_nonzero(stress_driver_features[..., 2:, :]) == 0
    assert torch.count_nonzero(memory_indicators[..., full.lag_indicator_dim :]) == 0


def test_lag_descriptor_pairs_vegetation_t_with_climate_t_minus_lag() -> None:
    """The lag mechanism must recover an explicit synthetic two-month response."""
    from models.fusion.physics_guided_alignment import ClimatePhysicalDescriptor

    torch.manual_seed(37)
    steps = 36
    forcing = torch.randn(steps)
    climate = torch.zeros(1, steps, 6, 4, 4)
    climate[0, :, 0] = forcing.view(steps, 1, 1)
    vegetation = torch.zeros(1, steps, 12, 4, 4)
    delayed = torch.zeros(steps)
    delayed[2:] = forcing[:-2]
    vegetation[0, :, 0] = delayed.view(steps, 1, 1)
    vegetation[0, :, 1] = delayed.view(steps, 1, 1)
    vegetation[:, :, 8] = 8.0
    vegetation[:, :, 9] = 0.0
    vegetation[:, :, 11] = 0.0
    descriptor = ClimatePhysicalDescriptor(embed_dim=16, lag_months=(0, 1, 2))
    indicators = descriptor._compute_lagged_indicators(
        climate,
        vegetation,
        (0, 1, 2),
    )
    ppt_ndvi_response = indicators[0, :, 0, 0, 0, 1]
    assert int(torch.argmax(ppt_ndvi_response).item()) == 2
    assert float(ppt_ndvi_response[2]) > 0.95


def test_process_descriptor_rejects_broad_unregistered_climate_context() -> None:
    from models.fusion.physics_guided_alignment import ClimatePhysicalDescriptor

    descriptor = ClimatePhysicalDescriptor(embed_dim=8)
    climate = torch.rand(1, 12, 6, 4, 4)
    vegetation = torch.rand(1, 12, 12, 8, 8)
    with pytest.raises(ValueError, match="exact vegetation grid"):
        descriptor._physical_indicators(climate, vegetation, climate_stats=None)


def test_sign_reversed_water_response_is_not_treated_as_reliable_process_evidence() -> None:
    from models.fusion.physics_guided_alignment import ClimatePhysicalDescriptor

    torch.manual_seed(43)
    steps = 36
    forcing = torch.randn(steps)
    climate = torch.zeros(1, steps, 6, 2, 2)
    climate[0, :, 0] = forcing.view(steps, 1, 1)
    vegetation = torch.zeros(1, steps, 12, 2, 2)
    vegetation[0, :, 0] = (-forcing).view(steps, 1, 1)
    vegetation[0, :, 1] = (-forcing).view(steps, 1, 1)
    vegetation[:, :, 8] = 8.0
    vegetation[:, :, 9] = 0.0
    vegetation[:, :, 11] = 0.0
    descriptor = ClimatePhysicalDescriptor(
        embed_dim=8,
        lag_months=(0, 1, 2),
        use_lagged_physics=False,
    )

    _indicators, _weights, reliability = descriptor._physical_indicators(
        climate,
        vegetation,
        climate_stats=None,
        return_reliability=True,
    )

    assert float(reliability.detach().max()) < 1.0e-5


def test_physical_response_uses_vegetation_qa_confidence() -> None:
    from models.fusion.physics_guided_alignment import ClimatePhysicalDescriptor

    vegetation = torch.zeros(1, 4, 12, 2, 2)
    vegetation[:, 0, 8] = 8.0
    vegetation[:, 0, 9] = 0.0
    vegetation[:, 0, 11] = 0.0
    vegetation[:, 1, 9] = 1.0
    vegetation[:, 1, 10] = 4.0
    vegetation[:, 1, 11] = 1.0
    vegetation[:, 2, 9] = 2.0
    vegetation[:, 2, 10] = 4.0
    vegetation[:, 2, 11] = 0.0
    vegetation[:, 3, 9] = 255.0
    vegetation[:, 3, 10] = 255.0
    vegetation[:, 3, 11] = 255.0
    descriptor = ClimatePhysicalDescriptor(embed_dim=8)

    _response, confidence = descriptor._vegetation_response_on_climate_grid(
        vegetation,
        climate_size=(1, 1),
    )

    assert float(confidence[0, 0, 0, 0]) == pytest.approx(1.0)
    assert float(confidence[0, 2, 0, 0]) == pytest.approx(0.0)
    assert 0.0 < float(confidence[0, 1, 0, 0]) < 1.0
    assert float(confidence[0, 3, 0, 0]) == pytest.approx(0.0)


def test_physical_descriptors_ignore_climate_values_without_raw_support() -> None:
    from models.fusion.physics_guided_alignment import ClimatePhysicalDescriptor

    torch.manual_seed(53)
    climate = torch.rand(1, 12, 6, 4, 4) + 0.1
    altered = climate.clone()
    altered[:, 4] = 1.0e4
    vegetation = torch.rand(1, 12, 12, 4, 4)
    vegetation[:, :, 9] = 0.0
    vegetation[:, :, 11] = 0.0
    validity = torch.ones(1, 12, 6, 4, 4)
    validity[:, 4] = 0.0
    descriptor = ClimatePhysicalDescriptor(embed_dim=16, lag_months=(0, 1, 2))
    reference, _ = descriptor._physical_indicators(
        climate,
        vegetation,
        climate_stats=None,
        climate_valid_mask=validity,
    )
    candidate, _ = descriptor._physical_indicators(
        altered,
        vegetation,
        climate_stats=None,
        climate_valid_mask=validity,
    )
    assert torch.allclose(reference, candidate, atol=1.0e-5, rtol=1.0e-5)
