"""Dummy-tensor unlabeled loss and metric smoke checks."""

from __future__ import annotations

import pytest
import torch

from losses.regularization_losses import (
    multiscale_probability_consistency_loss,
    probability_mass_band_loss,
    weak_prediction_consistency_loss,
)


def run_losses_metrics_smoke_check(device: str = "cpu") -> None:
    """Run loss/metric dummy checks through the tests namespace."""
    from losses.boundary_losses import run_loss_metrics_sanity_test

    run_loss_metrics_sanity_test(device=device)


def test_losses_metrics_cpu() -> None:
    """Pytest-friendly CPU loss and metric smoke check."""
    run_losses_metrics_smoke_check(device="cpu")


def test_probability_mass_band_penalizes_broad_and_severe_underprediction() -> None:
    target = torch.full((1, 1, 8, 8), 0.10)
    valid = torch.ones_like(target, dtype=torch.bool)
    calibrated = torch.full_like(target, 0.11)
    broad = torch.full_like(target, 0.70)
    under = torch.zeros_like(target)

    assert float(
        probability_mass_band_loss(
            calibrated,
            target,
            valid_mask=valid,
            over_margin=0.02,
            under_margin=0.04,
            under_weight=0.35,
        )
    ) == 0.0
    assert float(
        probability_mass_band_loss(
            broad,
            target,
            valid_mask=valid,
            over_margin=0.02,
            under_margin=0.04,
            under_weight=0.35,
        )
    ) > 0.0
    under_loss = probability_mass_band_loss(
        under,
        target,
        valid_mask=valid,
        over_margin=0.02,
        under_margin=0.04,
        under_weight=0.35,
    )
    broad_loss = probability_mass_band_loss(
        broad,
        target,
        valid_mask=valid,
        over_margin=0.02,
        under_margin=0.04,
        under_weight=0.35,
    )
    assert float(under_loss) > 0.0
    assert float(under_loss) < float(broad_loss)


def test_missing_observation_consistency_respects_reliability() -> None:
    teacher = torch.tensor([[[[0.2, 0.8]]]])
    student = torch.tensor([[[[0.2, 0.1]]]])
    reliability = torch.tensor([[[[1.0, 0.0]]]])

    assert float(
        weak_prediction_consistency_loss(
            student,
            teacher,
            reliability=reliability,
        )
    ) == 0.0


def test_multiscale_probability_consistency_matches_all_requested_scales() -> None:
    target = torch.tensor(
        [[[[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0],
           [1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]]]]
    )
    prediction = target.clone()
    assert float(
        multiscale_probability_consistency_loss(
            prediction,
            target,
            scales=(1, 2, 4),
        )
    ) == 0.0

    broad_error = torch.zeros_like(target)
    loss = multiscale_probability_consistency_loss(
        broad_error,
        target,
        scales=(1, 2, 4),
    )
    assert float(loss) > 0.0


def test_multiscale_probability_consistency_averages_instead_of_summing_scales() -> None:
    target = torch.ones(1, 1, 4, 4)
    prediction = torch.zeros_like(target)

    loss = multiscale_probability_consistency_loss(
        prediction,
        target,
        scales=(1, 2, 4),
    )

    assert float(loss) == pytest.approx(1.0)


def test_multiscale_probability_consistency_soft_abstains_by_reliability() -> None:
    target = torch.tensor([[[[0.2, 0.8], [0.2, 0.8]]]])
    prediction = torch.tensor([[[[0.2, 0.0], [0.2, 0.0]]]])
    reliability = torch.tensor([[[[1.0, 0.0], [1.0, 0.0]]]])

    assert float(
        multiscale_probability_consistency_loss(
            prediction,
            target,
            reliability=reliability,
            scales=(1, 2),
        )
    ) == 0.0
