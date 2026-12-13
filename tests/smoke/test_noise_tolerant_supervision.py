"""Regression checks for observation masking and robust weak supervision."""

from __future__ import annotations

import math

import torch

from losses.consistency_losses import embedding_gradient_consistency_loss
from losses.ecotone_belt_losses import (
    reliability_balanced_ecotone_soft_bce_loss,
    reliability_weighted_ecotone_soft_bce_loss,
)
from losses.regularization_losses import boundary_smoothness_loss, boundary_sparsity_loss
from models.fusion.physics_guided_alignment import PhysicsGuidedCrossAttention


def test_reliability_balanced_soft_bce_ignores_zero_confidence_pixels() -> None:
    logits = torch.tensor([[[[0.0, 0.0, -10.0]]]], requires_grad=True)
    label = torch.tensor([[[[1.0, 0.0, 1.0]]]])
    mask = torch.ones_like(label, dtype=torch.bool)
    reliability = torch.tensor([[[[1.0, 1.0, 0.0]]]])

    loss = reliability_balanced_ecotone_soft_bce_loss(
        logits,
        label,
        mask,
        reliability,
    )
    assert math.isclose(float(loss.detach()), math.log(2.0), rel_tol=1.0e-6)
    loss.backward()
    assert float(logits.grad[..., 2].abs().item()) == 0.0


def test_reliability_weighted_soft_bce_preserves_soft_label_base_rate() -> None:
    logits = torch.zeros((1, 1, 1, 2), requires_grad=True)
    label = torch.full_like(logits, 0.1)
    mask = torch.ones_like(label, dtype=torch.bool)
    reliability = torch.tensor([[[[1.0, 0.0]]]])

    loss = reliability_weighted_ecotone_soft_bce_loss(
        logits,
        label,
        mask,
        reliability,
    )
    assert math.isclose(float(loss.detach()), math.log(2.0), rel_tol=1.0e-6)
    loss.backward()
    assert float(logits.grad[..., 0].item()) > 0.0
    assert float(logits.grad[..., 1].abs().item()) == 0.0


def test_regularizers_only_use_valid_pixels_and_valid_endpoint_pairs() -> None:
    probability = torch.tensor([[[[0.0, 1.0, 0.0]]]])
    valid = torch.tensor([[[[True, False, True]]]])
    assert float(boundary_smoothness_loss(probability, valid_mask=valid)) == 0.0
    assert float(boundary_sparsity_loss(probability, valid_mask=valid)) == 0.0


def test_smoothness_is_stronger_where_evidence_is_unreliable() -> None:
    probability = torch.tensor([[[[0.0, 1.0]]]])
    reliable = torch.ones_like(probability)
    conflicting = torch.zeros_like(probability)

    reliable_loss = boundary_smoothness_loss(
        probability,
        reliability_weight=reliable,
    )
    conflicting_loss = boundary_smoothness_loss(
        probability,
        reliability_weight=conflicting,
    )
    assert float(conflicting_loss) > float(reliable_loss) > 0.0


def test_embedding_gradient_target_is_detached() -> None:
    logits = torch.randn((1, 1, 6, 6), requires_grad=True)
    embedding = torch.randn((1, 6, 6, 8), requires_grad=True)
    loss = embedding_gradient_consistency_loss(logits, embedding)
    loss.backward()
    assert logits.grad is not None
    assert embedding.grad is None


def test_physics_attention_returns_zero_when_all_climate_keys_are_invalid() -> None:
    attention = PhysicsGuidedCrossAttention(embed_dim=8, num_heads=2, dropout=0.0)
    vegetation = torch.randn((1, 2, 3, 8))
    climate = torch.randn_like(vegetation)
    descriptor = torch.randn_like(vegetation)
    invalid = torch.zeros((1, 2, 3), dtype=torch.bool)
    delta = attention(
        vegetation,
        climate,
        descriptor,
        climate_valid_mask=invalid,
    )
    assert torch.count_nonzero(delta) == 0
