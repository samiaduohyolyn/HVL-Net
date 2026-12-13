"""Weak supervision losses for generalized ecological transition-zone soft labels."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

def _validate_prior_shapes(boundary_logits: Tensor, label: Tensor, mask: Tensor | None = None) -> None:
    if boundary_logits.dim() != 4 or boundary_logits.shape[1] != 1:
        raise ValueError(f"Expected boundary_logits [B,1,H,W], got {tuple(boundary_logits.shape)}.")
    if label.shape != boundary_logits.shape:
        raise ValueError(f"Expected label shape {tuple(boundary_logits.shape)}, got {tuple(label.shape)}.")
    if mask is not None and mask.shape != boundary_logits.shape:
        raise ValueError(f"Expected mask shape {tuple(boundary_logits.shape)}, got {tuple(mask.shape)}.")


def _masked_mean(loss_map: Tensor, mask: Tensor | None, reference: Tensor) -> Tensor:
    if mask is None:
        return loss_map.mean()
    weights = mask.to(dtype=loss_map.dtype, device=loss_map.device)
    if weights.shape != loss_map.shape:
        raise ValueError("Mask shape must match the elementwise loss map.")
    # Avoid CUDA boolean indexing, which can allocate an extra compacted tensor.
    denom = weights.sum().clamp_min(1.0)
    return (loss_map * weights).sum() / denom


def ecotone_soft_bce_loss(
    boundary_logits: Tensor,
    ecotone_label: Tensor,
    ecotone_mask: Tensor,
) -> Tensor:
    """BCE-with-logits against soft ecotone belt labels over supervised pixels."""
    _validate_prior_shapes(boundary_logits, ecotone_label, ecotone_mask)
    label = ecotone_label.to(dtype=boundary_logits.dtype, device=boundary_logits.device).clamp(0.0, 1.0)
    mask = ecotone_mask.to(device=boundary_logits.device).bool()
    loss_map = F.binary_cross_entropy_with_logits(boundary_logits, label, reduction="none")
    return _masked_mean(loss_map, mask, boundary_logits)


def reliability_weighted_ecotone_soft_bce_loss(
    boundary_logits: Tensor,
    ecotone_label: Tensor,
    ecotone_mask: Tensor,
    reliability: Tensor | None = None,
) -> Tensor:
    """Reliability-weighted soft BCE without altering the label base rate.

    Unlike :func:`reliability_balanced_ecotone_soft_bce_loss`, this objective
    does not normalize positive and negative soft-label mass separately.  It
    therefore keeps the sigmoid scale tied to the continuous weak-label scale
    instead of turning it into an equal-prior ranking score.
    """
    _validate_prior_shapes(boundary_logits, ecotone_label, ecotone_mask)
    if reliability is not None:
        _validate_prior_shapes(boundary_logits, reliability, ecotone_mask)

    label = ecotone_label.to(
        dtype=boundary_logits.dtype,
        device=boundary_logits.device,
    ).clamp(0.0, 1.0)
    mask = ecotone_mask.to(device=boundary_logits.device).bool()
    if reliability is None:
        confidence = torch.ones_like(boundary_logits)
    else:
        confidence = torch.nan_to_num(
            reliability.to(dtype=boundary_logits.dtype, device=boundary_logits.device),
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        ).clamp(0.0, 1.0)
    weights = confidence * mask.to(dtype=boundary_logits.dtype)
    loss_map = F.binary_cross_entropy_with_logits(boundary_logits, label, reduction="none")
    return (loss_map * weights).sum() / weights.sum().clamp_min(1.0)


def reliability_balanced_ecotone_soft_bce_loss(
    boundary_logits: Tensor,
    ecotone_label: Tensor,
    ecotone_mask: Tensor,
    reliability: Tensor | None = None,
    eps: float = 1.0e-6,
) -> Tensor:
    """Reliability-weighted soft BCE balanced by positive/negative label mass.

    Soft targets can be strongly imbalanced even when the number of supervised
    pixels is large.  This loss normalizes the positive and negative terms
    separately, so a large low-prior background cannot overwhelm the ecotone
    evidence.  ``reliability`` is an observation/process confidence map in
    ``[0, 1]``; zero-confidence pixels contribute no gradient.
    """
    _validate_prior_shapes(boundary_logits, ecotone_label, ecotone_mask)
    if reliability is not None:
        _validate_prior_shapes(boundary_logits, reliability, ecotone_mask)
    if float(eps) <= 0.0:
        raise ValueError("eps must be positive.")

    label = ecotone_label.to(dtype=boundary_logits.dtype, device=boundary_logits.device).clamp(0.0, 1.0)
    mask = ecotone_mask.to(device=boundary_logits.device).bool()
    if reliability is None:
        confidence = torch.ones_like(boundary_logits)
    else:
        confidence = torch.nan_to_num(
            reliability.to(dtype=boundary_logits.dtype, device=boundary_logits.device),
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        ).clamp(0.0, 1.0)
    confidence = confidence * mask.to(dtype=boundary_logits.dtype)

    positive_weight = confidence * label
    negative_weight = confidence * (1.0 - label)
    positive_loss = F.softplus(-boundary_logits)
    negative_loss = F.softplus(boundary_logits)
    positive_term = (positive_weight * positive_loss).sum() / positive_weight.sum().clamp_min(float(eps))
    negative_term = (negative_weight * negative_loss).sum() / negative_weight.sum().clamp_min(float(eps))
    return 0.5 * (positive_term + negative_term)


def ecotone_focal_loss(
    boundary_logits: Tensor,
    ecotone_label: Tensor,
    ecotone_mask: Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> Tensor:
    """Soft-label focal BCE for sparse ecotone belt supervision."""
    _validate_prior_shapes(boundary_logits, ecotone_label, ecotone_mask)
    label = ecotone_label.to(dtype=boundary_logits.dtype, device=boundary_logits.device).clamp(0.0, 1.0)
    mask = ecotone_mask.to(device=boundary_logits.device).bool()
    bce = F.binary_cross_entropy_with_logits(boundary_logits, label, reduction="none")
    prob = torch.sigmoid(boundary_logits)
    pt = prob * label + (1.0 - prob) * (1.0 - label)
    alpha_factor = alpha * label + (1.0 - alpha) * (1.0 - label)
    loss_map = alpha_factor * (1.0 - pt).clamp(0.0, 1.0).pow(float(gamma)) * bce
    return _masked_mean(loss_map, mask, boundary_logits)


# Backward-compatible re-export.  The LC-derived objective is implemented in
# ``diagnostics.landcover.losses`` and is not part of the L4 objective.
