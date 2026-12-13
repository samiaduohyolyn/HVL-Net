"""Legacy LC-derived objectives, isolated from the paper's main losses."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor
from torch.nn import functional as F

from .boundaries import landcover_to_diagnostic_boundary


def _validate_logits(boundary_logits: Tensor) -> None:
    if boundary_logits.dim() != 4 or boundary_logits.shape[1] != 1:
        raise ValueError(f"Expected boundary_logits [B,1,H,W], got {tuple(boundary_logits.shape)}.")


def _masked_average(loss_map: Tensor, mask: Tensor) -> Tensor:
    weights = mask.to(dtype=loss_map.dtype, device=loss_map.device)
    if weights.shape != loss_map.shape:
        raise ValueError("Loss mask shape must match the elementwise loss map.")
    return (loss_map * weights).sum() / weights.sum().clamp_min(1.0)


def weak_landcover_boundary_loss(
    boundary_logits: Tensor,
    landcover: Tensor,
    weight: float = 1.0,
    pos_weight: float | Tensor | None = None,
    focal_gamma: float = 2.0,
    ignore_index: int = 12,
    unknown_index: int = 0,
    weak_boundary_dilation: int = 0,
    weak_boundary_ignore_ids: Sequence[int] | None = None,
    weak_boundary_majority_kernel: int = 3,
    weak_boundary_min_patch_pixels: int = 9,
    weak_boundary_connectivity: int = 4,
    weak_boundary_ignore_buffer: int = 1,
    veg_features: Tensor | None = None,
    weak_boundary_veg_gradient_quantile: float | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Diagnostic-only focal BCE against a WorldCover-derived edge target."""
    _validate_logits(boundary_logits)
    if tuple(landcover.shape) != (boundary_logits.shape[0], *boundary_logits.shape[-2:]):
        raise ValueError("landcover must have shape [B,H,W] matching boundary logits.")
    target, valid_mask = landcover_to_diagnostic_boundary(
        landcover,
        ignore_index=ignore_index,
        unknown_index=unknown_index,
        dilation=weak_boundary_dilation,
        ignore_ids=weak_boundary_ignore_ids,
        majority_kernel=weak_boundary_majority_kernel,
        min_patch_pixels=weak_boundary_min_patch_pixels,
        connectivity=weak_boundary_connectivity,
        ignore_buffer=weak_boundary_ignore_buffer,
        veg_features=veg_features,
        veg_gradient_quantile=weak_boundary_veg_gradient_quantile,
    )
    target = target.to(dtype=boundary_logits.dtype, device=boundary_logits.device)
    valid_mask = valid_mask.to(device=boundary_logits.device)
    positive_weight = None if pos_weight is None else torch.as_tensor(
        pos_weight, dtype=boundary_logits.dtype, device=boundary_logits.device
    )
    loss_map = F.binary_cross_entropy_with_logits(
        boundary_logits, target, pos_weight=positive_weight, reduction="none"
    )
    if focal_gamma > 0.0:
        probability = torch.sigmoid(boundary_logits)
        target_probability = probability * target + (1.0 - probability) * (1.0 - target)
        loss_map *= (1.0 - target_probability).clamp(0.0, 1.0).pow(float(focal_gamma))
    raw_loss = _masked_average(loss_map, valid_mask)
    weighted_loss = raw_loss * float(weight)
    valid_count = valid_mask.float().sum().clamp_min(1.0)
    return weighted_loss, {
        "weak_landcover_loss": raw_loss.detach(),
        "weak_landcover_weighted_loss": weighted_loss.detach(),
        "weak_landcover_valid_ratio": valid_mask.float().mean().detach(),
        "weak_landcover_positive_ratio": ((target * valid_mask.float()).sum() / valid_count).detach(),
    }


def auxiliary_landcover_transition_diagnostic_loss(
    boundary_logits: Tensor,
    landcover_transition_diagnostic: Tensor,
    valid_mask: Tensor | None = None,
) -> Tensor:
    """Diagnostic-only BCE against the L0 LC transition map."""
    _validate_logits(boundary_logits)
    label = landcover_transition_diagnostic.to(
        dtype=boundary_logits.dtype,
        device=boundary_logits.device,
    ).clamp(0.0, 1.0)
    if label.shape != boundary_logits.shape:
        raise ValueError(
            "Expected landcover_transition_diagnostic "
            f"{tuple(boundary_logits.shape)}, got {tuple(label.shape)}."
        )
    loss_map = F.binary_cross_entropy_with_logits(boundary_logits, label, reduction="none")
    if valid_mask is None:
        return loss_map.mean()
    return _masked_average(loss_map, valid_mask.to(device=boundary_logits.device).bool())


__all__ = ["auxiliary_landcover_transition_diagnostic_loss", "weak_landcover_boundary_loss"]
