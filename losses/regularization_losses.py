"""Regularization losses for ecological boundary intensity maps."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F


def _as_boundary_map(boundary_prob: Tensor) -> Tensor:
    """Validate and return [B, 1, H, W] boundary probabilities."""
    if boundary_prob.dim() != 4 or boundary_prob.shape[1] != 1:
        raise ValueError(
            "Expected boundary probabilities with shape [B, 1, H, W], "
            f"got {tuple(boundary_prob.shape)}."
        )
    return torch.nan_to_num(boundary_prob, nan=0.0, posinf=1.0, neginf=0.0)


def _spatial_uncertainty_weight(
    reliability_weight: Tensor,
    size: tuple[int, int],
    minimum_weight: float,
) -> Tensor:
    """Give uncertain evidence more spatial regularization without disabling reliable pixels."""
    if reliability_weight.dim() == 3:
        reliability_weight = reliability_weight.unsqueeze(1)
    if reliability_weight.dim() != 4:
        raise ValueError("reliability_weight must have shape [B, H, W] or [B, C, H, W].")
    if reliability_weight.shape[1] != 1:
        reliability_weight = reliability_weight.mean(dim=1, keepdim=True)
    reliability_weight = torch.nan_to_num(
        reliability_weight.float(),
        nan=0.0,
        posinf=1.0,
        neginf=0.0,
    )
    if tuple(reliability_weight.shape[-2:]) != tuple(size):
        reliability_weight = F.interpolate(
            reliability_weight,
            size=size,
            mode="bilinear",
            align_corners=False,
        )
    floor = float(minimum_weight)
    if not 0.0 <= floor <= 1.0:
        raise ValueError("minimum_weight must be in [0, 1].")
    uncertainty = 1.0 - reliability_weight.clamp(0.0, 1.0)
    return floor + (1.0 - floor) * uncertainty


def _valid_boundary_mask(valid_mask: Tensor | None, boundary_prob: Tensor) -> Tensor | None:
    """Normalize an optional spatial mask to ``[B,1,H,W]``."""
    if valid_mask is None:
        return None
    if valid_mask.dim() == 3:
        valid_mask = valid_mask.unsqueeze(1)
    if valid_mask.dim() != 4:
        raise ValueError("valid_mask must have shape [B,H,W] or [B,C,H,W].")
    if valid_mask.shape[0] != boundary_prob.shape[0]:
        raise ValueError("valid_mask batch size must match boundary_prob.")
    if valid_mask.shape[1] != 1:
        valid_mask = valid_mask.any(dim=1, keepdim=True)
    if tuple(valid_mask.shape[-2:]) != tuple(boundary_prob.shape[-2:]):
        valid_mask = F.interpolate(
            valid_mask.float(),
            size=boundary_prob.shape[-2:],
            mode="nearest",
        )
    return valid_mask.to(device=boundary_prob.device).bool()


def _masked_pair_mean(values: Tensor, pair_valid: Tensor | None, zero: Tensor) -> Tensor:
    if values.numel() == 0:
        return zero
    if pair_valid is None:
        return values.mean()
    weights = pair_valid.to(device=values.device, dtype=values.dtype)
    return (values * weights).sum() / weights.sum().clamp_min(1.0)


def boundary_smoothness_loss(
    boundary_prob: Tensor,
    reliability_weight: Tensor | None = None,
    valid_mask: Tensor | None = None,
    minimum_weight: float = 0.25,
) -> Tensor:
    """Reliability-controlled total variation for boundary probability maps.

    Low-reliability or conflicting evidence receives stronger spatial
    regularization, while reliable pixels retain a non-zero baseline penalty.
    Unlike the historical ``1 - soft_label`` weighting, high-probability
    ecotone pixels are not automatically exempted from smoothness.
    """
    boundary_prob = _as_boundary_map(boundary_prob)
    valid = _valid_boundary_mask(valid_mask, boundary_prob)
    dx = (boundary_prob[..., :, 1:] - boundary_prob[..., :, :-1]).abs()
    dy = (boundary_prob[..., 1:, :] - boundary_prob[..., :-1, :]).abs()

    if reliability_weight is not None:
        smooth_weight = _spatial_uncertainty_weight(
            reliability_weight,
            boundary_prob.shape[-2:],
            minimum_weight,
        ).to(device=boundary_prob.device, dtype=boundary_prob.dtype)
        dx_weight = 0.5 * (smooth_weight[..., :, 1:] + smooth_weight[..., :, :-1])
        dy_weight = 0.5 * (smooth_weight[..., 1:, :] + smooth_weight[..., :-1, :])
        dx = dx * dx_weight
        dy = dy * dy_weight

    zero = boundary_prob.sum() * 0.0
    dx_valid = None if valid is None else valid[..., :, 1:] & valid[..., :, :-1]
    dy_valid = None if valid is None else valid[..., 1:, :] & valid[..., :-1, :]
    dx_loss = _masked_pair_mean(dx, dx_valid, zero)
    dy_loss = _masked_pair_mean(dy, dy_valid, zero)
    return dx_loss + dy_loss


def multiscale_probability_consistency_loss(
    boundary_prob: Tensor,
    soft_target: Tensor,
    valid_mask: Tensor | None = None,
    reliability: Tensor | None = None,
    scales: tuple[int, ...] = (1, 2, 4),
) -> Tensor:
    """Match predicted and weak-target probability mass at several spatial scales.

    Each scale uses non-overlapping average pooling. Invalid observations are
    excluded from both pooled probabilities, and evidence reliability provides
    continuous soft abstention instead of deleting conflicting pixels.
    """
    boundary_prob = _as_boundary_map(boundary_prob)
    soft_target = _as_boundary_map(soft_target).to(
        device=boundary_prob.device,
        dtype=boundary_prob.dtype,
    ).clamp(0.0, 1.0)
    if tuple(soft_target.shape[-2:]) != tuple(boundary_prob.shape[-2:]):
        soft_target = F.interpolate(
            soft_target,
            size=boundary_prob.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
    if soft_target.shape != boundary_prob.shape:
        raise ValueError("soft_target must match boundary_prob after spatial alignment.")

    normalized_scales = tuple(int(scale) for scale in scales)
    if not normalized_scales or any(scale <= 0 for scale in normalized_scales):
        raise ValueError("scales must contain positive integers.")

    valid = _valid_boundary_mask(valid_mask, boundary_prob)
    valid_weight = (
        torch.ones_like(boundary_prob)
        if valid is None
        else valid.to(device=boundary_prob.device, dtype=boundary_prob.dtype)
    )
    if reliability is None:
        reliability_weight = torch.ones_like(boundary_prob)
    else:
        reliability_weight = _as_boundary_map(reliability).to(
            device=boundary_prob.device,
            dtype=boundary_prob.dtype,
        )
        if tuple(reliability_weight.shape[-2:]) != tuple(boundary_prob.shape[-2:]):
            reliability_weight = F.interpolate(
                reliability_weight,
                size=boundary_prob.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        if reliability_weight.shape != boundary_prob.shape:
            raise ValueError("reliability must match boundary_prob after spatial alignment.")
        reliability_weight = torch.nan_to_num(
            reliability_weight,
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        ).clamp(0.0, 1.0)

    support_weight = valid_weight * reliability_weight
    total = boundary_prob.sum() * 0.0
    active_scales = 0
    height, width = boundary_prob.shape[-2:]
    for scale in normalized_scales:
        if scale > height or scale > width:
            continue
        active_scales += 1
        support_fraction = F.avg_pool2d(
            support_weight,
            kernel_size=scale,
            stride=scale,
        )
        denominator = support_fraction.clamp_min(1.0e-6)
        pooled_prediction = (
            F.avg_pool2d(
                boundary_prob * support_weight,
                kernel_size=scale,
                stride=scale,
            )
            / denominator
        )
        pooled_target = (
            F.avg_pool2d(
                soft_target * support_weight,
                kernel_size=scale,
                stride=scale,
            )
            / denominator
        )
        total = total + (
            (pooled_prediction - pooled_target).abs() * support_fraction
        ).sum() / support_fraction.sum().clamp_min(1.0)
    if active_scales == 0:
        return boundary_prob.sum() * 0.0
    # Averaging keeps the configured weight invariant to how many resolutions
    # are requested. The historical sum silently tripled the contribution for
    # the default scales (1, 2, 4).
    return total / float(active_scales)


def boundary_sparsity_loss(boundary_prob: Tensor, valid_mask: Tensor | None = None) -> Tensor:
    """Penalize dense map-wide boundary activation."""
    boundary_prob = _as_boundary_map(boundary_prob)
    valid = _valid_boundary_mask(valid_mask, boundary_prob)
    if valid is None:
        return boundary_prob.mean()
    weights = valid.to(dtype=boundary_prob.dtype)
    return (boundary_prob * weights).sum() / weights.sum().clamp_min(1.0)


def probability_mass_band_loss(
    boundary_prob: Tensor,
    soft_target: Tensor,
    valid_mask: Tensor | None = None,
    reliability: Tensor | None = None,
    over_margin: float = 0.02,
    under_margin: float = 0.04,
    under_weight: float = 0.35,
) -> Tensor:
    """Keep probability mass inside an asymmetric weak-target tolerance band.

    Broad overprediction remains the dominant failure mode, so excess mass has
    unit strength.  A wider lower margin and a smaller ``under_weight`` correct
    severe underprediction without forcing the model to reproduce the uncertain
    weak-label mass exactly.
    """
    if float(over_margin) < 0.0 or float(under_margin) < 0.0:
        raise ValueError("Probability-mass margins must be non-negative.")
    if float(under_weight) < 0.0:
        raise ValueError("under_weight must be non-negative.")
    boundary_prob = _as_boundary_map(boundary_prob)
    soft_target = _as_boundary_map(soft_target).to(
        device=boundary_prob.device,
        dtype=boundary_prob.dtype,
    ).clamp(0.0, 1.0)
    if soft_target.shape != boundary_prob.shape:
        raise ValueError("soft_target must match boundary_prob.")
    valid = _valid_boundary_mask(valid_mask, boundary_prob)
    weights = torch.ones_like(boundary_prob)
    if valid is not None:
        weights = weights * valid.to(dtype=boundary_prob.dtype)
    if reliability is not None:
        reliability = _as_boundary_map(reliability).to(
            device=boundary_prob.device,
            dtype=boundary_prob.dtype,
        )
        if reliability.shape != boundary_prob.shape:
            raise ValueError("reliability must match boundary_prob.")
        weights = weights * torch.nan_to_num(
            reliability,
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        ).clamp(0.0, 1.0)
    denominator = weights.sum().clamp_min(1.0)
    predicted_mass = (boundary_prob * weights).sum() / denominator
    target_mass = (soft_target * weights).sum() / denominator
    over = torch.relu(predicted_mass - target_mass - float(over_margin)).square()
    under = torch.relu(target_mass - predicted_mass - float(under_margin)).square()
    return over + float(under_weight) * under


def weak_prediction_consistency_loss(
    student_probability: Tensor,
    teacher_probability: Tensor,
    valid_mask: Tensor | None = None,
    reliability: Tensor | None = None,
) -> Tensor:
    """Match an incomplete-observation student to a detached complete view."""
    student = _as_boundary_map(student_probability)
    teacher = _as_boundary_map(teacher_probability).to(
        device=student.device,
        dtype=student.dtype,
    ).detach()
    if teacher.shape != student.shape:
        raise ValueError("teacher_probability must match student_probability.")
    valid = _valid_boundary_mask(valid_mask, student)
    weights = torch.ones_like(student)
    if valid is not None:
        weights = weights * valid.to(dtype=student.dtype)
    if reliability is not None:
        reliability = _as_boundary_map(reliability).to(device=student.device, dtype=student.dtype)
        if reliability.shape != student.shape:
            raise ValueError("reliability must match student_probability.")
        weights = weights * torch.nan_to_num(
            reliability,
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        ).clamp(0.0, 1.0)
    loss_map = (student - teacher).square()
    return (loss_map * weights).sum() / weights.sum().clamp_min(1.0)
