"""Ecological and physics consistency losses for boundary intensity maps."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F

from utils.hydrothermal import (
    CLIMATE_FEATURE_ORDER,
    hydrothermal_transition_target_torch,
)


def _sobel_kernels(reference: Tensor, channels: int) -> tuple[Tensor, Tensor]:
    """Return fixed depthwise Sobel kernels for a reference tensor."""
    sobel_x = reference.new_tensor(
        [[[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]]
    ).unsqueeze(0) / 8.0
    sobel_y = reference.new_tensor(
        [[[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]]
    ).unsqueeze(0) / 8.0
    return (
        sobel_x.expand(channels, -1, -1, -1),
        sobel_y.expand(channels, -1, -1, -1),
    )


def _spatial_pad(x: Tensor) -> Tensor:
    """Reflect-pad spatial maps, falling back for degenerate one-pixel axes."""
    mode = "reflect" if x.shape[-2] > 1 and x.shape[-1] > 1 else "replicate"
    return F.pad(x, (1, 1, 1, 1), mode=mode)


def _normalize_maps(x: Tensor, eps: float = 1e-6) -> Tensor:
    """Min-max normalize [B, C, H, W] maps per sample to [0, 1]."""
    finite = torch.nan_to_num(x, nan=0.0, posinf=1.0e4, neginf=-1.0e4)
    flat = finite.flatten(start_dim=1)
    minimum = flat.amin(dim=1).view(-1, 1, 1, 1)
    maximum = flat.amax(dim=1).view(-1, 1, 1, 1)
    scale = maximum - minimum
    normalized = (finite - minimum) / scale.clamp_min(eps)
    normalized = torch.where(scale > eps, normalized, torch.zeros_like(normalized))
    return torch.nan_to_num(normalized, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)


def spatial_gradient_magnitude(
    x: Tensor,
    channel_last: bool = False,
    eps: float = 1e-6,
    normalize: bool = True,
) -> Tensor:
    """Return channel-averaged Sobel gradient magnitude [B, 1, H, W].

    Args:
        x: Spatial feature tensor [B, C, H, W], or [B, H, W, C] when
            ``channel_last=True``.
        channel_last: Interpret the last dimension as channels.
        eps: Numerical floor inside the gradient magnitude square root.
        normalize: Min-max normalize each output sample to [0, 1].
    """
    if x.dim() != 4:
        raise ValueError(f"Expected a 4D spatial tensor, got {tuple(x.shape)}.")
    if channel_last:
        x = x.permute(0, 3, 1, 2).contiguous()
    if x.shape[1] <= 0:
        raise ValueError("Spatial feature tensor must contain at least one channel.")
    x = torch.nan_to_num(x.float(), nan=0.0, posinf=1.0e4, neginf=-1.0e4)
    sobel_x, sobel_y = _sobel_kernels(x, int(x.shape[1]))
    x_pad = _spatial_pad(x)
    grad_x = F.conv2d(x_pad, sobel_x, groups=x.shape[1])
    grad_y = F.conv2d(x_pad, sobel_y, groups=x.shape[1])
    magnitude = torch.sqrt(grad_x.square() + grad_y.square() + eps)
    magnitude = torch.nan_to_num(magnitude, nan=0.0, posinf=1.0e4, neginf=0.0)
    channel_average = magnitude.mean(dim=1, keepdim=True)
    return _normalize_maps(channel_average, eps=eps) if normalize else channel_average


def ecological_gradient_target(
    z_all: Tensor | None = None,
    veg_features: Tensor | None = None,
    normalize: bool = True,
) -> Tensor:
    """Build a normalized soft boundary target from ecological gradients."""
    if z_all is not None:
        if z_all.dim() != 4:
            raise ValueError(f"Expected z_all [B, H, W, D], got {tuple(z_all.shape)}.")
        return spatial_gradient_magnitude(z_all, channel_last=True, normalize=bool(normalize))
    if veg_features is not None:
        if veg_features.dim() != 5 or veg_features.shape[2] < 2:
            raise ValueError(
                "Expected veg_features [B, T, 12, H, W] with NDVI/EVI channels, "
                f"got {tuple(veg_features.shape)}."
            )
        ndvi_evi = torch.nan_to_num(
            veg_features[:, :, :2].float(),
            nan=0.0,
            posinf=1.0e4,
            neginf=-1.0e4,
        ).mean(dim=1)
        return spatial_gradient_magnitude(ndvi_evi, normalize=bool(normalize))
    raise ValueError("Provide z_all or veg_features for an ecological gradient target.")


def _as_valid_mask(valid_mask: Tensor | None, reference: Tensor) -> Tensor | None:
    """Convert optional valid masks to boolean [B, 1, H, W]."""
    if valid_mask is None:
        return None
    if valid_mask.dim() == 3:
        valid_mask = valid_mask.unsqueeze(1)
    if valid_mask.dim() != 4:
        raise ValueError("valid_mask must have shape [B, H, W] or [B, C, H, W].")
    if valid_mask.shape[1] != 1:
        valid_mask = valid_mask.any(dim=1, keepdim=True)
    valid_mask = valid_mask.bool()
    if valid_mask.shape[0] != reference.shape[0]:
        raise ValueError("valid_mask batch size must match boundary logits.")
    if tuple(valid_mask.shape[-2:]) != tuple(reference.shape[-2:]):
        valid_mask = F.interpolate(valid_mask.float(), size=reference.shape[-2:], mode="nearest").bool()
    return valid_mask


def _prediction_target_loss(
    boundary_logits: Tensor,
    target: Tensor,
    valid_mask: Tensor | None,
    loss_type: str,
) -> Tensor:
    """Compare boundary logits to a soft target with optional masking."""
    if boundary_logits.dim() != 4 or boundary_logits.shape[1] != 1:
        raise ValueError(f"Expected boundary_logits [B, 1, H, W], got {tuple(boundary_logits.shape)}.")
    if target.dim() != 4 or target.shape[1] != 1:
        raise ValueError(f"Expected target [B, 1, H, W], got {tuple(target.shape)}.")
    if target.shape[0] != boundary_logits.shape[0]:
        raise ValueError("Boundary logits and consistency target batch sizes must match.")
    if tuple(target.shape[-2:]) != tuple(boundary_logits.shape[-2:]):
        target = F.interpolate(target, size=boundary_logits.shape[-2:], mode="bilinear", align_corners=False)
    target = torch.nan_to_num(target.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    if loss_type == "mse":
        loss_map = (torch.sigmoid(boundary_logits) - target).square()
    elif loss_type in {"bce", "soft_bce"}:
        loss_map = F.binary_cross_entropy_with_logits(boundary_logits, target, reduction="none")
    else:
        raise ValueError("loss_type must be 'mse', 'bce', or 'soft_bce'.")

    mask = _as_valid_mask(valid_mask, boundary_logits)
    if mask is None:
        return loss_map.mean()
    weights = mask.to(dtype=loss_map.dtype, device=loss_map.device)
    # Avoid CUDA boolean indexing, which creates an extra compacted tensor.
    denom = weights.sum().clamp_min(1.0)
    return (loss_map * weights).sum() / denom


def ecological_gradient_consistency_loss(
    boundary_logits: Tensor,
    z_all: Tensor | None = None,
    veg_features: Tensor | None = None,
    valid_mask: Tensor | None = None,
    loss_type: str = "mse",
) -> Tensor:
    """Match predicted boundary intensity to ecological state gradients."""
    target = ecological_gradient_target(z_all=z_all, veg_features=veg_features)
    return _prediction_target_loss(boundary_logits, target, valid_mask, loss_type)


def vegetation_gradient_consistency_loss(
    boundary_logits: Tensor,
    veg_features: Tensor,
    valid_mask: Tensor | None = None,
    loss_type: str = "mse",
) -> Tensor:
    """Match boundary intensity to NDVI/EVI trajectory gradients."""
    target = ecological_gradient_target(veg_features=veg_features)
    return _prediction_target_loss(boundary_logits, target, valid_mask, loss_type)


def embedding_gradient_consistency_loss(
    boundary_logits: Tensor,
    z_all: Tensor,
    valid_mask: Tensor | None = None,
    loss_type: str = "mse",
) -> Tensor:
    """Match boundary intensity to final ecological embedding gradients."""
    # The embedding is trainable and therefore cannot also act as a movable
    # answer for the same prediction.  Stop the target branch at minimum; an
    # EMA teacher can be evaluated later as a separate extension.
    target = ecological_gradient_target(z_all=z_all.detach())
    return _prediction_target_loss(boundary_logits, target, valid_mask, loss_type)


def _stat_number(
    climate_stats: Mapping[str, Mapping[str, Any]],
    variable: str,
    statistic: str,
) -> float:
    """Read one scalar climate normalization statistic."""
    try:
        value = climate_stats[variable][statistic]
    except KeyError as exc:
        raise ValueError(f"Missing climate_stats[{variable!r}][{statistic!r}].") from exc
    if isinstance(value, Tensor):
        value = value.detach().cpu().item()
    return float(value)


def _denormalize_climate(
    x_climate: Tensor,
    climate_stats: Mapping[str, Mapping[str, Any]] | None,
    eps: float,
) -> Tensor:
    """Restore physical climate units when dataset statistics are provided."""
    climate = torch.nan_to_num(x_climate.float(), nan=0.0, posinf=0.0, neginf=0.0)
    if climate_stats is None:
        return climate
    means = [_stat_number(climate_stats, variable, "mean") for variable in CLIMATE_FEATURE_ORDER]
    stds = [max(_stat_number(climate_stats, variable, "std"), eps) for variable in CLIMATE_FEATURE_ORDER]
    mean = climate.new_tensor(means).view(1, 1, len(CLIMATE_FEATURE_ORDER), 1, 1)
    std = climate.new_tensor(stds).view(1, 1, len(CLIMATE_FEATURE_ORDER), 1, 1)
    return climate * std + mean


def _standardize_sample_map(x: Tensor, eps: float) -> Tensor:
    """Standardize [B, T, H, W] climate maps per batch sample."""
    flat = x.flatten(start_dim=1)
    mean = flat.mean(dim=1).view(-1, 1, 1, 1)
    std = flat.std(dim=1, unbiased=False).view(-1, 1, 1, 1).clamp_min(eps)
    return torch.nan_to_num((x - mean) / std, nan=0.0, posinf=1.0e4, neginf=-1.0e4)


def local_std_map(
    x: Tensor,
    kernel_size: int = 5,
    eps: float = 1e-6,
) -> Tensor:
    """Return local standard deviation maps using reflect padding.

    Args:
        x: Single-channel map tensor [B, 1, H, W].
        kernel_size: Odd local window size.
        eps: Numerical floor inside the square root.
    """
    if x.dim() != 4 or x.shape[1] != 1:
        raise ValueError(f"Expected local_std_map input [B, 1, H, W], got {tuple(x.shape)}.")
    if kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer.")
    pad = int(kernel_size) // 2
    x = torch.nan_to_num(x.float(), nan=0.0, posinf=1.0e4, neginf=-1.0e4)
    pad_mode = "reflect" if x.shape[-2] > pad and x.shape[-1] > pad else "replicate"
    x_pad = F.pad(x, (pad, pad, pad, pad), mode=pad_mode)
    x_sq_pad = F.pad(x.square(), (pad, pad, pad, pad), mode=pad_mode)
    mean = F.avg_pool2d(x_pad, kernel_size=kernel_size, stride=1)
    mean_sq = F.avg_pool2d(x_sq_pad, kernel_size=kernel_size, stride=1)
    variance = (mean_sq - mean.square()).clamp_min(0.0)
    return torch.nan_to_num(torch.sqrt(variance + eps), nan=0.0, posinf=1.0e4, neginf=0.0)


def physics_gradient_target(
    x_climate: Tensor,
    climate_stats: Mapping[str, Mapping[str, Any]] | None = None,
    broad_gradient_weight: float = 0.5,
    heterogeneity_weight: float = 1.0,
    local_kernel_size: int = 5,
    eps: float = 1e-6,
    normalize: bool = True,
) -> Tensor:
    """Build the shared normalized hydrothermal transition target.

    ``x_climate`` is already standardized by ``ClimatePatchDataset`` using
    training-period statistics.  The full-map prior builder calls the NumPy
    implementation of the same target in :mod:`utils.hydrothermal`.
    ``climate_stats`` remains in the public signature for compatibility and
    provenance checks, but the target must not de-normalize the input and then
    mix variables with incompatible physical units.
    """
    if x_climate.dim() != 5 or x_climate.shape[2] != len(CLIMATE_FEATURE_ORDER):
        raise ValueError(f"Expected x_climate [B, T, 6, H, W], got {tuple(x_climate.shape)}.")
    del climate_stats
    return hydrothermal_transition_target_torch(
        standardized_climate=x_climate,
        broad_gradient_weight=broad_gradient_weight,
        heterogeneity_weight=heterogeneity_weight,
        local_kernel_size=local_kernel_size,
        eps=eps,
        normalize=normalize,
    )


def physics_gradient_consistency_loss(
    boundary_logits: Tensor,
    x_climate: Tensor,
    climate_stats: Mapping[str, Mapping[str, Any]] | None = None,
    valid_mask: Tensor | None = None,
    loss_type: str = "mse",
    broad_gradient_weight: float = 0.5,
    heterogeneity_weight: float = 1.0,
    local_kernel_size: int = 5,
    precomputed_target: Tensor | None = None,
    min_target_signal: float = 1.0e-6,
) -> Tensor:
    """Match boundary intensity to water-stress and water-balance gradients.

    This loss is intentionally non-lagged. Lagged physics is modeled
    structurally in PhysicsGuidedAlignmentUnit; the loss only provides a
    simple hydrothermal gradient consistency regularizer.
    """
    target = precomputed_target
    if target is None:
        target = physics_gradient_target(
            x_climate=x_climate,
            climate_stats=climate_stats,
            broad_gradient_weight=broad_gradient_weight,
            heterogeneity_weight=heterogeneity_weight,
            local_kernel_size=local_kernel_size,
        )
    if tuple(target.shape[-2:]) != tuple(boundary_logits.shape[-2:]):
        target = F.interpolate(target, size=boundary_logits.shape[-2:], mode="bilinear", align_corners=False)
    signal = target.flatten(start_dim=1).amax(dim=1) > float(min_target_signal)
    if not torch.any(signal):
        return boundary_logits.sum() * 0.0
    if torch.all(signal):
        return _prediction_target_loss(boundary_logits, target, valid_mask, loss_type)
    filtered_valid = None
    if valid_mask is not None:
        filtered_valid = valid_mask[signal]
    return _prediction_target_loss(boundary_logits[signal], target[signal], filtered_valid, loss_type)
