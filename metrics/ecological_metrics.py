"""Ecological consistency metrics for predicted boundary intensity."""

from __future__ import annotations

import math

import torch
from torch import Tensor


def _single_map(x: Tensor, name: str) -> Tensor:
    """Return map tensors with shape [B, 1, H, W]."""
    if x.dim() == 3:
        x = x.unsqueeze(1)
    if x.dim() != 4 or x.shape[1] != 1:
        raise ValueError(f"{name} must have shape [B, H, W] or [B, 1, H, W].")
    return torch.nan_to_num(x.float(), nan=0.0, posinf=1.0e4, neginf=-1.0e4)


def _flatten_pair(a: Tensor, b: Tensor, valid_mask: Tensor | None) -> tuple[Tensor, Tensor]:
    """Flatten paired metric maps over valid pixels."""
    a = _single_map(a, "a")
    b = _single_map(b, "b")
    if a.shape != b.shape:
        raise ValueError("Metric maps must have identical shape.")
    if valid_mask is None:
        valid = torch.ones_like(a, dtype=torch.bool)
    else:
        valid = _single_map(valid_mask, "valid_mask").bool()
        if valid.shape != a.shape:
            raise ValueError("valid_mask must match metric map shape.")
    return a[valid].flatten(), b[valid].flatten()


def _pearson_values(a: Tensor, b: Tensor, eps: float = 1e-6) -> float:
    """Compute stable Pearson correlation for flattened vectors."""
    if a.numel() == 0 or b.numel() == 0:
        return 0.0
    if a.numel() != b.numel():
        raise ValueError("Pearson inputs must contain the same number of values.")

    a = a.flatten()
    b = b.flatten()
    accumulation_dtype = torch.float64
    mean_a = a.mean(dtype=accumulation_dtype)
    mean_b = b.mean(dtype=accumulation_dtype)
    covariance = torch.zeros((), dtype=accumulation_dtype, device=a.device)
    sum_squares_a = torch.zeros_like(covariance)
    sum_squares_b = torch.zeros_like(covariance)
    # Double-precision chunked accumulation avoids both the float32 overflow
    # seen on full-region rank maps and a full-size float64 copy of each map.
    chunk_size = 1_000_000
    for start in range(0, a.numel(), chunk_size):
        stop = min(start + chunk_size, a.numel())
        centered_a = a[start:stop].to(accumulation_dtype) - mean_a
        centered_b = b[start:stop].to(accumulation_dtype) - mean_b
        covariance += torch.dot(centered_a, centered_b)
        sum_squares_a += torch.dot(centered_a, centered_a)
        sum_squares_b += torch.dot(centered_b, centered_b)

    norm_a = torch.sqrt(sum_squares_a)
    norm_b = torch.sqrt(sum_squares_b)
    if bool((norm_a <= eps).detach().cpu()) or bool((norm_b <= eps).detach().cpu()):
        return 0.0
    correlation = (covariance / (norm_a * norm_b)).clamp(-1.0, 1.0)
    return float(torch.nan_to_num(correlation, nan=0.0, posinf=0.0, neginf=0.0).detach().cpu().item())


def pearson_corr_map(a: Tensor, b: Tensor, valid_mask: Tensor | None = None) -> float:
    """Pearson correlation across flattened valid pixels."""
    values_a, values_b = _flatten_pair(a, b, valid_mask)
    return _pearson_values(values_a, values_b)


def _rank_values(values: Tensor) -> Tensor:
    """Return deterministic average ranks for a flattened tensor.

    Average ranks are required for the standard definition of Spearman
    correlation when ecological proxy rasters contain tied/quantized values.
    """
    values = values.flatten()
    if values.numel() == 0:
        return torch.empty_like(values, dtype=torch.float32)
    sorted_values, order = torch.sort(values, stable=True)
    _, counts = torch.unique_consecutive(sorted_values, return_counts=True)
    ends = counts.cumsum(dim=0)
    starts = ends - counts
    average_ranks = (starts.to(torch.float32) + ends.to(torch.float32) - 1.0) * 0.5
    sorted_ranks = torch.repeat_interleave(average_ranks, counts)
    ranks = torch.empty_like(values, dtype=torch.float32)
    ranks[order] = sorted_ranks
    return ranks


def spearman_corr_map(a: Tensor, b: Tensor, valid_mask: Tensor | None = None) -> float:
    """Spearman rank correlation across flattened valid pixels."""
    values_a, values_b = _flatten_pair(a, b, valid_mask)
    if values_a.numel() == 0:
        return 0.0
    return _pearson_values(_rank_values(values_a), _rank_values(values_b))


def topk_overlap(
    a: Tensor,
    b: Tensor,
    k_percent: float = 10,
    valid_mask: Tensor | None = None,
) -> float:
    """Return overlap ratio between top-k-percent valid pixels of two maps."""
    if not 0 < float(k_percent) <= 100:
        raise ValueError("k_percent must be in (0, 100].")
    values_a, values_b = _flatten_pair(a, b, valid_mask)
    if values_a.numel() == 0:
        return 0.0
    count = max(int(math.ceil(values_a.numel() * float(k_percent) / 100.0)), 1)
    count = min(count, int(values_a.numel()))
    indices_a = torch.topk(values_a, k=count).indices
    indices_b = torch.topk(values_b, k=count).indices
    selected_a = torch.zeros(values_a.numel(), dtype=torch.bool, device=values_a.device)
    selected_b = torch.zeros_like(selected_a)
    selected_a[indices_a] = True
    selected_b[indices_b] = True
    return float((selected_a & selected_b).float().sum().detach().cpu().item() / count)


def probability_decile_monotonicity(
    probability: Tensor,
    ecological_target: Tensor,
    valid_mask: Tensor | None = None,
    bins: int = 10,
    eps: float = 1.0e-6,
    minimum_effect_scale: float = 0.05,
) -> float:
    """Measure effect-size-aware ordering of process evidence by probability.

    A pure adjacent-bin pass rate saturates on large maps because even
    negligible increases count as fully monotonic.  This score therefore
    multiplies the positive rank trend of bin means by the normalized
    first-to-last-bin effect size.
    """
    if int(bins) < 2:
        raise ValueError("bins must be at least 2.")
    values_probability, values_target = _flatten_pair(
        probability,
        ecological_target,
        valid_mask,
    )
    if values_probability.numel() < int(bins):
        return 0.0
    order = torch.argsort(values_probability)
    target_sorted = values_target[order]
    groups = torch.tensor_split(target_sorted, int(bins))
    means = torch.stack([group.mean() for group in groups if group.numel() > 0])
    if means.numel() < 2:
        return 0.0
    bin_index = torch.arange(means.numel(), device=means.device, dtype=torch.float32)
    trend = _pearson_values(_rank_values(bin_index), _rank_values(means))
    trend = max(float(trend), 0.0)
    target_iqr = torch.quantile(values_target.float(), 0.75) - torch.quantile(
        values_target.float(), 0.25
    )
    effect_scale = target_iqr.clamp_min(max(float(minimum_effect_scale), float(eps)))
    effect = ((means[-1] - means[0]) / effect_scale).clamp(0.0, 1.0)
    return float(trend * float(effect.detach().cpu().item()))


def boundary_contrast(
    boundary_prob: Tensor,
    ecological_gradient: Tensor,
    threshold: float = 0.5,
    valid_mask: Tensor | None = None,
) -> float:
    """Inside-minus-outside ecological gradient contrast at predicted boundaries."""
    boundary_prob = _single_map(boundary_prob, "boundary_prob")
    ecological_gradient = _single_map(ecological_gradient, "ecological_gradient")
    if boundary_prob.shape != ecological_gradient.shape:
        raise ValueError("boundary_prob and ecological_gradient must have identical shape.")
    if valid_mask is None:
        valid = torch.ones_like(boundary_prob, dtype=torch.bool)
    else:
        valid = _single_map(valid_mask, "valid_mask").bool()
        if valid.shape != boundary_prob.shape:
            raise ValueError("valid_mask must match contrast map shape.")
    inside = (boundary_prob >= float(threshold)) & valid
    outside = (~inside) & valid
    if not torch.any(inside) or not torch.any(outside):
        return 0.0
    contrast = ecological_gradient[inside].mean() - ecological_gradient[outside].mean()
    return float(torch.nan_to_num(contrast, nan=0.0, posinf=0.0, neginf=0.0).detach().cpu().item())


def soft_boundary_contrast(
    boundary_prob: Tensor,
    ecological_gradient: Tensor,
    valid_mask: Tensor | None = None,
    eps: float = 1e-6,
) -> float:
    """Return a threshold-free ecological contrast for a probability map.

    The ecological-gradient mean is computed once with boundary probabilities
    as soft membership weights and once with their complements. A spatially
    constant probability map therefore receives zero contrast, while a map
    concentrating probability on stronger ecological gradients receives a
    positive score. The metric uses neither LC labels nor the L4 weak prior.
    """
    probability, gradient = _flatten_pair(boundary_prob, ecological_gradient, valid_mask)
    if probability.numel() == 0:
        return 0.0
    probability = probability.clamp(0.0, 1.0)
    complement = 1.0 - probability
    inside_mean = (probability * gradient).sum() / probability.sum().clamp_min(eps)
    outside_mean = (complement * gradient).sum() / complement.sum().clamp_min(eps)
    contrast = inside_mean - outside_mean
    return float(torch.nan_to_num(contrast, nan=0.0, posinf=0.0, neginf=0.0).detach().cpu().item())


def standardized_soft_boundary_contrast(
    boundary_prob: Tensor,
    ecological_gradient: Tensor,
    valid_mask: Tensor | None = None,
    eps: float = 1.0e-6,
    minimum_effect_scale: float = 0.05,
) -> float:
    """Return effect-size-aware soft contrast on a bounded proxy scale.

    The minimum denominator prevents a nearly constant proxy from turning a
    numerically tiny inside/outside difference into a perfect score.
    """
    probability, gradient = _flatten_pair(boundary_prob, ecological_gradient, valid_mask)
    if probability.numel() == 0:
        return 0.0
    probability = probability.clamp(0.0, 1.0)
    complement = 1.0 - probability
    inside_mean = (probability * gradient).sum() / probability.sum().clamp_min(float(eps))
    outside_mean = (complement * gradient).sum() / complement.sum().clamp_min(float(eps))
    target_iqr = torch.quantile(gradient.float(), 0.75) - torch.quantile(
        gradient.float(), 0.25
    )
    effect_scale = target_iqr.clamp_min(
        max(float(minimum_effect_scale), float(eps))
    )
    standardized = (inside_mean - outside_mean) / effect_scale
    return float(
        torch.nan_to_num(standardized, nan=0.0, posinf=1.0, neginf=0.0)
        .clamp(0.0, 1.0)
        .detach()
        .cpu()
        .item()
    )


def cross_region_metric_drop(
    source_metrics: dict[str, float],
    target_metrics: dict[str, float],
    metric_name: str,
    relative: bool = True,
    eps: float = 1e-6,
) -> float:
    """Return source-to-target transfer degradation for one metric.

    A positive value means the target-region score is lower than the source
    score. This helper is meant for cross-region experiment summaries, not for
    single-region validation.
    """
    if metric_name not in source_metrics:
        raise KeyError(f"Missing source metric {metric_name!r}.")
    if metric_name not in target_metrics:
        raise KeyError(f"Missing target metric {metric_name!r}.")
    source = float(source_metrics[metric_name])
    target = float(target_metrics[metric_name])
    drop = source - target
    if relative:
        return float(drop / max(abs(source), eps))
    return float(drop)
