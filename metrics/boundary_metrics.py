"""Weak boundary comparison metrics."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F


def _single_map(x: Tensor, name: str) -> Tensor:
    """Return a [B, 1, H, W] metric map."""
    if x.dim() == 3:
        x = x.unsqueeze(1)
    if x.dim() != 4 or x.shape[1] != 1:
        raise ValueError(f"{name} must have shape [B, H, W] or [B, 1, H, W].")
    return x


def _valid_mask(valid_mask: Tensor | None, reference: Tensor) -> Tensor:
    """Return boolean metric mask matching a reference map."""
    if valid_mask is None:
        return torch.ones_like(reference, dtype=torch.bool)
    valid_mask = _single_map(valid_mask, "valid_mask").bool()
    if valid_mask.shape != reference.shape:
        raise ValueError("valid_mask must match boundary metric map shape.")
    return valid_mask


def _ratio(numerator: Tensor, denominator: Tensor, eps: float = 1e-6) -> float:
    """Return finite scalar ratio."""
    return float((numerator.float() / denominator.float().clamp_min(eps)).detach().cpu().item())


def boundary_precision_recall_f1_iou(
    boundary_prob: Tensor,
    weak_boundary: Tensor,
    valid_mask: Tensor | None = None,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Return binary weak-boundary precision, recall, F1, and IoU."""
    boundary_prob = _single_map(boundary_prob, "boundary_prob")
    weak_boundary = _single_map(weak_boundary, "weak_boundary")
    if boundary_prob.shape != weak_boundary.shape:
        raise ValueError("boundary_prob and weak_boundary must have identical shape.")
    valid = _valid_mask(valid_mask, boundary_prob)
    predicted = (boundary_prob >= float(threshold)) & valid
    target = (weak_boundary > 0.5) & valid
    true_positive = (predicted & target).sum()
    false_positive = (predicted & ~target & valid).sum()
    false_negative = (~predicted & target & valid).sum()
    precision = _ratio(true_positive, true_positive + false_positive)
    recall = _ratio(true_positive, true_positive + false_negative)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-6)
    iou = _ratio(true_positive, true_positive + false_positive + false_negative)
    return {"precision": precision, "recall": recall, "f1": float(f1), "iou": iou}


def _dilate(binary_map: Tensor, tolerance: int) -> Tensor:
    """Dilate binary [B, 1, H, W] maps by a square tolerance window."""
    if tolerance < 0:
        raise ValueError("tolerance must be non-negative.")
    if tolerance == 0:
        return binary_map.bool()
    kernel_size = 2 * int(tolerance) + 1
    return F.max_pool2d(
        binary_map.float(),
        kernel_size=kernel_size,
        stride=1,
        padding=int(tolerance),
    ) > 0


def boundary_fscore_with_tolerance(
    boundary_prob: Tensor,
    weak_boundary: Tensor,
    valid_mask: Tensor | None = None,
    threshold: float = 0.5,
    tolerance: int = 1,
) -> dict[str, float]:
    """Return tolerance-aware weak boundary precision, recall, and F1."""
    boundary_prob = _single_map(boundary_prob, "boundary_prob")
    weak_boundary = _single_map(weak_boundary, "weak_boundary")
    if boundary_prob.shape != weak_boundary.shape:
        raise ValueError("boundary_prob and weak_boundary must have identical shape.")
    valid = _valid_mask(valid_mask, boundary_prob)
    predicted = (boundary_prob >= float(threshold)) & valid
    target = (weak_boundary > 0.5) & valid
    target_support = _dilate(target, tolerance) & valid
    predicted_support = _dilate(predicted, tolerance) & valid
    matched_prediction = (predicted & target_support).sum()
    matched_target = (target & predicted_support).sum()
    precision = _ratio(matched_prediction, predicted.sum())
    recall = _ratio(matched_target, target.sum())
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-6)
    return {
        "tolerant_precision": precision,
        "tolerant_recall": recall,
        "tolerant_f1": float(f1),
    }
