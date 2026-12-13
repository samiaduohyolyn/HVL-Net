"""Probability-map quality metrics for soft ecological targets."""

from __future__ import annotations

import torch
from torch import Tensor


def _single_map(x: Tensor, name: str) -> Tensor:
    if x.dim() == 2:
        x = x.unsqueeze(0).unsqueeze(0)
    elif x.dim() == 3:
        x = x.unsqueeze(1)
    if x.dim() != 4 or x.shape[1] != 1:
        raise ValueError(f"{name} must have shape [H, W], [B, H, W], or [B, 1, H, W].")
    return x


def _valid_mask(valid_mask: Tensor | None, reference: Tensor) -> Tensor:
    if valid_mask is None:
        return torch.ones_like(reference, dtype=torch.bool)
    valid = _single_map(valid_mask, "valid_mask").bool()
    if valid.shape != reference.shape:
        raise ValueError("valid_mask must match the probability map shape.")
    return valid


def _soft_average_precision(probability: Tensor, target: Tensor) -> float:
    """Return weighted AP/AUPRC for a continuous target in [0, 1]."""
    if probability.numel() == 0:
        return float("nan")
    total_positive = target.sum()
    if float(total_positive.detach().cpu().item()) <= 1.0e-12:
        return float("nan")
    order = torch.argsort(probability, descending=True)
    sorted_target = target[order]
    cumulative_positive = torch.cumsum(sorted_target, dim=0)
    ranks = torch.arange(1, sorted_target.numel() + 1, device=sorted_target.device, dtype=sorted_target.dtype)
    precision = cumulative_positive / ranks.clamp_min(1.0)
    recall_step = sorted_target / total_positive.clamp_min(1.0e-12)
    return float((precision * recall_step).sum().detach().cpu().item())


def _weak_reference_ece(probability: Tensor, target: Tensor, bins: int = 10) -> float:
    """Return calibration error against a continuous LC-boundary-independent proxy."""
    if probability.numel() == 0:
        return float("nan")
    bin_ids = torch.clamp((probability * int(bins)).long(), 0, int(bins) - 1)
    error = probability.sum() * 0.0
    for bin_index in range(int(bins)):
        selected = bin_ids == bin_index
        if not bool(selected.any().detach().cpu().item()):
            continue
        weight = selected.float().mean()
        error = error + weight * (probability[selected].mean() - target[selected].mean()).abs()
    return float(error.detach().cpu().item())


def probability_quality_metrics(
    probability: Tensor,
    ecological_target: Tensor,
    valid_mask: Tensor | None = None,
    eps: float = 1.0e-6,
) -> dict[str, float]:
    """Compare a continuous probability map with a model-independent soft target.

    Brier score and MSE are identical for a soft target in [0, 1]; both names are
    returned because they serve different reporting conventions.
    """
    probability = _single_map(probability, "probability")
    ecological_target = _single_map(ecological_target, "ecological_target")
    if probability.shape != ecological_target.shape:
        raise ValueError("probability and ecological_target must have identical shape.")
    valid = _valid_mask(valid_mask, probability)
    finite = torch.isfinite(probability) & torch.isfinite(ecological_target) & valid
    if not bool(finite.any().detach().cpu().item()):
        return {
            "brier_score": float("nan"),
            "soft_dice": float("nan"),
            "soft_iou": float("nan"),
            "auprc": float("nan"),
            "mae_to_ecological_target": float("nan"),
            "mse_to_ecological_target": float("nan"),
            "valid_pixel_count": 0.0,
            "probability_mean": float("nan"),
            "ecological_target_mean": float("nan"),
            "weak_reference_ece": float("nan"),
            "probability_mass_excess": float("nan"),
            "probability_mass_deficit": float("nan"),
            "probability_mass_absolute_error": float("nan"),
            "probability_mass_alignment": float("nan"),
            "reference_brier_score": float("nan"),
            "brier_skill_score": float("nan"),
            "probability_quality_score": float("nan"),
        }

    prob = torch.nan_to_num(probability[finite].float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    target = torch.nan_to_num(ecological_target[finite].float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    diff = prob - target
    mse = diff.square().mean()
    mae = diff.abs().mean()
    intersection = (prob * target).sum()
    soft_dice = (2.0 * intersection + eps) / (prob.sum() + target.sum() + eps)
    soft_iou = (intersection + eps) / ((prob + target - prob * target).sum() + eps)
    probability_mean = prob.mean()
    target_mean = target.mean()
    mass_excess = torch.relu(probability_mean - target_mean)
    mass_deficit = torch.relu(target_mean - probability_mean)
    mass_absolute_error = (probability_mean - target_mean).abs()
    mass_alignment = 1.0 - (
        mass_absolute_error / target_mean.clamp_min(0.05)
    ).clamp(0.0, 1.0)
    reference_probability = target_mean.expand_as(target)
    reference_brier = (reference_probability - target).square().mean()
    if float(reference_brier.detach().cpu().item()) <= float(eps):
        brier_skill = torch.where(
            mse <= float(eps),
            torch.ones_like(mse),
            torch.zeros_like(mse),
        )
    else:
        brier_skill = 1.0 - mse / reference_brier
    bounded_brier_skill = brier_skill.clamp(0.0, 1.0)
    return {
        "brier_score": float(mse.detach().cpu().item()),
        "soft_dice": float(soft_dice.detach().cpu().item()),
        "soft_iou": float(soft_iou.detach().cpu().item()),
        "auprc": _soft_average_precision(prob, target),
        "mae_to_ecological_target": float(mae.detach().cpu().item()),
        "mse_to_ecological_target": float(mse.detach().cpu().item()),
        "valid_pixel_count": float(prob.numel()),
        "probability_mean": float(probability_mean.detach().cpu().item()),
        "ecological_target_mean": float(target_mean.detach().cpu().item()),
        "weak_reference_ece": _weak_reference_ece(prob, target),
        "probability_mass_excess": float(mass_excess.detach().cpu().item()),
        "probability_mass_deficit": float(mass_deficit.detach().cpu().item()),
        "probability_mass_absolute_error": float(mass_absolute_error.detach().cpu().item()),
        "probability_mass_alignment": float(mass_alignment.detach().cpu().item()),
        "reference_brier_score": float(reference_brier.detach().cpu().item()),
        "brier_skill_score": float(brier_skill.detach().cpu().item()),
        "probability_quality_score": float(bounded_brier_skill.detach().cpu().item()),
    }
