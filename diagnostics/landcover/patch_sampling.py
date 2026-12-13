"""Legacy WorldCover patch-heterogeneity diagnostics.

These helpers are intentionally outside the paper sampling path. Canonical L4 uses
process-prior strata only; WorldCover heterogeneity may be inspected in an
explicit diagnostic run but must not select paper-training patches.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import Tensor

from .boundaries import landcover_to_diagnostic_boundary


def _as_landcover_tensor(landcover_patch: Tensor | np.ndarray) -> Tensor:
    patch = (
        landcover_patch.detach().cpu()
        if isinstance(landcover_patch, Tensor)
        else torch.as_tensor(landcover_patch)
    )
    if patch.dim() == 3 and patch.shape[0] == 1:
        patch = patch[0]
    if patch.dim() != 2:
        raise ValueError(f"Expected landcover patch [H, W], got {tuple(patch.shape)}.")
    return patch.long()


def landcover_patch_stats(
    landcover_patch: Tensor | np.ndarray,
    ignore_index: int = 12,
    unknown_index: int = 0,
) -> dict[str, float | int]:
    patch = _as_landcover_tensor(landcover_patch)
    total_pixels = max(int(patch.numel()), 1)
    known_mask = (
        (patch != int(ignore_index))
        & (patch != int(unknown_index))
        & (patch >= 1)
        & (patch <= 11)
    )
    known_values = patch[known_mask]
    weak_boundary, valid_mask = landcover_to_diagnostic_boundary(
        patch.unsqueeze(0),
        ignore_index=ignore_index,
        unknown_index=unknown_index,
    )
    return {
        "valid_ratio": float(known_mask.float().mean().item()),
        "unique_known_classes": int(torch.unique(known_values).numel()) if known_values.numel() else 0,
        "weak_boundary_ratio": float(weak_boundary.sum().item() / total_pixels),
        "valid_weak_boundary_ratio": float(
            weak_boundary.sum().item() / max(float(valid_mask.float().sum().item()), 1.0)
        ),
    }


def accept_patch_by_heterogeneity(
    landcover_patch: Tensor | np.ndarray,
    min_valid_ratio: float = 0.5,
    min_unique_classes: int = 2,
    min_weak_boundary_ratio: float = 0.01,
    max_tries: int = 50,
    ignore_index: int = 12,
    unknown_index: int = 0,
) -> tuple[bool, dict[str, float | int | bool]]:
    del max_tries
    stats: dict[str, Any] = landcover_patch_stats(
        landcover_patch,
        ignore_index=ignore_index,
        unknown_index=unknown_index,
    )
    accepted = (
        float(stats["valid_ratio"]) >= float(min_valid_ratio)
        and int(stats["unique_known_classes"]) >= int(min_unique_classes)
        and float(stats["weak_boundary_ratio"]) >= float(min_weak_boundary_ratio)
    )
    stats["accepted_by_heterogeneity"] = bool(accepted)
    return bool(accepted), stats


def summarize_landcover_batch(
    landcover: Tensor,
    ignore_index: int = 12,
    unknown_index: int = 0,
) -> dict[str, float]:
    if landcover.dim() != 3:
        raise ValueError(f"Expected landcover batch [B, H, W], got {tuple(landcover.shape)}.")
    stats = [
        landcover_patch_stats(patch, ignore_index=ignore_index, unknown_index=unknown_index)
        for patch in landcover.detach().cpu()
    ]
    return {
        "valid_ratio": float(sum(float(item["valid_ratio"]) for item in stats) / max(len(stats), 1)),
        "weak_boundary_ratio": float(
            sum(float(item["weak_boundary_ratio"]) for item in stats) / max(len(stats), 1)
        ),
        "landcover_unique_classes": float(
            max(int(item["unique_known_classes"]) for item in stats) if stats else 0
        ),
    }


__all__ = ["accept_patch_by_heterogeneity", "landcover_patch_stats", "summarize_landcover_batch"]
