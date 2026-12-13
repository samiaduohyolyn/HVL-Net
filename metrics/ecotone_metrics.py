"""Metrics for soft ecotone belt validation and spatial quality."""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

try:
    from scipy import ndimage as scipy_ndimage
except Exception:  # pragma: no cover - fallback for minimal environments
    scipy_ndimage = None


def _as_prob(x: Tensor) -> Tensor:
    return x.float().clamp(0.0, 1.0)


def _valid_mask(mask: Tensor | None, reference: Tensor) -> Tensor:
    if mask is None:
        return torch.ones_like(reference, dtype=torch.bool)
    return mask.to(device=reference.device).bool()


def ecotone_soft_iou(
    boundary_prob: Tensor,
    ecotone_label: Tensor,
    ecotone_mask: Tensor | None = None,
    threshold: float = 0.3,
) -> float:
    """Soft IoU between predicted probability and soft ecotone label."""
    prob = _as_prob(boundary_prob)
    label = _as_prob(ecotone_label.to(device=prob.device))
    valid = _valid_mask(ecotone_mask, prob)
    pred = torch.where(prob >= float(threshold), prob, torch.zeros_like(prob))
    intersection = torch.minimum(pred, label)[valid].sum()
    union = torch.maximum(pred, label)[valid].sum().clamp_min(1.0e-6)
    return float((intersection / union).detach().cpu().item())


def ecotone_center_recall(
    boundary_prob: Tensor,
    ecotone_label: Tensor,
    ecotone_mask: Tensor | None = None,
    threshold: float = 0.3,
    center_threshold: float = 0.75,
) -> float:
    """Recall on high-confidence ecotone center pixels."""
    prob = _as_prob(boundary_prob)
    label = _as_prob(ecotone_label.to(device=prob.device))
    valid = _valid_mask(ecotone_mask, prob)
    center = valid & (label >= float(center_threshold))
    if not torch.any(center):
        return 0.0
    return float(((prob >= float(threshold)) & center).float().sum().div(center.float().sum()).detach().cpu().item())


def stable_region_false_positive_rate(
    boundary_prob: Tensor,
    ecotone_label: Tensor,
    ecotone_mask: Tensor | None = None,
    threshold: float = 0.3,
    stable_threshold: float = 0.05,
) -> float:
    """False positive rate in stable non-ecotone supervised regions."""
    prob = _as_prob(boundary_prob)
    label = _as_prob(ecotone_label.to(device=prob.device))
    valid = _valid_mask(ecotone_mask, prob)
    stable = valid & (label <= float(stable_threshold))
    if not torch.any(stable):
        return 0.0
    return float(((prob >= float(threshold)) & stable).float().sum().div(stable.float().sum()).detach().cpu().item())


def landcover_transition_diagnostic_overlap(
    boundary_prob: Tensor,
    landcover_transition_diagnostic: Tensor,
    threshold: float = 0.3,
) -> float:
    """Fraction of predicted pixels overlapping the LC shortcut diagnostic."""
    prob = _as_prob(boundary_prob)
    transition = landcover_transition_diagnostic.to(device=prob.device).float() > 0.5
    pred = prob >= float(threshold)
    if not torch.any(pred):
        return 0.0
    return float((pred & transition).float().sum().div(pred.float().sum()).detach().cpu().item())


def predicted_belt_ratio(boundary_prob: Tensor, threshold: float = 0.3, valid_mask: Tensor | None = None) -> float:
    """Ratio of supervised pixels predicted as ecotone belt."""
    prob = _as_prob(boundary_prob)
    valid = _valid_mask(valid_mask, prob)
    if not torch.any(valid):
        return 0.0
    return float(((prob >= float(threshold)) & valid).float().sum().div(valid.float().sum()).detach().cpu().item())


def _connected_components(binary: Tensor, connectivity: int = 8) -> list[int]:
    """Return component sizes for one CPU binary map."""
    array = binary.detach().cpu().bool().numpy()
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8.")
    if scipy_ndimage is not None:
        structure = scipy_ndimage.generate_binary_structure(
            2,
            2 if connectivity == 8 else 1,
        )
        labels, component_count = scipy_ndimage.label(array, structure=structure)
        if component_count == 0:
            return []
        counts = np.bincount(labels.ravel())[1:]
        return [int(value) for value in counts.tolist()]

    height, width = array.shape
    # A dense NumPy mask keeps the dependency-free fallback bounded to one
    # byte per pixel.  The historical list-of-lists representation required
    # one Python object reference per pixel and could exhaust host memory on a
    # full regional raster before traversal even began.
    visited = np.zeros((height, width), dtype=bool)
    offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if connectivity == 8:
        offsets += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    sizes: list[int] = []
    for row in range(height):
        for col in range(width):
            if visited[row, col] or not array[row, col]:
                visited[row, col] = True
                continue
            stack = [(row, col)]
            visited[row, col] = True
            size = 0
            while stack:
                r, c = stack.pop()
                size += 1
                for dr, dc in offsets:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < height and 0 <= nc < width and not visited[nr, nc] and array[nr, nc]:
                        visited[nr, nc] = True
                        stack.append((nr, nc))
            sizes.append(size)
    return sizes


def belt_component_metrics(
    boundary_prob: Tensor,
    threshold: float = 0.3,
    connectivity: int = 8,
) -> dict[str, float]:
    """Return both component metrics from one connected-component pass."""
    prob = _as_prob(boundary_prob)
    if prob.dim() == 2:
        pred_maps = prob.unsqueeze(0) >= float(threshold)
    elif prob.dim() == 3:
        pred_maps = prob >= float(threshold)
    elif prob.dim() == 4:
        pred_maps = prob[:, 0] >= float(threshold)
    else:
        raise ValueError(f"Expected boundary_prob 2D/3D/4D, got {tuple(boundary_prob.shape)}.")
    main_ratios: list[float] = []
    fragmentation_values: list[float] = []
    for pred in pred_maps:
        sizes = _connected_components(pred, connectivity=connectivity)
        total = sum(sizes)
        main_ratios.append(0.0 if total == 0 else float(max(sizes) / total))
        fragmentation_values.append(0.0 if total == 0 else float(len(sizes) / total))
    denominator = max(len(main_ratios), 1)
    return {
        "main_component_ratio": float(sum(main_ratios) / denominator),
        "fragmentation_index": float(sum(fragmentation_values) / denominator),
    }


def main_component_ratio(boundary_prob: Tensor, threshold: float = 0.3, connectivity: int = 8) -> float:
    """Largest connected component size divided by all predicted belt pixels."""
    return belt_component_metrics(
        boundary_prob,
        threshold=threshold,
        connectivity=connectivity,
    )["main_component_ratio"]


def fragmentation_index(boundary_prob: Tensor, threshold: float = 0.3, connectivity: int = 8) -> float:
    """Component count normalized by predicted belt pixels."""
    return belt_component_metrics(
        boundary_prob,
        threshold=threshold,
        connectivity=connectivity,
    )["fragmentation_index"]


def mean_belt_width(boundary_prob: Tensor, threshold: float = 0.3) -> float:
    """Approximate mean belt width using local run lengths."""
    prob = _as_prob(boundary_prob)
    if prob.dim() == 2:
        pred_maps = prob.unsqueeze(0).unsqueeze(0) >= float(threshold)
    elif prob.dim() == 3:
        pred_maps = prob.unsqueeze(1) >= float(threshold)
    elif prob.dim() == 4:
        pred_maps = prob[:, :1] >= float(threshold)
    else:
        raise ValueError(f"Expected boundary_prob 2D/3D/4D, got {tuple(boundary_prob.shape)}.")
    if not torch.any(pred_maps):
        return 0.0
    binary = pred_maps.float()
    horizontal = F.avg_pool2d(binary, kernel_size=(1, 9), stride=1, padding=(0, 4)) * 9.0
    vertical = F.avg_pool2d(binary, kernel_size=(9, 1), stride=1, padding=(4, 0)) * 9.0
    width = torch.minimum(horizontal, vertical)[pred_maps]
    return float(width.mean().detach().cpu().item()) if width.numel() else 0.0
