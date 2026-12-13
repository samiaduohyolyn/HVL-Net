"""Spatial quality metrics for ecological boundary probability maps.

These metrics are not weak-label agreement scores. They diagnose whether the
predicted ecological boundary is spatially plausible: not covering the whole
AOI, not fragmented into many tiny components, and not becoming an excessively
wide band after thresholding.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import torch
from torch import Tensor

try:
    from scipy import ndimage as scipy_ndimage
except Exception:  # pragma: no cover - fallback for minimal environments
    scipy_ndimage = None


def _single_map(x: Tensor, name: str) -> Tensor:
    """Return a [B, 1, H, W] float map."""
    if x.dim() == 2:
        x = x.unsqueeze(0).unsqueeze(0)
    elif x.dim() == 3:
        x = x.unsqueeze(1)
    if x.dim() != 4 or x.shape[1] != 1:
        raise ValueError(f"{name} must have shape [H, W], [B, H, W], or [B, 1, H, W].")
    return torch.nan_to_num(x.float(), nan=0.0, posinf=1.0, neginf=0.0)


def _valid_mask(valid_mask: Tensor | None, reference: Tensor) -> Tensor:
    """Return boolean validity mask matching reference."""
    if valid_mask is None:
        return torch.ones_like(reference, dtype=torch.bool)
    valid = _single_map(valid_mask, "valid_mask").bool()
    if valid.shape != reference.shape:
        raise ValueError("valid_mask must match boundary map shape.")
    return valid


def _component_sizes(binary: np.ndarray, connectivity: int = 8) -> list[int]:
    """Return connected component sizes for a 2D boolean array."""
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8.")
    binary = np.asarray(binary, dtype=bool)
    if scipy_ndimage is not None:
        structure = scipy_ndimage.generate_binary_structure(2, 2 if connectivity == 8 else 1)
        labels, component_count = scipy_ndimage.label(binary, structure=structure)
        if component_count == 0:
            return []
        counts = np.bincount(labels.ravel())[1:]
        return [int(value) for value in counts.tolist()]

    height, width = binary.shape
    visited = np.zeros((height, width), dtype=bool)
    offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if connectivity == 8:
        offsets += [(-1, -1), (-1, 1), (1, -1), (1, 1)]

    sizes: list[int] = []
    for row in range(height):
        for col in range(width):
            if not binary[row, col] or visited[row, col]:
                continue
            queue: deque[tuple[int, int]] = deque([(row, col)])
            visited[row, col] = True
            size = 0
            while queue:
                current_row, current_col = queue.popleft()
                size += 1
                for row_delta, col_delta in offsets:
                    next_row = current_row + row_delta
                    next_col = current_col + col_delta
                    if not (0 <= next_row < height and 0 <= next_col < width):
                        continue
                    if visited[next_row, next_col] or not binary[next_row, next_col]:
                        continue
                    visited[next_row, next_col] = True
                    queue.append((next_row, next_col))
            sizes.append(size)
    return sizes


def _run_lengths(binary: np.ndarray, axis: int) -> np.ndarray:
    """Return per-pixel run lengths along rows or columns for binary map."""
    if axis == 1:
        work = binary
        transpose_back = False
    elif axis == 0:
        work = binary.T
        transpose_back = True
    else:
        raise ValueError("axis must be 0 or 1.")

    # For every true pixel, the run length equals the distance between the
    # nearest false pixel on each side minus one.  Vectorized accumulations
    # preserve the exact historical result without a Python loop over every
    # pixel (which is prohibitive for 20M+ pixel regional maps).
    positions = np.arange(work.shape[1], dtype=np.int32)[None, :]
    previous_false = np.maximum.accumulate(
        np.where(~work, positions, np.int32(-1)),
        axis=1,
    )
    next_false = np.minimum.accumulate(
        np.where(~work, positions, np.int32(work.shape[1]))[:, ::-1],
        axis=1,
    )[:, ::-1]
    lengths = (next_false - previous_false - 1).astype(np.float32, copy=False)
    lengths[~work] = 0.0
    return lengths.T if transpose_back else lengths


def _mean_boundary_width(binary: np.ndarray) -> float:
    """Estimate average binary boundary band width in pixels.

    The estimate uses the smaller of horizontal and vertical run lengths at
    each predicted boundary pixel. It is intentionally simple and dependency
    free; use it as a relative diagnostic across experiments, not as an exact
    geometric width.
    """
    if not np.any(binary):
        return 0.0
    horizontal = _run_lengths(binary, axis=1)
    vertical = _run_lengths(binary, axis=0)
    local_width = np.minimum(horizontal, vertical)
    return float(np.mean(local_width[binary]))


def boundary_spatial_quality_metrics(
    boundary_prob: Tensor,
    valid_mask: Tensor | None = None,
    threshold: float = 0.5,
    small_component_pixels: int = 9,
    connectivity: int = 8,
) -> dict[str, float]:
    """Return spatial quality diagnostics for thresholded boundary maps.

    Outputs:
        predicted_boundary_ratio: Fraction of valid pixels predicted as boundary.
        connected_components: Mean component count per map.
        small_component_ratio: Fraction of predicted boundary pixels belonging
            to components smaller than ``small_component_pixels``.
        mean_boundary_width: Approximate average boundary band width in pixels.
    """
    probability = _single_map(boundary_prob, "boundary_prob")
    valid = _valid_mask(valid_mask, probability)
    predicted = (probability >= float(threshold)) & valid

    valid_count = float(valid.float().sum().item())
    predicted_count = float(predicted.float().sum().item())
    predicted_ratio = predicted_count / max(valid_count, 1.0)

    component_counts: list[float] = []
    small_pixel_counts: list[float] = []
    widths: list[float] = []
    for batch_index in range(predicted.shape[0]):
        binary = predicted[batch_index, 0].detach().cpu().numpy().astype(bool)
        sizes = _component_sizes(binary, connectivity=connectivity)
        component_counts.append(float(len(sizes)))
        small_pixel_counts.append(float(sum(size for size in sizes if size < int(small_component_pixels))))
        widths.append(_mean_boundary_width(binary))

    return {
        "predicted_boundary_ratio": float(predicted_ratio),
        "connected_components": float(np.mean(component_counts) if component_counts else 0.0),
        "small_component_ratio": float(sum(small_pixel_counts) / max(predicted_count, 1.0)),
        "mean_boundary_width": float(np.mean(widths) if widths else 0.0),
    }


def multiscale_boundary_spatial_quality_metrics(
    boundary_prob: Tensor,
    valid_mask: Tensor | None = None,
    area_ratios: tuple[float, ...] = (0.03, 0.06, 0.10),
    small_component_pixels: int = 9,
    connectivity: int = 8,
) -> dict[str, float]:
    """Report morphology at several fixed predicted-area ratios.

    Fixed-area thresholds avoid rewarding a model merely because its
    probability scale is globally higher or lower.
    """
    probability = _single_map(boundary_prob, "boundary_prob")
    valid = _valid_mask(valid_mask, probability)
    values = probability[valid]
    if values.numel() == 0:
        return {}
    metrics: dict[str, float] = {}
    small_ratios: list[float] = []
    widths: list[float] = []
    component_counts: list[float] = []
    for ratio in area_ratios:
        if not 0.0 < float(ratio) < 1.0:
            raise ValueError("area_ratios must lie in (0, 1).")
        threshold = float(torch.quantile(values.float(), 1.0 - float(ratio)).item())
        row = boundary_spatial_quality_metrics(
            probability,
            valid_mask=valid,
            threshold=threshold,
            small_component_pixels=small_component_pixels,
            connectivity=connectivity,
        )
        tag = f"top{int(round(float(ratio) * 100)):02d}"
        metrics[f"{tag}_threshold"] = threshold
        for name, value in row.items():
            metrics[f"{tag}_{name}"] = float(value)
        small_ratios.append(float(row["small_component_ratio"]))
        widths.append(float(row["mean_boundary_width"]))
        component_counts.append(float(row["connected_components"]))
    metrics["multiscale_small_component_ratio_mean"] = float(np.mean(small_ratios))
    metrics["multiscale_mean_boundary_width"] = float(np.mean(widths))
    metrics["multiscale_connected_components_mean"] = float(np.mean(component_counts))
    return metrics
