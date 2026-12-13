"""WorldCover-derived boundary construction for LC diagnostics only."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor
from torch.nn import functional as F


DEFAULT_WEAK_IGNORE_IDS = (0, 5, 7, 8, 10, 12)


def _shift_slices(offset: int, size: int) -> tuple[slice, slice]:
    if offset >= 0:
        return slice(0, size - offset), slice(offset, size)
    return slice(-offset, size), slice(0, size + offset)


def _as_ignore_ids(ignore_ids: Sequence[int] | None, ignore_index: int, unknown_index: int) -> set[int]:
    values = DEFAULT_WEAK_IGNORE_IDS if ignore_ids is None else ignore_ids
    ids = {int(value) for value in values}
    ids.add(int(ignore_index))
    ids.add(int(unknown_index))
    return ids


def _remap_to_ecological_groups(
    labels: Tensor,
    ignore_ids: Sequence[int] | None,
    ignore_index: int,
    unknown_index: int,
) -> Tensor:
    """Map compact ESA WorldCover ids to coarse diagnostic groups."""
    ignored = _as_ignore_ids(ignore_ids, ignore_index=ignore_index, unknown_index=unknown_index)
    groups = torch.zeros_like(labels, dtype=torch.long)
    mapping = {1: 1, 2: 1, 3: 2, 4: 3, 6: 4, 11: 4, 9: 5}
    for source, target in mapping.items():
        if source not in ignored:
            groups = torch.where(labels == source, torch.full_like(groups, target), groups)
    for ignored_id in ignored:
        groups = torch.where(labels == ignored_id, torch.zeros_like(groups), groups)
    return groups


def _majority_filter_groups(groups: Tensor, kernel_size: int) -> Tensor:
    kernel_size = int(kernel_size)
    if kernel_size <= 1:
        return groups
    if kernel_size % 2 == 0:
        raise ValueError("weak_boundary_majority_kernel must be odd.")
    padding = kernel_size // 2
    padded = F.pad(groups.unsqueeze(1).float(), (padding, padding, padding, padding), mode="replicate")
    patches = F.unfold(padded, kernel_size=kernel_size).long()
    counts = torch.stack([(patches == class_id).sum(dim=1) for class_id in range(1, 6)], dim=1)
    best_counts, best_indices = counts.max(dim=1)
    filtered = (best_indices + 1).view_as(groups).long()
    filtered = torch.where(best_counts.view_as(groups) > 0, filtered, torch.zeros_like(filtered))
    return torch.where(groups > 0, filtered, torch.zeros_like(filtered))


def _sieve_small_components(groups: Tensor, min_patch_pixels: int) -> Tensor:
    min_patch_pixels = int(min_patch_pixels)
    if min_patch_pixels <= 1:
        return groups
    output_arrays: list[Tensor] = []
    for sample in groups.detach().cpu():
        array = sample.numpy()
        filtered = array.copy()
        height, width = array.shape
        visited = [[False for _ in range(width)] for _ in range(height)]
        for row in range(height):
            for col in range(width):
                if visited[row][col] or array[row, col] <= 0:
                    visited[row][col] = True
                    continue
                class_id = int(array[row, col])
                stack = [(row, col)]
                component: list[tuple[int, int]] = []
                visited[row][col] = True
                while stack:
                    current_row, current_col = stack.pop()
                    component.append((current_row, current_col))
                    for next_row, next_col in (
                        (current_row - 1, current_col),
                        (current_row + 1, current_col),
                        (current_row, current_col - 1),
                        (current_row, current_col + 1),
                    ):
                        if (
                            0 <= next_row < height
                            and 0 <= next_col < width
                            and not visited[next_row][next_col]
                            and int(array[next_row, next_col]) == class_id
                        ):
                            visited[next_row][next_col] = True
                            stack.append((next_row, next_col))
                if len(component) < min_patch_pixels:
                    for component_row, component_col in component:
                        filtered[component_row, component_col] = 0
        output_arrays.append(torch.as_tensor(filtered, dtype=torch.long))
    return torch.stack(output_arrays, dim=0).to(device=groups.device)


def _boundary_offsets(connectivity: int) -> tuple[tuple[int, int], ...]:
    if int(connectivity) == 4:
        return ((-1, 0), (0, -1), (0, 1), (1, 0))
    if int(connectivity) == 8:
        return ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    raise ValueError("weak_boundary_connectivity must be 4 or 8.")


def _normalize_maps(x: Tensor, eps: float = 1.0e-6) -> Tensor:
    finite = torch.nan_to_num(x, nan=0.0, posinf=1.0e4, neginf=-1.0e4)
    flat = finite.flatten(start_dim=1)
    minimum = flat.amin(dim=1).view(-1, 1, 1, 1)
    maximum = flat.amax(dim=1).view(-1, 1, 1, 1)
    scale = maximum - minimum
    normalized = (finite - minimum) / scale.clamp_min(eps)
    return torch.where(scale > eps, normalized, torch.zeros_like(normalized)).clamp(0.0, 1.0)


def _vegetation_gradient_support(veg_features: Tensor, valid: Tensor, quantile: float) -> Tensor:
    if veg_features.dim() != 5 or veg_features.shape[2] < 2:
        raise ValueError("veg_features must have shape [B,T,C,H,W] with NDVI/EVI channels.")
    vegetation_mean = torch.nan_to_num(veg_features[:, :, :2].float()).mean(dim=1)
    channels = int(vegetation_mean.shape[1])
    sobel_x = vegetation_mean.new_tensor(
        [[[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]]
    ).unsqueeze(0) / 8.0
    sobel_y = vegetation_mean.new_tensor(
        [[[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]]
    ).unsqueeze(0) / 8.0
    mode = "reflect" if vegetation_mean.shape[-2] > 1 and vegetation_mean.shape[-1] > 1 else "replicate"
    padded = F.pad(vegetation_mean, (1, 1, 1, 1), mode=mode)
    grad_x = F.conv2d(padded, sobel_x.expand(channels, -1, -1, -1), groups=channels)
    grad_y = F.conv2d(padded, sobel_y.expand(channels, -1, -1, -1), groups=channels)
    gradient = _normalize_maps(torch.sqrt(grad_x.square() + grad_y.square() + 1.0e-6).mean(dim=1, keepdim=True))
    support = torch.zeros_like(valid)
    quantile = float(quantile)
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("weak_boundary_veg_gradient_quantile must be in [0, 1].")
    for index in range(gradient.shape[0]):
        valid_values = gradient[index, 0][valid[index]]
        if valid_values.numel() > 0:
            support[index] = valid[index] & (gradient[index, 0] >= torch.quantile(valid_values, quantile))
    return support


def landcover_to_diagnostic_boundary(
    landcover: Tensor,
    ignore_index: int = 12,
    unknown_index: int = 0,
    dilation: int = 0,
    *,
    ignore_ids: Sequence[int] | None = None,
    majority_kernel: int = 3,
    min_patch_pixels: int = 9,
    connectivity: int = 4,
    ignore_buffer: int = 1,
    veg_features: Tensor | None = None,
    veg_gradient_quantile: float | None = None,
) -> tuple[Tensor, Tensor]:
    """Build a vegetation-filtered WorldCover edge and its LC diagnostic mask.

    This target is not generalized ecological-transition ground truth. It must never select a
    primary checkpoint, operating threshold, or paper-table ranking.
    """
    if landcover.dim() != 3:
        raise ValueError(f"Expected landcover [B,H,W], got {tuple(landcover.shape)}.")
    if dilation < 0 or ignore_buffer < 0:
        raise ValueError("dilation and ignore_buffer must be non-negative.")
    labels = landcover.long()
    groups = _sieve_small_components(
        _majority_filter_groups(
            _remap_to_ecological_groups(labels, ignore_ids, ignore_index, unknown_index),
            int(majority_kernel),
        ),
        int(min_patch_pixels),
    )
    valid = groups > 0
    boundary = torch.zeros_like(valid)
    _, height, width = labels.shape
    for row_offset, col_offset in _boundary_offsets(int(connectivity)):
        center_rows, neighbor_rows = _shift_slices(row_offset, height)
        center_cols, neighbor_cols = _shift_slices(col_offset, width)
        center_labels = groups[:, center_rows, center_cols]
        neighbor_labels = groups[:, neighbor_rows, neighbor_cols]
        pair_valid = valid[:, center_rows, center_cols] & valid[:, neighbor_rows, neighbor_cols]
        boundary[:, center_rows, center_cols] |= pair_valid & (center_labels != neighbor_labels)
    if veg_features is not None and veg_gradient_quantile is not None:
        boundary &= _vegetation_gradient_support(
            veg_features.to(device=landcover.device), valid, float(veg_gradient_quantile)
        )
    boundary_map = boundary.unsqueeze(1).float()
    valid_mask = valid.unsqueeze(1)
    if dilation:
        kernel_size = 2 * int(dilation) + 1
        boundary_map = F.max_pool2d(boundary_map, kernel_size=kernel_size, stride=1, padding=int(dilation))
    if ignore_buffer:
        buffer_size = 2 * int(ignore_buffer) + 1
        boundary_buffer = F.max_pool2d(
            boundary.unsqueeze(1).float(), kernel_size=buffer_size, stride=1, padding=int(ignore_buffer)
        ) > 0
        valid_mask &= ~(boundary_buffer & ~(boundary_map > 0))
    return (boundary_map > 0).float() * valid_mask.float(), valid_mask


# Compatibility alias for historical imports.
landcover_to_weak_boundary = landcover_to_diagnostic_boundary


__all__ = ["landcover_to_diagnostic_boundary", "landcover_to_weak_boundary"]
