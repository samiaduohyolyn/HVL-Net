"""Sliding-window utilities for deterministic patch inference."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Dict

import torch
from torch import Tensor


WindowDict = Dict[str, int]


def _axis_offsets(size: int, patch_size: int, stride: int) -> list[int]:
    """Return offsets that fully cover one grid axis."""
    if size <= 0:
        raise ValueError("height and width must be positive.")
    if patch_size <= 0:
        raise ValueError("patch_size must be positive.")
    if stride <= 0:
        raise ValueError("stride must be positive.")
    if patch_size >= size:
        return [0]
    if stride > patch_size:
        raise ValueError("stride must be <= patch_size to avoid uncovered pixels.")

    offsets = list(range(0, size - patch_size + 1, stride))
    border_offset = size - patch_size
    if offsets[-1] != border_offset:
        offsets.append(border_offset)
    return offsets


def generate_sliding_windows(
    height: int,
    width: int,
    patch_size: int,
    stride: int,
) -> list[WindowDict]:
    """Generate fixed patch windows that cover a full raster/grid.

    Right and bottom border starts are appended when the requested stride does
    not land exactly on the edge. If a grid axis is smaller than ``patch_size``,
    one clipped full-axis window is returned for that axis.
    """
    patch_height = min(int(patch_size), int(height))
    patch_width = min(int(patch_size), int(width))
    row_offsets = _axis_offsets(int(height), patch_height, int(stride))
    col_offsets = _axis_offsets(int(width), patch_width, int(stride))
    return [
        {
            "row_off": int(row_off),
            "col_off": int(col_off),
            "height": patch_height,
            "width": patch_width,
        }
        for row_off in row_offsets
        for col_off in col_offsets
    ]


def _prediction_2d(prediction: Tensor, window: WindowDict) -> Tensor:
    """Validate one single-channel window prediction and return [H, W]."""
    if prediction.dim() == 3:
        if prediction.shape[0] != 1:
            raise ValueError("Sliding-window predictions with 3 dims must have shape [1, H, W].")
        prediction = prediction[0]
    if prediction.dim() != 2:
        raise ValueError("Sliding-window predictions must have shape [H, W] or [1, H, W].")
    expected = (int(window["height"]), int(window["width"]))
    if tuple(prediction.shape) != expected:
        raise ValueError(f"Prediction shape {tuple(prediction.shape)} does not match window {expected}.")
    return prediction


def _validate_window(window: WindowDict, output_shape: tuple[int, int]) -> tuple[int, int, int, int]:
    """Return a checked row/column window tuple within an output grid."""
    required = {"row_off", "col_off", "height", "width"}
    if not required.issubset(window):
        raise ValueError(f"Window is missing keys {sorted(required - set(window))}: {window}")
    row_off = int(window["row_off"])
    col_off = int(window["col_off"])
    height = int(window["height"])
    width = int(window["width"])
    output_height, output_width = output_shape
    if row_off < 0 or col_off < 0 or height <= 0 or width <= 0:
        raise ValueError(f"Invalid sliding window values: {window}")
    if row_off + height > output_height or col_off + width > output_width:
        raise ValueError(f"Sliding window exceeds output shape {output_shape}: {window}")
    return row_off, col_off, height, width


def _center_coordinate(size: int, reference: Tensor) -> Tensor:
    """Return normalized center coordinates in [-1, 1] for one axis."""
    if size == 1:
        return torch.zeros(1, dtype=reference.dtype, device=reference.device)
    return torch.linspace(-1.0, 1.0, size, dtype=reference.dtype, device=reference.device)


def _gaussian_weight(
    height: int,
    width: int,
    reference: Tensor,
    sigma_scale: float = 0.25,
) -> Tensor:
    """Return a positive center-emphasized [H, W] merge weight."""
    sigma = max(float(sigma_scale), 1.0e-3)
    y = _center_coordinate(height, reference)
    x = _center_coordinate(width, reference)
    grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
    weight = torch.exp(-0.5 * (grid_x.square() + grid_y.square()) / sigma**2)
    return weight.clamp_min(1.0e-3)


def _center_weight(
    height: int,
    width: int,
    reference: Tensor,
) -> Tensor:
    """Return a triangular center-emphasized [H, W] merge weight."""
    y = 1.0 - _center_coordinate(height, reference).abs()
    x = 1.0 - _center_coordinate(width, reference).abs()
    weight = torch.outer(y.clamp_min(0.0), x.clamp_min(0.0))
    return weight.clamp_min(1.0e-3)


def _merge_weight(
    height: int,
    width: int,
    reference: Tensor,
    merge_mode: str,
    sigma_scale: float,
) -> Tensor:
    """Create the requested patch merge weight map."""
    mode = str(merge_mode).lower()
    if mode == "average":
        return torch.ones((height, width), dtype=reference.dtype, device=reference.device)
    if mode == "gaussian":
        return _gaussian_weight(height, width, reference, sigma_scale=sigma_scale)
    if mode == "center":
        return _center_weight(height, width, reference)
    raise ValueError(f"Unsupported merge_mode={merge_mode!r}; expected average, gaussian, or center.")


class StreamingMultiMapMerger:
    """Stream several aligned patch maps into shared full-map accumulators.

    All named maps use the same windows and merge weights. This preserves the
    arithmetic of independent sliding-window merges while avoiding one Python
    tensor object per map and per window. An optional seam map is accumulated
    online from one named prediction using the same float64 statistics as
    :func:`sliding_window_overlap_disagreement`.
    """

    def __init__(
        self,
        output_shape: tuple[int, int],
        *,
        merge_mode: str = "gaussian",
        merge_sigma_scale: float = 0.25,
        seam_key: str | None = None,
    ) -> None:
        output_height, output_width = int(output_shape[0]), int(output_shape[1])
        if output_height <= 0 or output_width <= 0:
            raise ValueError("output_shape must contain positive height and width.")
        self.output_shape = (output_height, output_width)
        self.merge_mode = str(merge_mode)
        self.merge_sigma_scale = float(merge_sigma_scale)
        self.seam_key = None if seam_key is None else str(seam_key)
        self._map_names: tuple[str, ...] | None = None
        self._weighted_sums: dict[str, Tensor] = {}
        self._weight_sum: Tensor | None = None
        self._patch_weights: dict[tuple[int, int, torch.dtype, str], Tensor] = {}
        self._seam_sum: Tensor | None = None
        self._seam_sum_squared: Tensor | None = None
        self._seam_count: Tensor | None = None
        self.window_count = 0

    @staticmethod
    def _validate_batch(name: str, values: Tensor, batch_size: int) -> Tensor:
        if values.dim() == 3:
            values = values.unsqueeze(1)
        if values.dim() != 4 or values.shape[1] != 1:
            raise ValueError(
                f"Streaming map {name!r} must have shape [B,1,H,W] or [B,H,W], "
                f"got {tuple(values.shape)}."
            )
        if values.shape[0] != int(batch_size):
            raise ValueError(
                f"Streaming map {name!r} batch size {values.shape[0]} does not "
                f"match {batch_size} windows."
            )
        return values

    def _initialize(self, batches: Mapping[str, Tensor]) -> None:
        first = next(iter(batches.values()))
        output_height, output_width = self.output_shape
        shape = (1, output_height, output_width)
        self._weight_sum = torch.zeros(shape, dtype=first.dtype, device=first.device)
        self._weighted_sums = {
            name: torch.zeros(shape, dtype=values.dtype, device=values.device)
            for name, values in batches.items()
        }
        if self.seam_key is not None:
            seam_reference = batches[self.seam_key]
            self._seam_sum = torch.zeros(
                shape,
                dtype=torch.float64,
                device=seam_reference.device,
            )
            self._seam_sum_squared = torch.zeros_like(self._seam_sum)
            # Counts are exact integers; int32 halves this full-map buffer
            # relative to the legacy float64 implementation without changing
            # the float64 mean/variance arithmetic below.
            self._seam_count = torch.zeros(
                shape,
                dtype=torch.int32,
                device=seam_reference.device,
            )

    def _patch_weight(self, height: int, width: int, reference: Tensor) -> Tensor:
        key = (int(height), int(width), reference.dtype, str(reference.device))
        weight = self._patch_weights.get(key)
        if weight is None:
            weight = _merge_weight(
                height=int(height),
                width=int(width),
                reference=reference,
                merge_mode=self.merge_mode,
                sigma_scale=self.merge_sigma_scale,
            )
            self._patch_weights[key] = weight
        return weight

    def update(
        self,
        predictions: Mapping[str, Tensor],
        windows: Sequence[WindowDict],
    ) -> None:
        """Accumulate one aligned batch of named single-channel patch maps."""
        if not predictions:
            raise ValueError("At least one named streaming prediction is required.")
        if not windows:
            raise ValueError("At least one streaming window is required.")
        batches = {
            str(name): self._validate_batch(str(name), values, len(windows))
            for name, values in predictions.items()
        }
        map_names = tuple(batches)
        if self._map_names is None:
            self._map_names = map_names
            if self.seam_key is not None and self.seam_key not in batches:
                raise KeyError(f"seam_key={self.seam_key!r} is absent from streaming maps.")
            self._initialize(batches)
        elif map_names != self._map_names:
            raise ValueError(
                f"Streaming map names changed from {self._map_names} to {map_names}."
            )

        assert self._weight_sum is not None
        for batch_index, window in enumerate(windows):
            row_off, col_off, height, width = _validate_window(window, self.output_shape)
            reference = batches[map_names[0]][batch_index, 0]
            expected = (height, width)
            if tuple(reference.shape) != expected:
                raise ValueError(
                    f"Streaming patch shape {tuple(reference.shape)} does not match window {expected}."
                )
            patch_weight = self._patch_weight(height, width, reference)
            row_slice = slice(row_off, row_off + height)
            col_slice = slice(col_off, col_off + width)
            self._weight_sum[:, row_slice, col_slice] += patch_weight.unsqueeze(0)
            for name, values in batches.items():
                patch = values[batch_index, 0]
                if tuple(patch.shape) != expected:
                    raise ValueError(
                        f"Streaming map {name!r} patch shape {tuple(patch.shape)} "
                        f"does not match window {expected}."
                    )
                target = self._weighted_sums[name]
                target[:, row_slice, col_slice] += (
                    patch.to(device=target.device, dtype=target.dtype).unsqueeze(0)
                    * patch_weight.to(device=target.device, dtype=target.dtype).unsqueeze(0)
                )
            if self.seam_key is not None:
                assert self._seam_sum is not None
                assert self._seam_sum_squared is not None
                assert self._seam_count is not None
                seam_values = batches[self.seam_key][batch_index, 0].to(
                    device=self._seam_sum.device,
                    dtype=torch.float64,
                )
                self._seam_sum[:, row_slice, col_slice] += seam_values.unsqueeze(0)
                self._seam_sum_squared[:, row_slice, col_slice] += (
                    seam_values.square().unsqueeze(0)
                )
                self._seam_count[:, row_slice, col_slice] += 1
            self.window_count += 1

    def finalize(self) -> tuple[dict[str, Tensor], Tensor | None, Tensor | None]:
        """Return merged maps plus optional overlap disagreement and count maps."""
        if self._weight_sum is None or not self._weighted_sums:
            raise ValueError("No streaming predictions were accumulated.")
        if torch.any(self._weight_sum <= 0):
            raise ValueError("Streaming windows did not cover every output pixel.")
        merged = {
            name: weighted_sum / self._weight_sum.to(
                device=weighted_sum.device,
                dtype=weighted_sum.dtype,
            )
            for name, weighted_sum in self._weighted_sums.items()
        }
        if self.seam_key is None:
            return merged, None, None
        assert self._seam_sum is not None
        assert self._seam_sum_squared is not None
        assert self._seam_count is not None
        seam_mean = self._seam_sum / self._seam_count.clamp_min(1.0)
        seam_variance = (
            self._seam_sum_squared / self._seam_count.clamp_min(1.0)
            - seam_mean.square()
        ).clamp_min(0.0)
        reference = merged[self.seam_key]
        return (
            merged,
            torch.sqrt(seam_variance).to(dtype=reference.dtype),
            self._seam_count.to(dtype=reference.dtype),
        )


def merge_sliding_window_predictions(
    predictions: Sequence[Tensor],
    windows: Sequence[WindowDict],
    output_shape: tuple[int, int],
    use_gaussian_weight: bool = False,
    merge_mode: str | None = "gaussian",
    merge_sigma_scale: float = 0.25,
) -> Tensor:
    """Merge overlapping single-channel sliding-window predictions.

    Args:
        predictions: One tensor per window with shape [H, W] or [1, H, W].
        windows: Matching row/column window dictionaries.
        output_shape: Full output grid shape ``(H, W)``.
        use_gaussian_weight: Backward-compatible alias for
            ``merge_mode="gaussian"`` when ``merge_mode`` is not set.
        merge_mode: One of ``average``, ``gaussian``, or ``center``.
        merge_sigma_scale: Gaussian sigma on normalized patch coordinates.

    Returns:
        Merged single-channel prediction with shape [1, H, W].
    """
    if not predictions:
        raise ValueError("At least one sliding-window prediction is required.")
    if len(predictions) != len(windows):
        raise ValueError("predictions and windows must have identical lengths.")
    output_height, output_width = int(output_shape[0]), int(output_shape[1])
    if output_height <= 0 or output_width <= 0:
        raise ValueError("output_shape must contain positive height and width.")

    if merge_mode is None:
        merge_mode = "gaussian" if use_gaussian_weight else "average"
    first_prediction = _prediction_2d(predictions[0], windows[0])
    merged = torch.zeros(
        (1, output_height, output_width),
        dtype=first_prediction.dtype,
        device=first_prediction.device,
    )
    weights = torch.zeros_like(merged)

    for prediction, window in zip(predictions, windows):
        prediction_2d = _prediction_2d(prediction, window).to(
            dtype=merged.dtype,
            device=merged.device,
        )
        row_off, col_off, height, width = _validate_window(window, (output_height, output_width))
        patch_weight = _merge_weight(
            height=height,
            width=width,
            reference=prediction_2d,
            merge_mode=merge_mode,
            sigma_scale=merge_sigma_scale,
        )
        row_slice = slice(row_off, row_off + height)
        col_slice = slice(col_off, col_off + width)
        merged[:, row_slice, col_slice] += prediction_2d.unsqueeze(0) * patch_weight.unsqueeze(0)
        weights[:, row_slice, col_slice] += patch_weight.unsqueeze(0)

    if torch.any(weights <= 0):
        raise ValueError("Sliding windows did not cover every output pixel.")
    return merged / weights


def sliding_window_overlap_disagreement(
    predictions: Sequence[Tensor],
    windows: Sequence[WindowDict],
    output_shape: tuple[int, int],
) -> tuple[Tensor, Tensor]:
    """Return per-pixel standard deviation and unweighted overlap count.

    Unlike the merged probability, this diagnostic preserves disagreement
    between shifted crops and therefore exposes patch-boundary sensitivity.
    """
    if not predictions or len(predictions) != len(windows):
        raise ValueError("predictions and windows must be non-empty and have identical lengths.")
    output_height, output_width = int(output_shape[0]), int(output_shape[1])
    first_prediction = _prediction_2d(predictions[0], windows[0])
    sums = torch.zeros(
        (1, output_height, output_width),
        dtype=torch.float64,
        device=first_prediction.device,
    )
    sums_squared = torch.zeros_like(sums)
    counts = torch.zeros_like(sums)
    for prediction, window in zip(predictions, windows):
        values = _prediction_2d(prediction, window).to(
            device=sums.device,
            dtype=sums.dtype,
        )
        row_off, col_off, height, width = _validate_window(
            window,
            (output_height, output_width),
        )
        row_slice = slice(row_off, row_off + height)
        col_slice = slice(col_off, col_off + width)
        sums[:, row_slice, col_slice] += values.unsqueeze(0)
        sums_squared[:, row_slice, col_slice] += values.square().unsqueeze(0)
        counts[:, row_slice, col_slice] += 1.0
    means = sums / counts.clamp_min(1.0)
    variance = (sums_squared / counts.clamp_min(1.0) - means.square()).clamp_min(0.0)
    return torch.sqrt(variance).to(dtype=first_prediction.dtype), counts.to(
        dtype=first_prediction.dtype
    )


def run_sliding_window_sanity_test(patch_size: int = 64, stride: int = 32) -> None:
    """Verify window generation and overlap averaging on a dummy grid."""
    height = int(patch_size) * 2 + 7
    width = int(patch_size) * 2 + 11
    windows = generate_sliding_windows(
        height=height,
        width=width,
        patch_size=int(patch_size),
        stride=int(stride),
    )
    predictions = [
        torch.full((1, window["height"], window["width"]), float(index + 1))
        for index, window in enumerate(windows)
    ]
    merged = merge_sliding_window_predictions(
        predictions=predictions,
        windows=windows,
        output_shape=(height, width),
    )
    if tuple(merged.shape) != (1, height, width):
        raise AssertionError(f"Unexpected merged sliding output shape {tuple(merged.shape)}.")
    if not torch.isfinite(merged).all():
        raise AssertionError("Merged sliding-window output contains NaN or inf.")
    print(
        "Sliding-window sanity test passed:",
        f"windows={len(windows)}",
        f"output={tuple(merged.shape)}",
        f"patch_size={patch_size}",
        f"stride={stride}",
    )


if __name__ == "__main__":
    run_sliding_window_sanity_test()
