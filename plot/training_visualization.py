"""Visualization helpers for ecological boundary training/debugging."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from diagnostics.landcover import landcover_to_diagnostic_boundary
from losses.consistency_losses import ecological_gradient_target, physics_gradient_target
from utils.patch_sampling import landcover_patch_stats
from plot.plot_colormaps import probability_colormap


def _as_cpu_tensor(x: Tensor | np.ndarray | None, dtype: torch.dtype | None = None) -> Tensor | None:
    """Detach tensors and convert arrays to CPU tensors without gradients."""
    if x is None:
        return None
    if isinstance(x, Tensor):
        tensor = x.detach().cpu()
    else:
        tensor = torch.as_tensor(x)
    if dtype is not None:
        tensor = tensor.to(dtype=dtype)
    return tensor


def _looks_like_logits(x: Tensor) -> bool:
    """Return True when a map is likely logits instead of probabilities."""
    if x.numel() == 0:
        return False
    finite = torch.isfinite(x)
    if not torch.any(finite):
        return False
    finite_values = x[finite]
    return bool((finite_values.min() < 0.0) or (finite_values.max() > 1.0))


def _boundary_probability_tensor(boundary_logits_or_prob: Tensor | np.ndarray) -> Tensor:
    """Convert logits/probabilities to a detached CPU probability tensor."""
    tensor = _as_cpu_tensor(boundary_logits_or_prob, dtype=torch.float32)
    if tensor is None:
        raise ValueError("Boundary tensor cannot be None.")
    tensor = torch.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)
    if _looks_like_logits(tensor):
        tensor = torch.sigmoid(tensor)
    return tensor.clamp(0.0, 1.0)


def _first_2d_map(x: Tensor | np.ndarray, prefer_channel_first: bool = True) -> np.ndarray:
    """Extract the first batch/channel map as a 2D NumPy array."""
    tensor = _as_cpu_tensor(x)
    if tensor is None:
        raise ValueError("Cannot extract a map from None.")
    tensor = torch.nan_to_num(tensor.float(), nan=0.0, posinf=0.0, neginf=0.0)
    if tensor.dim() == 4:
        if prefer_channel_first:
            tensor = tensor[0, 0]
        else:
            tensor = tensor[0, :, :, 0]
    elif tensor.dim() == 3:
        tensor = tensor[0]
    elif tensor.dim() != 2:
        raise ValueError(f"Expected a 2D, 3D, or 4D map tensor, got {tuple(tensor.shape)}.")
    return tensor.numpy().astype("float32", copy=False)


def normalize_to_01(
    x: Tensor | np.ndarray,
    valid_mask: Tensor | np.ndarray | None = None,
    percentile_clip: tuple[float, float] = (2, 98),
) -> np.ndarray:
    """Normalize an array to [0, 1] with percentile clipping.

    Args:
        x: Tensor or NumPy array.
        valid_mask: Optional mask marking pixels that should drive percentile
            estimation. Invalid pixels are still returned, but they do not
            determine the display range.
        percentile_clip: Lower/upper percentiles used for robust clipping.

    Returns:
        Float32 NumPy array normalized to [0, 1].
    """
    array = np.asarray(_as_cpu_tensor(x, dtype=torch.float32).numpy(), dtype=np.float32)
    array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
    if valid_mask is not None:
        mask = np.asarray(_as_cpu_tensor(valid_mask).bool().numpy())
        try:
            mask = np.broadcast_to(mask, array.shape)
        except ValueError:
            mask = np.ones_like(array, dtype=bool)
    else:
        mask = np.ones_like(array, dtype=bool)
    values = array[np.isfinite(array) & mask]
    if values.size == 0:
        return np.zeros_like(array, dtype=np.float32)
    low_p, high_p = percentile_clip
    low = float(np.percentile(values, low_p))
    high = float(np.percentile(values, high_p))
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        return np.zeros_like(array, dtype=np.float32)
    normalized = (np.clip(array, low, high) - low) / (high - low)
    return np.nan_to_num(normalized, nan=0.0, posinf=1.0, neginf=0.0).astype("float32")


def _blank_map(shape: tuple[int, int]) -> np.ndarray:
    """Return a blank display panel."""
    return np.zeros(shape, dtype=np.float32)


def _safe_weak_boundary(landcover: Tensor | np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    """Build a weak landcover boundary map for visualization."""
    try:
        landcover_tensor = _as_cpu_tensor(landcover, dtype=torch.long)
        if landcover_tensor is None or landcover_tensor.dim() != 3:
            raise ValueError("landcover must be [B, H, W].")
        weak_boundary, _valid_mask = landcover_to_diagnostic_boundary(landcover_tensor)
        return _first_2d_map(weak_boundary)
    except Exception:
        return _blank_map(target_shape)


def _safe_vegetation_gradient(
    veg_features: Tensor | np.ndarray | None,
    target_shape: tuple[int, int],
) -> np.ndarray:
    """Build the NDVI/EVI gradient target used for visualization."""
    if veg_features is None:
        return _blank_map(target_shape)
    try:
        veg_tensor = _as_cpu_tensor(veg_features, dtype=torch.float32)
        target = ecological_gradient_target(veg_features=veg_tensor)
        return _first_2d_map(target)
    except Exception:
        return _blank_map(target_shape)


def _safe_embedding_gradient(
    z_all: Tensor | np.ndarray | None,
    target_shape: tuple[int, int],
) -> np.ndarray:
    """Build the embedding gradient target used for visualization."""
    if z_all is None:
        return _blank_map(target_shape)
    try:
        z_tensor = _as_cpu_tensor(z_all, dtype=torch.float32)
        target = ecological_gradient_target(z_all=z_tensor)
        return _first_2d_map(target)
    except Exception:
        return _blank_map(target_shape)


def _safe_physics_gradient(
    x_climate: Tensor | np.ndarray | None,
    climate_stats: dict[str, dict[str, float]] | None,
    target_shape: tuple[int, int],
) -> np.ndarray:
    """Build and resize the physics gradient target used for visualization."""
    if x_climate is None:
        return _blank_map(target_shape)
    try:
        climate_tensor = _as_cpu_tensor(x_climate, dtype=torch.float32)
        target = physics_gradient_target(x_climate=climate_tensor, climate_stats=climate_stats)
        if tuple(target.shape[-2:]) != target_shape:
            target = F.interpolate(target, size=target_shape, mode="bilinear", align_corners=False)
        return _first_2d_map(target)
    except Exception:
        return _blank_map(target_shape)


def _safe_temporal_mean(
    veg_features: Tensor | np.ndarray | None,
    channel: int,
    target_shape: tuple[int, int],
) -> np.ndarray:
    """Return first-sample temporal mean for one vegetation channel."""
    if veg_features is None:
        return _blank_map(target_shape)
    try:
        veg_tensor = _as_cpu_tensor(veg_features, dtype=torch.float32)
        if veg_tensor is None or veg_tensor.dim() != 5 or veg_tensor.shape[2] <= channel:
            raise ValueError("Expected veg_features [B, T, C, H, W].")
        mean_map = torch.nan_to_num(
            veg_tensor[:, :, channel].mean(dim=1),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        return _first_2d_map(mean_map)
    except Exception:
        return _blank_map(target_shape)


def _safe_temporal_std_mean(veg_features: Tensor | np.ndarray | None) -> float:
    """Return mean temporal std over NDVI/EVI channels for the first sample."""
    if veg_features is None:
        return 0.0
    try:
        veg_tensor = _as_cpu_tensor(veg_features, dtype=torch.float32)
        if veg_tensor is None or veg_tensor.dim() != 5 or veg_tensor.shape[2] < 2:
            return 0.0
        std_map = torch.nan_to_num(veg_tensor[0, :, :2].std(dim=0, unbiased=False), nan=0.0)
        return float(std_map.mean().item())
    except Exception:
        return 0.0


def _gate_stats(name: str, gate: Tensor | np.ndarray | None) -> list[str]:
    """Return compact gate statistics for the title text."""
    if gate is None:
        return []
    tensor = _as_cpu_tensor(gate, dtype=torch.float32)
    if tensor is None or tensor.numel() == 0:
        return []
    tensor = torch.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)
    return [
        f"{name}_mean={float(tensor.mean().item()):.3f}",
        f"{name}_min={float(tensor.min().item()):.3f}",
        f"{name}_max={float(tensor.max().item()):.3f}",
    ]


def _debug_title(
    title: str | None,
    boundary_map: np.ndarray,
    weak_boundary_map: np.ndarray,
    physics_map: np.ndarray,
    landcover_map: np.ndarray,
    veg_features: Tensor | np.ndarray | None,
    physics_gate: Tensor | np.ndarray | None,
    landcover_gate: Tensor | np.ndarray | None,
) -> str:
    """Build a compact diagnostic title string."""
    try:
        patch_stats = landcover_patch_stats(torch.as_tensor(landcover_map).long())
        valid_ratio = float(patch_stats["valid_ratio"])
        unique_classes = int(patch_stats["unique_known_classes"])
        weak_ratio = float(patch_stats["weak_boundary_ratio"])
    except Exception:
        valid_ratio = 0.0
        unique_classes = 0
        weak_ratio = float(np.mean(weak_boundary_map > 0.5))
    parts = [
        title or "boundary debug",
        f"bprob={float(np.mean(boundary_map)):.3f}/{float(np.min(boundary_map)):.3f}/{float(np.max(boundary_map)):.3f}",
        f"weak={weak_ratio:.3f}",
        f"lc_unique={unique_classes}",
        f"valid={valid_ratio:.3f}",
        f"ndvi_evi_tstd={_safe_temporal_std_mean(veg_features):.3f}",
        f"phys={float(np.mean(physics_map)):.3f}/{float(np.max(physics_map)):.3f}",
    ]
    parts.extend(_gate_stats("phys_gate", physics_gate))
    parts.extend(_gate_stats("land_gate", landcover_gate))
    return " | ".join(parts)


def make_debug_figure(
    boundary_prob: Tensor | np.ndarray,
    landcover: Tensor | np.ndarray,
    veg_features: Tensor | np.ndarray | None = None,
    z_all: Tensor | np.ndarray | None = None,
    x_climate: Tensor | np.ndarray | None = None,
    climate_stats: dict[str, dict[str, float]] | None = None,
    physics_gate: Tensor | np.ndarray | None = None,
    landcover_gate: Tensor | np.ndarray | None = None,
    title: str | None = None,
) -> plt.Figure:
    """Create a 2x4 ecological boundary debugging figure.

    Inputs may be tensors on any device; the function detaches them, uses the
    first batch item, and safely fills missing optional panels with zeros.
    """
    probability = _boundary_probability_tensor(boundary_prob)
    boundary_map = _first_2d_map(probability)
    target_shape = tuple(boundary_map.shape)
    landcover_map = _first_2d_map(_as_cpu_tensor(landcover, dtype=torch.float32))
    weak_boundary_map = _safe_weak_boundary(landcover, target_shape)
    veg_gradient_map = _safe_vegetation_gradient(veg_features, target_shape)
    embed_gradient_map = _safe_embedding_gradient(z_all, target_shape)
    physics_gradient_map = _safe_physics_gradient(x_climate, climate_stats, target_shape)
    ndvi_mean = _safe_temporal_mean(veg_features, 0, target_shape)
    evi_mean = _safe_temporal_mean(veg_features, 1, target_shape)

    panels: list[tuple[str, np.ndarray, Any]] = [
        ("boundary_prob", np.clip(boundary_map, 0.0, 1.0), probability_colormap()),
        ("weak_lc_boundary", normalize_to_01(weak_boundary_map), "gray"),
        ("veg_gradient", normalize_to_01(veg_gradient_map), "viridis"),
        ("embed_gradient", normalize_to_01(embed_gradient_map), "viridis"),
        ("physics_gradient", normalize_to_01(physics_gradient_map), "viridis"),
        ("NDVI_mean", normalize_to_01(ndvi_mean), "RdYlGn"),
        ("EVI_mean", normalize_to_01(evi_mean), "RdYlGn"),
        ("landcover_id", landcover_map.astype("float32", copy=False), "tab20"),
    ]

    figure, axes = plt.subplots(2, 4, figsize=(14, 7.8), constrained_layout=True)
    figure.suptitle(
        _debug_title(
            title,
            boundary_map,
            weak_boundary_map,
            physics_gradient_map,
            landcover_map,
            veg_features,
            physics_gate,
            landcover_gate,
        ),
        fontsize=9,
    )
    for axis, (panel_title, image, cmap) in zip(axes.flat, panels):
        image = np.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0)
        if panel_title == "landcover_id":
            artist = axis.imshow(image, cmap=cmap, interpolation="nearest", vmin=0, vmax=12)
        else:
            artist = axis.imshow(image, cmap=cmap, interpolation="nearest", vmin=0.0, vmax=1.0)
        axis.set_title(panel_title, fontsize=9)
        axis.set_xticks([])
        axis.set_yticks([])
        figure.colorbar(artist, ax=axis, fraction=0.046, pad=0.04)
    return figure


def save_debug_visualization(
    output_path: str | Path,
    boundary_logits: Tensor | np.ndarray,
    landcover: Tensor | np.ndarray,
    veg_features: Tensor | np.ndarray | None = None,
    z_all: Tensor | np.ndarray | None = None,
    x_climate: Tensor | np.ndarray | None = None,
    climate_stats: dict[str, dict[str, float]] | None = None,
    physics_gate: Tensor | np.ndarray | None = None,
    landcover_gate: Tensor | np.ndarray | None = None,
    title: str | None = None,
) -> None:
    """Save a PNG debug figure for one batch/patch."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure = make_debug_figure(
        boundary_prob=_boundary_probability_tensor(boundary_logits),
        landcover=landcover,
        veg_features=veg_features,
        z_all=z_all,
        x_climate=x_climate,
        climate_stats=climate_stats,
        physics_gate=physics_gate,
        landcover_gate=landcover_gate,
        title=title,
    )
    figure.savefig(path, dpi=160)
    plt.close(figure)


def make_boundary_overlay_figure(
    boundary_prob: Tensor | np.ndarray,
    veg_features: Tensor | np.ndarray,
    landcover: Tensor | np.ndarray | None = None,
    threshold: float = 0.5,
    base: str = "ndvi",
    alpha: float = 0.85,
    contour_color: str = "cyan",
    title: str | None = None,
) -> plt.Figure:
    """Overlay predicted ecological boundary contours on vegetation context."""
    probability = _boundary_probability_tensor(boundary_prob)
    boundary_map = _first_2d_map(probability)
    target_shape = tuple(boundary_map.shape)
    ndvi_mean = _safe_temporal_mean(veg_features, 0, target_shape)
    evi_mean = _safe_temporal_mean(veg_features, 1, target_shape)
    veg_gradient = _safe_vegetation_gradient(veg_features, target_shape)

    if base == "ndvi":
        base_image = normalize_to_01(ndvi_mean)
        cmap = "RdYlGn"
        rgb = None
    elif base == "evi":
        base_image = normalize_to_01(evi_mean)
        cmap = "RdYlGn"
        rgb = None
    elif base == "rgb_false":
        rgb = np.stack(
            [
                normalize_to_01(ndvi_mean),
                normalize_to_01(evi_mean),
                normalize_to_01(veg_gradient),
            ],
            axis=-1,
        )
        base_image = rgb
        cmap = None
    else:
        raise ValueError("base must be one of 'ndvi', 'evi', or 'rgb_false'.")

    figure, axis = plt.subplots(1, 1, figsize=(7, 6), constrained_layout=True)
    if rgb is not None:
        axis.imshow(base_image, interpolation="nearest", alpha=alpha)
    else:
        axis.imshow(base_image, cmap=cmap, interpolation="nearest", alpha=alpha, vmin=0.0, vmax=1.0)
    levels = [float(threshold)]
    if np.nanmax(boundary_map) >= threshold and np.nanmin(boundary_map) <= threshold:
        axis.contour(boundary_map, levels=levels, colors=contour_color, linewidths=1.0)
    else:
        axis.contour((boundary_map >= threshold).astype("float32"), levels=[0.5], colors=contour_color)
    if landcover is not None:
        weak_boundary = _safe_weak_boundary(landcover, target_shape)
        if np.any(weak_boundary > 0.5):
            axis.contour(weak_boundary, levels=[0.5], colors="white", linewidths=0.8, linestyles="dashed")
    axis.set_title(title or f"boundary overlay ({base})", fontsize=10)
    axis.set_xticks([])
    axis.set_yticks([])
    return figure


def save_boundary_overlay(
    output_path: str | Path,
    boundary_logits: Tensor | np.ndarray,
    veg_features: Tensor | np.ndarray,
    landcover: Tensor | np.ndarray | None = None,
    threshold: float = 0.5,
    base: str = "ndvi",
    title: str | None = None,
) -> None:
    """Save an ecological boundary contour overlay PNG."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure = make_boundary_overlay_figure(
        boundary_prob=_boundary_probability_tensor(boundary_logits),
        veg_features=veg_features,
        landcover=landcover,
        threshold=threshold,
        base=base,
        title=title,
    )
    figure.savefig(path, dpi=180)
    plt.close(figure)


def save_boundary_numpy(output_path: str | Path, boundary_logits: Tensor | np.ndarray) -> None:
    """Save sigmoid boundary probabilities as a NumPy array."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    probability = _boundary_probability_tensor(boundary_logits)
    if probability.dim() == 4 and probability.shape[1] == 1:
        probability = probability[:, 0]
    np.save(path, probability.numpy().astype("float32", copy=False))


def save_boundary_heatmap(
    output_path: str | Path,
    boundary_prob: Tensor | np.ndarray,
    title: str | None = None,
) -> None:
    """Save a compact heatmap using the actual probability scale [0, 1]."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    probability = _boundary_probability_tensor(boundary_prob)
    probability_map = _first_2d_map(probability)
    figure, axis = plt.subplots(1, 1, figsize=(7, 6), constrained_layout=True)
    probability_cmap = probability_colormap(masked_color="white")
    artist = axis.imshow(probability_map, cmap=probability_cmap, vmin=0.0, vmax=1.0)
    axis.set_title(title or "boundary_prob", fontsize=10)
    axis.set_xticks([])
    axis.set_yticks([])
    colorbar = figure.colorbar(artist, ax=axis, fraction=0.046, pad=0.04)
    colorbar.set_label("Generalized ecological-transition probability")
    figure.savefig(path, dpi=180)
    plt.close(figure)


def run_visualization_sanity_test(
    output_dir: str | Path = "artifacts/checks/visualization/debug_images",
    tensorboard_dir: str | Path = "artifacts/checks/visualization/tensorboard",
    device: str = "cpu",
) -> None:
    """Create one dummy debug figure and optional TensorBoard event."""
    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        print("CUDA is unavailable; running visualization check on CPU.")
        target_device = torch.device("cpu")

    torch.manual_seed(61)
    batch_size, time_steps, height, width, embed_dim = 2, 12, 16, 16, 48
    boundary_logits = torch.randn(batch_size, 1, height, width, device=target_device)
    landcover = torch.randint(0, 13, (batch_size, height, width), device=target_device)
    veg_features = torch.randn(batch_size, time_steps, 12, height, width, device=target_device)
    z_all = torch.randn(batch_size, height, width, embed_dim, device=target_device)
    x_climate = torch.randn(batch_size, time_steps, 6, height // 4, width // 4, device=target_device)
    climate_y = torch.linspace(0.0, 1.0, height // 4, device=target_device).view(1, 1, 1, -1, 1)
    climate_x = torch.linspace(0.0, 1.0, width // 4, device=target_device).view(1, 1, 1, 1, -1)
    x_climate[:, :, 0:1] = x_climate[:, :, 0:1] + climate_x
    x_climate[:, :, 3:4] = x_climate[:, :, 3:4] + climate_y

    output_path = Path(output_dir) / "visualization_check.png"
    save_debug_visualization(
        output_path=output_path,
        boundary_logits=boundary_logits,
        landcover=landcover,
        veg_features=veg_features,
        z_all=z_all,
        x_climate=x_climate,
        title="visualization-check",
    )
    save_boundary_overlay(
        output_path=Path(output_dir) / "visualization_overlay_check.png",
        boundary_logits=boundary_logits,
        veg_features=veg_features,
        landcover=landcover,
        title="visualization-overlay-check",
    )

    try:
        from plot.tensorboard_logger import BoundaryTensorBoardLogger

        logger = BoundaryTensorBoardLogger(tensorboard_dir)
        if logger.enabled:
            logger.log_debug_images(
                step=0,
                boundary_logits=boundary_logits,
                landcover=landcover,
                veg_features=veg_features,
                z_all=z_all,
                x_climate=x_climate,
                prefix="check",
            )
            logger.close()
    except Exception as exc:
        print(f"TensorBoard visualization check skipped: {exc}")

    print(f"Visualization sanity test passed: {output_path}")
