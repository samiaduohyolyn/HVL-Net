"""Diagnostics for vegetation encoder inputs and processed vegetation rasters."""

from __future__ import annotations

from pathlib import Path

import torch

from .encoder import (
    FILL_METHOD_CHANNEL,
    FILL_METHOD_LABELS,
    MASK_REASON_CHANNEL,
    MASK_REASON_LABELS,
    TEMPORAL_GAP_LENGTH_CHANNEL,
    VALID_OBS_COUNT_CHANNEL,
    VegetationTokenConfidence,
)


DATA_DIR = Path("data")
VEGETATION_FILLED_DIR = DATA_DIR / "ndvi_evi_filled"
VEGETATION_GAPMASK_DIR = DATA_DIR / "ndvi_evi_gapmask"
NDVI_FILLED_BAND = 3
MASK_REASON_BAND = 1
VALID_OBS_COUNT_BAND = 2
TEMPORAL_GAP_LENGTH_BAND = 3
FILL_METHOD_BAND = 4


def _require_raster_dependencies():
    """Import raster dependencies only for processed-raster diagnostics."""
    try:
        import numpy as np
        import rasterio
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Vegetation processed-data diagnostics require numpy and rasterio "
            "in the active environment."
        ) from exc
    return np, rasterio


def _paired_processed_files(city: str) -> list[tuple[Path, Path]]:
    """Pair monthly filled vegetation rasters with QA rasters."""
    filled_dir = VEGETATION_FILLED_DIR / city
    gapmask_dir = VEGETATION_GAPMASK_DIR / city
    filled_files = sorted(filled_dir.glob("*_filled.tif"))
    if not filled_files:
        raise FileNotFoundError(f"No processed vegetation rasters found in {filled_dir}")

    pairs: list[tuple[Path, Path]] = []
    missing_gapmasks: list[Path] = []
    for filled_path in filled_files:
        gapmask_path = gapmask_dir / filled_path.name.replace("_filled.tif", "_gapmask.tif")
        if not gapmask_path.exists():
            missing_gapmasks.append(gapmask_path)
            continue
        pairs.append((filled_path, gapmask_path))

    if missing_gapmasks:
        examples = ", ".join(str(path) for path in missing_gapmasks[:3])
        raise FileNotFoundError(f"Missing vegetation gapmask rasters, e.g. {examples}")
    return pairs


def _remap_numpy_categories(values, max_known: int, invalid_id: int, np):
    """Map raster QA values to compact diagnostic ids."""
    rounded = np.rint(values).astype("int64", copy=False)
    known = (rounded >= 0) & (rounded <= max_known)
    return np.where(known, rounded, invalid_id).astype("int64", copy=False)


def _category_summary(counts, labels: tuple[str, ...]) -> dict[str, dict[str, float | int]]:
    """Build count/ratio summary from a fixed category counter."""
    total = max(int(counts.sum()), 1)
    return {
        label: {
            "count": int(counts[index]),
            "ratio": float(counts[index] / total),
        }
        for index, label in enumerate(labels)
    }


def audit_processed_vegetation(
    city: str,
    ndvi_nodata_value: float = -9999.0,
) -> dict[str, object]:
    """Audit processed vegetation rasters used to build encoder inputs.

    Statistics are computed over tokens inside the AOI. Outside-AOI pixels are
    excluded using ``MASK_REASON == 255`` from the gapmask raster.
    """
    np, rasterio = _require_raster_dependencies()
    pairs = _paired_processed_files(city)
    confidence_module = VegetationTokenConfidence().eval()

    fill_counts = np.zeros(len(FILL_METHOD_LABELS), dtype="int64")
    reason_counts = np.zeros(len(MASK_REASON_LABELS), dtype="int64")
    token_count = 0
    outside_count = 0
    ndvi_nodata_count = 0
    confidence_count = 0
    confidence_sum = 0.0
    confidence_min = float("inf")
    confidence_max = float("-inf")

    with torch.no_grad():
        for filled_path, gapmask_path in pairs:
            with rasterio.open(filled_path) as filled, rasterio.open(gapmask_path) as gapmask:
                if filled.count < NDVI_FILLED_BAND:
                    raise ValueError(f"Missing NDVI_filled band in {filled_path}")
                if gapmask.count < FILL_METHOD_BAND:
                    raise ValueError(f"Missing QA bands in {gapmask_path}")
                if (filled.width, filled.height) != (gapmask.width, gapmask.height):
                    raise ValueError(f"Grid shape mismatch: {filled_path} vs {gapmask_path}")

                for _, window in gapmask.block_windows(MASK_REASON_BAND):
                    mask_reason = gapmask.read(MASK_REASON_BAND, window=window)
                    inside_aoi = mask_reason != 255
                    outside_count += int((~inside_aoi).sum())
                    if not inside_aoi.any():
                        continue

                    valid_obs_count = gapmask.read(VALID_OBS_COUNT_BAND, window=window)
                    gap_length = gapmask.read(TEMPORAL_GAP_LENGTH_BAND, window=window)
                    fill_method = gapmask.read(FILL_METHOD_BAND, window=window)
                    ndvi_filled = filled.read(NDVI_FILLED_BAND, window=window)

                    fill_ids = _remap_numpy_categories(fill_method, 2, 3, np)
                    reason_ids = _remap_numpy_categories(mask_reason, 5, 6, np)
                    fill_counts += np.bincount(
                        fill_ids[inside_aoi].reshape(-1),
                        minlength=len(FILL_METHOD_LABELS),
                    )[: len(FILL_METHOD_LABELS)]
                    reason_counts += np.bincount(
                        reason_ids[inside_aoi].reshape(-1),
                        minlength=len(MASK_REASON_LABELS),
                    )[: len(MASK_REASON_LABELS)]

                    inside_count = int(inside_aoi.sum())
                    token_count += inside_count
                    ndvi_nodata_count += int(
                        np.isclose(ndvi_filled[inside_aoi], ndvi_nodata_value).sum()
                    )

                    # Compute confidence with the same module used by VegetationEncoder.
                    features = torch.zeros((inside_count, 1, 12), dtype=torch.float32)
                    features[:, 0, VALID_OBS_COUNT_CHANNEL] = torch.from_numpy(
                        valid_obs_count[inside_aoi].astype("float32", copy=False)
                    )
                    features[:, 0, FILL_METHOD_CHANNEL] = torch.from_numpy(
                        fill_method[inside_aoi].astype("float32", copy=False)
                    )
                    features[:, 0, TEMPORAL_GAP_LENGTH_CHANNEL] = torch.from_numpy(
                        gap_length[inside_aoi].astype("float32", copy=False)
                    )
                    features[:, 0, MASK_REASON_CHANNEL] = torch.from_numpy(
                        mask_reason[inside_aoi].astype("float32", copy=False)
                    )
                    confidence = confidence_module(features).reshape(-1)
                    confidence_count += int(confidence.numel())
                    confidence_sum += float(confidence.sum().item())
                    confidence_min = min(confidence_min, float(confidence.min().item()))
                    confidence_max = max(confidence_max, float(confidence.max().item()))

    if token_count == 0 or confidence_count == 0:
        raise RuntimeError(f"No inside-AOI vegetation tokens found for {city}")

    return {
        "city": city,
        "monthly_files": len(pairs),
        "inside_aoi_tokens": token_count,
        "outside_aoi_pixels_scanned": outside_count,
        "fill_method": _category_summary(fill_counts, FILL_METHOD_LABELS),
        "mask_reason": _category_summary(reason_counts, MASK_REASON_LABELS),
        "confidence": {
            "min": confidence_min,
            "mean": float(confidence_sum / confidence_count),
            "max": confidence_max,
        },
        "ndvi_filled_nodata": {
            "value": float(ndvi_nodata_value),
            "count": ndvi_nodata_count,
            "ratio": float(ndvi_nodata_count / token_count),
            "present": bool(ndvi_nodata_count > 0),
        },
    }


def _print_distribution(title: str, summary: dict[str, dict[str, float | int]]) -> None:
    """Print a fixed-category diagnostic distribution."""
    print(title)
    for label, values in summary.items():
        print(f"  {label:26s} count={values['count']:12,d} ratio={values['ratio']:.6f}")


def print_processed_vegetation_audit(city: str) -> None:
    """Print processed-raster diagnostics for one city code."""
    audit = audit_processed_vegetation(city=city)
    print(f"Vegetation processed-data audit: city={audit['city']}")
    print(f"Monthly files: {audit['monthly_files']}")
    print(f"Inside-AOI tokens: {audit['inside_aoi_tokens']:,}")
    _print_distribution("FILL_METHOD distribution:", audit["fill_method"])
    _print_distribution("MASK_REASON distribution:", audit["mask_reason"])
    confidence = audit["confidence"]
    print(
        "Confidence: "
        f"min={confidence['min']:.6f} "
        f"mean={confidence['mean']:.6f} "
        f"max={confidence['max']:.6f}"
    )
    ndvi = audit["ndvi_filled_nodata"]
    print(
        "NDVI_filled nodata check: "
        f"value={ndvi['value']:.1f} "
        f"present={ndvi['present']} "
        f"count={ndvi['count']:,} "
        f"ratio={ndvi['ratio']:.6f}"
    )
