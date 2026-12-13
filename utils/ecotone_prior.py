"""Build gradient-based generalized ecological transition-zone weak-label priors.

The priors are map products on the processed vegetation reference grid. They
are not model inputs and do not create a fourth modality. They provide weak
supervision for ecological boundary intensity. The current builder uses direct
spatial-gradient consensus rather than partition-model state boundaries.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from experiments.artifacts import created_at, timestamped, write_artifact_manifest

from utils.hydrothermal import (
    CLIMATE_FEATURE_ORDER,
    hydrothermal_states_np,
    hydrothermal_transition_target_np,
    lagged_response_transition_np,
    robust_normalize_np,
)
try:
    import geopandas as gpd
except ModuleNotFoundError:  # pragma: no cover
    gpd = None

try:
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.features import rasterize
    from rasterio.warp import reproject
except ModuleNotFoundError:  # pragma: no cover
    rasterio = None
    Resampling = None
    rasterize = None
    reproject = None

try:
    import xarray as xr
except ModuleNotFoundError:  # pragma: no cover
    xr = None

try:
    from scipy import ndimage
except ModuleNotFoundError:  # pragma: no cover
    ndimage = None

DATA_DIR = Path("data")
NODATA = -9999.0
CLIMATE_VARIABLES = ("ppt", "tmax", "tmin", "vpd", "soil", "pet")
PRIOR_TRAIN_YEARS = (2018, 2019, 2020, 2021, 2022, 2023)
CLIMATE_NATIVE_EDGE_BUFFER_PIXELS = 1
EVIDENCE_CALIBRATION_PERCENTILES = (2.0, 98.0)
EVIDENCE_VALID_EDGE_BUFFER_PIXELS = 1
DEFAULT_CONFLICT_STRENGTH = 2.0
DEFAULT_LAG_GRADIENT_WEIGHT = 0.0
MASK_AWARE_MINIMUM_SUPPORT = 0.50
ECOTONE_PRIOR_VARIANT_WEIGHTS: dict[str, dict[str, float]] = {
    "L4": {
        "vegetation_gradient_weight": 0.35,
        "climate_gradient_weight": 0.35,
        "coupling_weight": 0.30,
    },
}
FILLED_PATTERN = re.compile(
    r"^S2_NDVI_EVI_(?:V\d+_)?\d{4}_\d{2}_.+_filled\.tif$",
    re.IGNORECASE,
)
STATS_PATTERN = re.compile(r"^S2_NDVI_EVI_(?:V\d+_)?\d{4}_\d{2}_.+\.tif$", re.IGNORECASE)
GAPMASK_PATTERN = re.compile(
    r"^S2_NDVI_EVI_(?:V\d+_)?\d{4}_\d{2}_.+_gapmask\.tif$",
    re.IGNORECASE,
)

_VEGETATION_STATE_CACHE: dict[tuple[str, int, int], dict[str, np.ndarray]] = {}
_VEGETATION_PRIOR_CACHE: dict[tuple[str, int, int, tuple[int, ...]], tuple[np.ndarray, dict[str, Any]]] = {}
_CLIMATE_NATIVE_STACK_CACHE: dict[
    tuple[str, tuple[int, ...]],
    tuple[np.ndarray, list[str], dict[str, dict[str, float]], np.ndarray, dict[str, Any]],
] = {}
_COUPLING_PRIOR_CACHE: dict[
    tuple[str, int, int, tuple[int, ...], float],
    tuple[np.ndarray, np.ndarray, dict[str, Any]],
] = {}


def _log(message: str, *, flush: bool = False) -> None:
    print(timestamped(message), flush=flush)


def _require_rasterio() -> None:
    if rasterio is None:
        raise ModuleNotFoundError("rasterio is required to build ecotone priors.")


def _require_geopandas() -> None:
    if gpd is None:
        raise ModuleNotFoundError("geopandas is required to build region-boundary priors.")


def get_reference_profile(city: str) -> tuple[dict[str, Any], Path]:
    """Return the processed vegetation reference profile and source path."""
    _require_rasterio()
    city = city.upper()
    directory = DATA_DIR / "ndvi_evi_filled" / city
    if not directory.exists():
        raise FileNotFoundError(f"Vegetation filled directory not found: {directory}")
    candidates = sorted(path for path in directory.glob("*.tif") if FILLED_PATTERN.match(path.name))
    if not candidates:
        raise FileNotFoundError(
            f"No processed filled vegetation raster found in {directory}; expected S2_NDVI_EVI_*_{city}_*_filled.tif"
        )
    reference_path = candidates[0]
    with rasterio.open(reference_path) as dataset:
        profile = dataset.profile.copy()
        profile["crs"] = dataset.crs
        profile["transform"] = dataset.transform
        profile["width"] = dataset.width
        profile["height"] = dataset.height
        profile["bounds"] = dataset.bounds
        profile["nodata"] = dataset.nodata
    return profile, reference_path


def normalize_map(x: np.ndarray, valid_mask: np.ndarray | None = None, eps: float = 1.0e-6) -> np.ndarray:
    """Normalize finite raster values to [0, 1]."""
    array = np.asarray(x, dtype="float32")
    finite = np.isfinite(array)
    valid = finite if valid_mask is None else (finite & np.asarray(valid_mask, dtype=bool))
    output = np.zeros_like(array, dtype="float32")
    if not np.any(valid):
        return output
    values = array[valid]
    min_value = float(np.nanmin(values))
    max_value = float(np.nanmax(values))
    if max_value - min_value < float(eps):
        return output
    output[finite] = (array[finite] - min_value) / (max_value - min_value)
    output = np.clip(output, 0.0, 1.0)
    if valid_mask is not None:
        output[~np.asarray(valid_mask, dtype=bool)] = 0.0
    return output.astype("float32", copy=False)


def _erode_valid_mask(valid_mask: np.ndarray, pixels: int = 1) -> np.ndarray:
    """Remove pixels whose spatial gradient can touch an invalid observation."""
    valid = np.asarray(valid_mask, dtype=bool)
    iterations = max(int(pixels), 0)
    if iterations == 0 or not np.any(valid):
        return valid.copy()
    if ndimage is not None:
        eroded = ndimage.binary_erosion(
            valid,
            structure=ndimage.generate_binary_structure(2, 2),
            iterations=iterations,
            border_value=0,
        )
    else:  # pragma: no cover - scipy is available in the project environment
        eroded = valid.copy()
        for _ in range(iterations):
            padded = np.pad(eroded, ((1, 1), (1, 1)), mode="constant", constant_values=False)
            eroded = np.logical_and.reduce(
                [
                    padded[row : row + valid.shape[0], col : col + valid.shape[1]]
                    for row in range(3)
                    for col in range(3)
                ]
            )
    # Tiny synthetic regions should remain usable rather than disappearing
    # solely because of the diagnostic edge buffer.
    return eroded.astype(bool) if np.any(eroded) else valid.copy()


def _calibration_statistics(values: np.ndarray, valid_mask: np.ndarray) -> dict[str, float]:
    array = np.asarray(values, dtype="float32")
    valid = np.asarray(valid_mask, dtype=bool) & np.isfinite(array)
    sample = array[valid]
    if sample.size == 0:
        return {
            "count": 0,
            "mean": 0.0,
            "p02": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "p98": 0.0,
            "max": 0.0,
            "ge_0p5_ratio": 0.0,
        }
    quantiles = np.quantile(sample, (0.02, 0.50, 0.95, 0.98))
    return {
        "count": int(sample.size),
        "mean": float(sample.mean()),
        "p02": float(quantiles[0]),
        "p50": float(quantiles[1]),
        "p95": float(quantiles[2]),
        "p98": float(quantiles[3]),
        "max": float(sample.max()),
        "ge_0p5_ratio": float((sample >= 0.5).mean()),
    }


def calibrate_process_evidence(
    vegetation_gradient: np.ndarray,
    climate_gradient: np.ndarray,
    coupling_strength: np.ndarray,
    valid_mask: np.ndarray,
    *,
    lower_percentile: float = EVIDENCE_CALIBRATION_PERCENTILES[0],
    upper_percentile: float = EVIDENCE_CALIBRATION_PERCENTILES[1],
    edge_buffer_pixels: int = EVIDENCE_VALID_EDGE_BUFFER_PIXELS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Calibrate all process evidence on one shared, edge-safe domain.

    This is a source-wise robust affine calibration, not a top-k label rule:
    it neither fixes regional prevalence nor changes the spatial rank inside
    a source. The shared mask prevents AOI/no-data discontinuities from
    defining the vegetation scale.
    """
    arrays = {
        "vegetation_gradient": np.asarray(vegetation_gradient, dtype="float32"),
        "climate_gradient": np.asarray(climate_gradient, dtype="float32"),
        "vegetation_climate_coupling": np.asarray(coupling_strength, dtype="float32"),
    }
    shape = arrays["vegetation_gradient"].shape
    if any(array.shape != shape for array in arrays.values()):
        raise ValueError(
            "Vegetation, climate, and coupling evidence must share one shape; "
            f"got { {name: array.shape for name, array in arrays.items()} }."
        )
    valid = np.asarray(valid_mask, dtype=bool)
    if valid.shape != shape:
        raise ValueError(f"valid_mask must match evidence shape {shape}, got {valid.shape}.")
    for array in arrays.values():
        valid &= np.isfinite(array)
    calibration_mask = _erode_valid_mask(valid, edge_buffer_pixels)
    if not np.any(calibration_mask):
        raise ValueError("Shared process-evidence calibration domain contains no valid pixels.")

    calibrated: dict[str, np.ndarray] = {}
    source_diagnostics: dict[str, Any] = {}
    for name, array in arrays.items():
        calibrated_array = robust_normalize_np(
            array,
            calibration_mask,
            lower_percentile=float(lower_percentile),
            upper_percentile=float(upper_percentile),
        ).astype("float32")
        calibrated[name] = calibrated_array
        source_diagnostics[name] = {
            "before": _calibration_statistics(array, calibration_mask),
            "after": _calibration_statistics(calibrated_array, calibration_mask),
        }

    diagnostics: dict[str, Any] = {
        "method": "shared_valid_domain_sourcewise_robust_affine_calibration",
        "lower_percentile": float(lower_percentile),
        "upper_percentile": float(upper_percentile),
        "edge_buffer_pixels": int(edge_buffer_pixels),
        "prevalence_forcing": False,
        "rank_transform": False,
        "input_valid_ratio": float(valid.mean()),
        "calibration_valid_ratio": float(calibration_mask.mean()),
        "sources": source_diagnostics,
    }
    return (
        calibrated["vegetation_gradient"],
        calibrated["climate_gradient"],
        calibrated["vegetation_climate_coupling"],
        calibration_mask,
        diagnostics,
    )


def spatial_gradient_magnitude_np(x: np.ndarray) -> np.ndarray:
    """Compute finite-safe 2D gradient magnitude with reflect padding."""
    array = np.nan_to_num(np.asarray(x, dtype="float32"), nan=0.0, posinf=0.0, neginf=0.0)
    padded = np.pad(array, ((1, 1), (1, 1)), mode="reflect")
    dx = (
        padded[0:-2, 2:] + 2.0 * padded[1:-1, 2:] + padded[2:, 2:]
        - padded[0:-2, 0:-2] - 2.0 * padded[1:-1, 0:-2] - padded[2:, 0:-2]
    ) / 8.0
    dy = (
        padded[2:, 0:-2] + 2.0 * padded[2:, 1:-1] + padded[2:, 2:]
        - padded[0:-2, 0:-2] - 2.0 * padded[0:-2, 1:-1] - padded[0:-2, 2:]
    ) / 8.0
    return np.sqrt(dx * dx + dy * dy + 1.0e-12).astype("float32", copy=False)


def _diagnostics(array: np.ndarray) -> dict[str, float]:
    valid = np.isfinite(array)
    if not np.any(valid):
        return {
            "min": 0.0,
            "mean": 0.0,
            "max": 0.0,
            "p50": 0.0,
            "p85": 0.0,
            "p95": 0.0,
            "ratio_ge_0_3": 0.0,
            "ratio_ge_0_5": 0.0,
            "ratio_ge_2_over_3": 0.0,
        }
    values = array[valid]
    return {
        "min": float(np.nanmin(values)),
        "mean": float(np.nanmean(values)),
        "max": float(np.nanmax(values)),
        "p50": float(np.nanquantile(values, 0.50)),
        "p85": float(np.nanquantile(values, 0.85)),
        "p95": float(np.nanquantile(values, 0.95)),
        "ratio_ge_0_3": float(np.mean(values >= 0.3)),
        "ratio_ge_0_5": float(np.mean(values >= 0.5)),
        "ratio_ge_2_over_3": float(np.mean(values >= (2.0 / 3.0))),
    }


def _read_raster_band(path: Path, band: int, expected_shape: tuple[int, int]) -> np.ndarray:
    _require_rasterio()
    with rasterio.open(path) as dataset:
        values = dataset.read(int(band)).astype("float32")
        nodata = dataset.nodata
    if values.shape != expected_shape:
        values = values[: expected_shape[0], : expected_shape[1]]
    if nodata is not None:
        values = np.where(values == nodata, np.nan, values)
    values = np.where(values == NODATA, np.nan, values)
    values[~np.isfinite(values)] = 0.0
    return values.astype("float32", copy=False)


def _read_raster_band_nan(path: Path, band: int, expected_shape: tuple[int, int]) -> np.ndarray:
    """Read one raster band as float32 with invalid pixels set to NaN."""
    _require_rasterio()
    with rasterio.open(path) as dataset:
        values = dataset.read(int(band)).astype("float32")
        mask = dataset.read_masks(int(band)) > 0
        nodata = dataset.nodata
    if values.shape != expected_shape:
        values = values[: expected_shape[0], : expected_shape[1]]
        mask = mask[: expected_shape[0], : expected_shape[1]]
    invalid = ~mask
    if nodata is not None:
        invalid |= values == nodata
    invalid |= values == NODATA
    invalid |= ~np.isfinite(values)
    values[invalid] = np.nan
    return values.astype("float32", copy=False)


def _read_raster_bands_nan(path: Path, bands: tuple[int, ...], expected_shape: tuple[int, int]) -> np.ndarray:
    """Read multiple raster bands as [C,H,W] with invalid pixels set to NaN."""
    _require_rasterio()
    with rasterio.open(path) as dataset:
        data = dataset.read(list(bands)).astype("float32")
        masks = dataset.read_masks(list(bands)) > 0
        nodatavals = dataset.nodatavals
    if data.shape[1:] != expected_shape:
        data = data[:, : expected_shape[0], : expected_shape[1]]
        masks = masks[:, : expected_shape[0], : expected_shape[1]]
    for out_index, band in enumerate(bands):
        nodata = nodatavals[int(band) - 1] if nodatavals and int(band) - 1 < len(nodatavals) else None
        invalid = ~masks[out_index]
        if nodata is not None:
            invalid |= data[out_index] == nodata
        invalid |= data[out_index] == NODATA
        invalid |= ~np.isfinite(data[out_index])
        data[out_index][invalid] = np.nan
    return data.astype("float32", copy=False)


def _nanmean_arrays(arrays: list[np.ndarray], expected_shape: tuple[int, int]) -> np.ndarray:
    """Finite-safe mean without RuntimeWarning on all-NaN pixels."""
    if not arrays:
        return np.full(expected_shape, np.nan, dtype="float32")
    stack = np.stack(arrays, axis=0).astype("float32", copy=False)
    finite = np.isfinite(stack)
    counts = finite.sum(axis=0)
    sums = np.where(finite, stack, 0.0).sum(axis=0)
    output = np.divide(
        sums,
        np.maximum(counts, 1),
        out=np.full(expected_shape, np.nan, dtype="float32"),
        where=counts > 0,
    )
    return output.astype("float32", copy=False)


def _nanstd_arrays(arrays: list[np.ndarray], mean: np.ndarray, expected_shape: tuple[int, int]) -> np.ndarray:
    """Finite-safe temporal standard deviation."""
    if not arrays:
        return np.full(expected_shape, np.nan, dtype="float32")
    stack = np.stack(arrays, axis=0).astype("float32", copy=False)
    finite = np.isfinite(stack)
    counts = finite.sum(axis=0)
    centered = np.where(finite, stack - mean[None, :, :], 0.0)
    var = np.divide(
        (centered * centered).sum(axis=0),
        np.maximum(counts, 1),
        out=np.full(expected_shape, np.nan, dtype="float32"),
        where=counts > 0,
    )
    return np.sqrt(np.maximum(var, 0.0)).astype("float32", copy=False)


def _temporal_mean_band(city: str, source: str, band: int, expected_shape: tuple[int, int]) -> np.ndarray:
    files = _discover_filled_files(city) if source == "filled" else _discover_stats_files(city)
    arrays = [_read_raster_band_nan(path, band, expected_shape) for path in files]
    return _nanmean_arrays(arrays, expected_shape)


def _temporal_mean_std_band_stream(
    files: list[Path],
    band: int,
    expected_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute temporal mean/std/count for a raster band without stacking months."""
    sums = np.zeros(expected_shape, dtype="float64")
    sq_sums = np.zeros(expected_shape, dtype="float64")
    counts = np.zeros(expected_shape, dtype="uint16")
    for path in files:
        values = _read_raster_band_nan(path, band, expected_shape)
        finite = np.isfinite(values)
        sums[finite] += values[finite].astype("float64", copy=False)
        sq_sums[finite] += (values[finite].astype("float64", copy=False) ** 2)
        counts[finite] += 1
    mean = np.divide(
        sums,
        np.maximum(counts, 1),
        out=np.full(expected_shape, np.nan, dtype="float64"),
        where=counts > 0,
    )
    var = np.divide(
        sq_sums,
        np.maximum(counts, 1),
        out=np.full(expected_shape, np.nan, dtype="float64"),
        where=counts > 0,
    ) - mean * mean
    std = np.sqrt(np.maximum(var, 0.0))
    return mean.astype("float32"), std.astype("float32"), counts


def _temporal_mean_band_stream(files: list[Path], band: int, expected_shape: tuple[int, int]) -> np.ndarray:
    mean, _, _ = _temporal_mean_std_band_stream(files, band, expected_shape)
    return mean


def _temporal_mean_bands_stream(
    files: list[Path],
    bands: tuple[int, ...],
    expected_shape: tuple[int, int],
) -> dict[int, np.ndarray]:
    sums = {int(band): np.zeros(expected_shape, dtype="float64") for band in bands}
    counts = {int(band): np.zeros(expected_shape, dtype="uint16") for band in bands}
    for path in files:
        values = _read_raster_bands_nan(path, tuple(int(band) for band in bands), expected_shape)
        for index, band in enumerate(bands):
            finite = np.isfinite(values[index])
            sums[int(band)][finite] += values[index][finite]
            counts[int(band)][finite] += 1
    means: dict[int, np.ndarray] = {}
    for band in bands:
        means[int(band)] = np.divide(
            sums[int(band)],
            np.maximum(counts[int(band)], 1),
            out=np.full(expected_shape, np.nan, dtype="float64"),
            where=counts[int(band)] > 0,
        ).astype("float32")
    return means


def _path_year(path: Path) -> int | None:
    match = re.search(r"(?:^|_)((?:19|20)\d{2})(?:_|\.)", path.name)
    return int(match.group(1)) if match is not None else None


def _filter_years(paths: list[Path], years: tuple[int, ...] | None) -> list[Path]:
    if years is None:
        return sorted(paths)
    selected = set(int(year) for year in years)
    return sorted(path for path in paths if _path_year(path) in selected)


def _discover_filled_files(
    city: str,
    years: tuple[int, ...] | None = PRIOR_TRAIN_YEARS,
) -> list[Path]:
    directory = DATA_DIR / "ndvi_evi_filled" / city.upper()
    paths = [path for path in directory.glob("*.tif") if FILLED_PATTERN.match(path.name)]
    return _filter_years(paths, years)


def _discover_stats_files(
    city: str,
    years: tuple[int, ...] | None = PRIOR_TRAIN_YEARS,
) -> list[Path]:
    directory = DATA_DIR / "ndvi_evi" / city.upper()
    paths = [path for path in directory.glob("*.tif") if STATS_PATTERN.match(path.name)]
    return _filter_years(paths, years)


def _discover_gapmask_files(
    city: str,
    years: tuple[int, ...] | None = PRIOR_TRAIN_YEARS,
) -> list[Path]:
    directory = DATA_DIR / "ndvi_evi_gapmask" / city.upper()
    paths = [path for path in directory.glob("*.tif") if GAPMASK_PATTERN.match(path.name)]
    return _filter_years(paths, years)


def build_vegetation_observation_fraction(
    city: str,
    reference_profile: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return the fraction of months supported by genuine vegetation observations."""
    expected = (int(reference_profile["height"]), int(reference_profile["width"]))
    files = _discover_gapmask_files(city, PRIOR_TRAIN_YEARS)
    if not files:
        raise FileNotFoundError(
            f"No vegetation gapmask rasters found for {city}; reliability requires raw-observation QA."
        )
    original_count = np.zeros(expected, dtype="uint16")
    for path in files:
        # Gapmask bands: MASK_REASON, VALID_OBS_COUNT,
        # TEMPORAL_GAP_LENGTH, FILL_METHOD.
        qa = _read_raster_bands_nan(path, (1, 2, 4), expected)
        original = (
            np.isfinite(qa).all(axis=0)
            & (qa[1] > 0.0)
            & (np.rint(qa[0]) == 0.0)
            & (np.rint(qa[2]) == 0.0)
        )
        original_count[original] += 1
    fraction = original_count.astype("float32") / float(max(len(files), 1))
    diagnostics = {
        "training_years": list(PRIOR_TRAIN_YEARS),
        "training_month_count": int(len(files)),
        "mean_original_observation_fraction": float(fraction.mean()),
        "any_original_observation_ratio": float((fraction > 0.0).mean()),
        "fully_observed_ratio": float((fraction >= 1.0 - 1.0e-6).mean()),
    }
    return fraction.astype("float32"), diagnostics


def build_vegetation_gradient_prior(
    city: str,
    reference_profile: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build vegetation transition prior from NDVI/EVI means and variability."""
    expected = (int(reference_profile["height"]), int(reference_profile["width"]))
    cache_key = (city.upper(), expected[0], expected[1], tuple(PRIOR_TRAIN_YEARS))
    if cache_key in _VEGETATION_PRIOR_CACHE:
        prior, diagnostics = _VEGETATION_PRIOR_CACHE[cache_key]
        return prior.copy(), dict(diagnostics)
    filled_files = _discover_filled_files(city)
    if not filled_files:
        raise FileNotFoundError(f"No filled vegetation rasters found for {city}.")
    ndvi_sum = np.zeros(expected, dtype="float64")
    evi_sum = np.zeros(expected, dtype="float64")
    ndvi_count = np.zeros(expected, dtype="uint16")
    evi_count = np.zeros(expected, dtype="uint16")
    ndvi_sq_sum = np.zeros(expected, dtype="float64")
    evi_sq_sum = np.zeros(expected, dtype="float64")
    for path in filled_files:
        values = _read_raster_bands_nan(path, (3, 4), expected)
        ndvi = values[0]
        evi = values[1]
        ndvi_valid = np.isfinite(ndvi)
        evi_valid = np.isfinite(evi)
        ndvi_sum[ndvi_valid] += ndvi[ndvi_valid]
        evi_sum[evi_valid] += evi[evi_valid]
        ndvi_sq_sum[ndvi_valid] += ndvi[ndvi_valid].astype("float64") ** 2
        evi_sq_sum[evi_valid] += evi[evi_valid].astype("float64") ** 2
        ndvi_count[ndvi_valid] += 1
        evi_count[evi_valid] += 1
    ndvi_mean = np.divide(
        ndvi_sum,
        np.maximum(ndvi_count, 1),
        out=np.zeros(expected, dtype="float64"),
        where=ndvi_count > 0,
    ).astype("float32")
    evi_mean = np.divide(
        evi_sum,
        np.maximum(evi_count, 1),
        out=np.zeros(expected, dtype="float64"),
        where=evi_count > 0,
    ).astype("float32")
    ndvi_filled_std = np.sqrt(
        np.maximum(
            np.divide(ndvi_sq_sum, np.maximum(ndvi_count, 1), out=np.zeros_like(ndvi_sq_sum), where=ndvi_count > 0)
            - ndvi_mean.astype("float64") * ndvi_mean.astype("float64"),
            0.0,
        )
    ).astype("float32")
    evi_filled_std = np.sqrt(
        np.maximum(
            np.divide(evi_sq_sum, np.maximum(evi_count, 1), out=np.zeros_like(evi_sq_sum), where=evi_count > 0)
            - evi_mean.astype("float64") * evi_mean.astype("float64"),
            0.0,
        )
    ).astype("float32")

    stats_files = _discover_stats_files(city)
    ndvi_var: np.ndarray
    evi_var: np.ndarray
    if stats_files:
        ndvi_var_sum = np.zeros(expected, dtype="float64")
        evi_var_sum = np.zeros(expected, dtype="float64")
        ndvi_var_count = np.zeros(expected, dtype="uint16")
        evi_var_count = np.zeros(expected, dtype="uint16")
        for path in stats_files:
            values = _read_raster_bands_nan(path, (4, 8), expected)
            ndvi_stddev = values[0]
            evi_stddev = values[1]
            ndvi_valid = np.isfinite(ndvi_stddev)
            evi_valid = np.isfinite(evi_stddev)
            ndvi_var_sum[ndvi_valid] += ndvi_stddev[ndvi_valid]
            evi_var_sum[evi_valid] += evi_stddev[evi_valid]
            ndvi_var_count[ndvi_valid] += 1
            evi_var_count[evi_valid] += 1
        ndvi_var = np.divide(
            ndvi_var_sum,
            np.maximum(ndvi_var_count, 1),
            out=np.zeros(expected, dtype="float64"),
            where=ndvi_var_count > 0,
        ).astype("float32")
        evi_var = np.divide(
            evi_var_sum,
            np.maximum(evi_var_count, 1),
            out=np.zeros(expected, dtype="float64"),
            where=evi_var_count > 0,
        ).astype("float32")
    else:
        ndvi_var = np.sqrt(
            np.maximum(
                np.divide(ndvi_sq_sum, np.maximum(ndvi_count, 1), out=np.zeros_like(ndvi_sq_sum), where=ndvi_count > 0)
                - ndvi_mean.astype("float64") * ndvi_mean.astype("float64"),
                0.0,
            )
        ).astype("float32")
        evi_var = np.sqrt(
            np.maximum(
                np.divide(evi_sq_sum, np.maximum(evi_count, 1), out=np.zeros_like(evi_sq_sum), where=evi_count > 0)
                - evi_mean.astype("float64") * evi_mean.astype("float64"),
                0.0,
            )
        ).astype("float32")

    prior = (
        0.35 * normalize_map(spatial_gradient_magnitude_np(ndvi_mean))
        + 0.35 * normalize_map(spatial_gradient_magnitude_np(evi_mean))
        + 0.15 * normalize_map(spatial_gradient_magnitude_np(ndvi_var))
        + 0.15 * normalize_map(spatial_gradient_magnitude_np(evi_var))
    )
    prior = normalize_map(prior)
    _VEGETATION_STATE_CACHE[(city.upper(), expected[0], expected[1])] = {
        "ndvi_mean": ndvi_mean,
        "evi_mean": evi_mean,
        "ndvi_filled_std": ndvi_filled_std,
        "evi_filled_std": evi_filled_std,
    }
    diagnostics = _diagnostics(prior)
    diagnostics.update(
        {
            "training_years": list(PRIOR_TRAIN_YEARS),
            "training_month_count": len(filled_files),
        }
    )
    _VEGETATION_PRIOR_CACHE[cache_key] = (prior.copy(), dict(diagnostics))
    return prior, diagnostics


def _find_climate_files(
    city: str,
    variable: str,
    years: tuple[int, ...] | None = PRIOR_TRAIN_YEARS,
) -> list[Path]:
    directory = DATA_DIR / "terraclimate_cliped" / city.upper()
    patterns = (f"*{variable}*.nc", f"*{variable.upper()}*.nc")
    files: list[Path] = []
    for pattern in patterns:
        files.extend(directory.glob(pattern))
    return _filter_years(list(set(files)), years)


def _dataset_spatial_names(dataset: Any) -> tuple[str, str]:
    lon_candidates = ("lon", "longitude", "x")
    lat_candidates = ("lat", "latitude", "y")
    lon_name = next((name for name in lon_candidates if name in dataset.coords or name in dataset.dims), None)
    lat_name = next((name for name in lat_candidates if name in dataset.coords or name in dataset.dims), None)
    if lon_name is None or lat_name is None:
        raise ValueError(f"Could not identify climate lon/lat coordinates from {list(dataset.coords)} / {list(dataset.dims)}")
    return lon_name, lat_name


def _read_climate_months(
    city: str,
    variable: str,
    years: tuple[int, ...],
) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    if xr is None:
        raise ModuleNotFoundError("xarray is required to build climate priors.")
    files = _find_climate_files(city, variable, years=years)
    if not files:
        raise FileNotFoundError(f"No TerraClimate files found for variable {variable!r} in data/terraclimate_cliped/{city}")
    arrays: list[np.ndarray] = []
    periods: list[str] = []
    transform = None
    crs = None
    for path in files:
        with xr.open_dataset(path) as dataset:
            if variable not in dataset:
                candidates = [name for name in dataset.data_vars if name.lower() == variable.lower()]
                if not candidates:
                    continue
                data_array = dataset[candidates[0]]
            else:
                data_array = dataset[variable]
            lon_name, lat_name = _dataset_spatial_names(dataset)
            if "time" in data_array.dims:
                data_array = data_array.transpose("time", lat_name, lon_name)
            else:
                data_array = data_array.transpose(lat_name, lon_name)
            values = np.asarray(data_array.values, dtype="float32")
            if values.ndim == 2:
                values = values[None, ...]
            if values.ndim != 3:
                raise ValueError(f"Expected monthly climate [T,H,W] in {path}, got {values.shape}.")
            values[(values <= -1.0e20) | (values >= 1.0e20)] = np.nan
            lon = np.asarray(dataset[lon_name].values, dtype="float64")
            lat = np.asarray(dataset[lat_name].values, dtype="float64")
            if lat.size > 1 and lat[0] < lat[-1]:
                values = values[:, ::-1, :]
                lat = lat[::-1]
            if lon.size > 1 and lon[0] > lon[-1]:
                values = values[:, :, ::-1]
                lon = lon[::-1]
            arrays.append(values)
            if "time" in data_array.coords:
                for time_value in np.asarray(data_array["time"].values).reshape(-1):
                    token = str(np.datetime64(time_value))
                    periods.append(f"{int(token[:4]):04d}_{int(token[5:7]):02d}")
            else:
                year = _path_year(path)
                periods.extend(f"{int(year):04d}_{month:02d}" for month in range(1, values.shape[0] + 1))
            if transform is None:
                x_res = float(abs(lon[1] - lon[0])) if lon.size > 1 else 1.0
                y_res = float(abs(lat[1] - lat[0])) if lat.size > 1 else 1.0
                west = float(lon.min() - x_res / 2.0)
                north = float(lat.max() + y_res / 2.0)
                transform = rasterio.transform.from_origin(west, north, x_res, y_res)
            if crs is None:
                crs = dataset.attrs.get("crs") or "EPSG:4326"
    if not arrays:
        raise RuntimeError(f"Could not read variable {variable!r} from TerraClimate files for {city}.")
    stack = np.concatenate(arrays, axis=0).astype("float32", copy=False)
    if len(periods) != stack.shape[0]:
        raise ValueError(f"Climate period count {len(periods)} does not match stack {stack.shape[0]} for {variable}.")
    order = np.argsort(np.asarray(periods))
    stack = stack[order]
    periods = [periods[int(index)] for index in order]
    return stack, periods, {
        "transform": transform,
        "crs": crs or "EPSG:4326",
        "height": stack.shape[-2],
        "width": stack.shape[-1],
    }


def _native_climate_stack(
    city: str,
    years: tuple[int, ...] = PRIOR_TRAIN_YEARS,
) -> tuple[np.ndarray, list[str], dict[str, dict[str, float]], np.ndarray, dict[str, Any]]:
    cache_key = (city.upper(), tuple(int(year) for year in years))
    if cache_key in _CLIMATE_NATIVE_STACK_CACHE:
        return _CLIMATE_NATIVE_STACK_CACHE[cache_key]
    source_profile: dict[str, Any] | None = None
    periods: list[str] | None = None
    stacks: list[np.ndarray] = []
    stats: dict[str, dict[str, float]] = {}
    for variable in CLIMATE_FEATURE_ORDER:
        values, variable_periods, profile = _read_climate_months(city, variable, years)
        if source_profile is not None and values.shape[-2:] != (
            int(source_profile["height"]),
            int(source_profile["width"]),
        ):
            raise ValueError(f"Climate grid mismatch for {variable}: {values.shape[-2:]}.")
        if periods is not None and variable_periods != periods:
            raise ValueError(f"Climate periods for {variable} do not match the common monthly order.")
        finite_values = values[np.isfinite(values)].astype("float64", copy=False)
        if finite_values.size == 0:
            raise ValueError(f"Climate variable {variable} has no finite training-period values.")
        std = float(finite_values.std())
        stats[variable] = {
            "mean": float(finite_values.mean()),
            "std": std if std > 1.0e-6 else 1.0,
        }
        stacks.append(values)
        periods = variable_periods
        if source_profile is None:
            source_profile = profile
    if source_profile is None or periods is None:
        raise RuntimeError("No native climate stack was created.")
    climate = np.stack(stacks, axis=1).astype("float32", copy=False)
    finite_fraction = np.isfinite(climate).mean(axis=(0, 1))
    native_valid = finite_fraction >= 0.95
    if ndimage is not None and int(CLIMATE_NATIVE_EDGE_BUFFER_PIXELS) > 0:
        native_valid = ndimage.binary_erosion(
            native_valid,
            iterations=int(CLIMATE_NATIVE_EDGE_BUFFER_PIXELS),
            border_value=0,
        )
    result = (climate, periods, stats, native_valid.astype(bool), source_profile)
    _CLIMATE_NATIVE_STACK_CACHE[cache_key] = result
    return result


def _resample_to_reference_mask_aware(
    source: np.ndarray,
    source_profile: dict[str, Any],
    reference_profile: dict[str, Any],
    *,
    source_mask: np.ndarray | None = None,
    minimum_support: float = MASK_AWARE_MINIMUM_SUPPORT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bilinearly reproject a continuous raster without mixing nodata zeros.

    The numerator (value * valid) and fractional valid support are reprojected
    separately, then divided. A nearest-neighbour validity raster prevents
    fractional extrapolation beyond the source data domain.
    """
    _require_rasterio()
    source_values = np.asarray(source, dtype="float32")
    valid = np.isfinite(source_values)
    if source_mask is not None:
        source_mask_array = np.asarray(source_mask, dtype=bool)
        if source_mask_array.shape != source_values.shape:
            raise ValueError(
                f"source_mask must match source shape {source_values.shape}, "
                f"got {source_mask_array.shape}."
            )
        valid &= source_mask_array
    if not 0.0 < float(minimum_support) <= 1.0:
        raise ValueError("minimum_support must be in (0, 1].")

    destination_shape = (
        int(reference_profile["height"]),
        int(reference_profile["width"]),
    )
    numerator = np.zeros(destination_shape, dtype="float32")
    support = np.zeros(destination_shape, dtype="float32")
    reproject(
        source=np.where(valid, source_values, 0.0).astype("float32"),
        destination=numerator,
        src_transform=source_profile["transform"],
        src_crs=source_profile["crs"],
        dst_transform=reference_profile["transform"],
        dst_crs=reference_profile["crs"],
        resampling=Resampling.bilinear,
        src_nodata=None,
        dst_nodata=0.0,
    )
    reproject(
        source=valid.astype("float32"),
        destination=support,
        src_transform=source_profile["transform"],
        src_crs=source_profile["crs"],
        dst_transform=reference_profile["transform"],
        dst_crs=reference_profile["crs"],
        resampling=Resampling.bilinear,
        src_nodata=None,
        dst_nodata=0.0,
    )
    nearest_valid = _resample_mask_to_reference(valid, source_profile, reference_profile)
    reference_valid = nearest_valid & (support >= float(minimum_support))
    output = np.divide(
        numerator,
        np.maximum(support, 1.0e-6),
        out=np.zeros_like(numerator, dtype="float32"),
        where=reference_valid,
    )
    output = np.nan_to_num(output, nan=0.0, posinf=0.0, neginf=0.0).astype("float32")
    output[~reference_valid] = 0.0
    return output, np.clip(support, 0.0, 1.0).astype("float32"), reference_valid


def _resample_mask_to_reference(
    source_mask: np.ndarray,
    source_profile: dict[str, Any],
    reference_profile: dict[str, Any],
) -> np.ndarray:
    output = np.zeros((int(reference_profile["height"]), int(reference_profile["width"])), dtype="uint8")
    reproject(
        source=np.asarray(source_mask, dtype="uint8"),
        destination=output,
        src_transform=source_profile["transform"],
        src_crs=source_profile["crs"],
        dst_transform=reference_profile["transform"],
        dst_crs=reference_profile["crs"],
        resampling=Resampling.nearest,
        src_nodata=0,
        dst_nodata=0,
    )
    return output > 0


def build_climate_gradient_prior(
    city: str,
    reference_profile: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Build hydrothermal climate transition prior from native climate-grid gradients."""
    climate, periods, stats, native_valid, source_profile = _native_climate_stack(city)
    prior_native, components = hydrothermal_transition_target_np(
        climate=climate,
        variable_stats=stats,
        valid_mask=native_valid,
        local_kernel_size=5,
    )
    resampled_prior, reprojection_support, reference_valid = (
        _resample_to_reference_mask_aware(
            prior_native,
            source_profile,
            reference_profile,
            source_mask=native_valid,
        )
    )
    prior = robust_normalize_np(
        resampled_prior,
        reference_valid,
    )
    diagnostics = _diagnostics(prior)
    diagnostics.update(
        {
            "method": "shared_hydrothermal_transition_target",
            "training_years": list(PRIOR_TRAIN_YEARS),
            "training_month_count": len(periods),
            "native_valid_ratio_after_edge_buffer": float(native_valid.mean()),
            "reference_valid_ratio_after_edge_buffer": float(reference_valid.mean()),
            "native_edge_buffer_pixels": int(CLIMATE_NATIVE_EDGE_BUFFER_PIXELS),
            "reprojection_method": "mask_aware_normalized_bilinear",
            "reprojection_minimum_support": float(MASK_AWARE_MINIMUM_SUPPORT),
            "reprojection_support_mean_on_valid": float(
                reprojection_support[reference_valid].mean()
            )
            if np.any(reference_valid)
            else 0.0,
            "robust_normalization_percentiles": [2.0, 98.0],
            "native_prior_mean": float(prior_native.mean()),
            "native_prior_max": float(prior_native.max()),
            "source_pixel_width": float(abs(source_profile["transform"].a)),
            "source_pixel_height": float(abs(source_profile["transform"].e)),
            "component_means": {name: float(values[native_valid].mean()) for name, values in components.items()},
        }
    )
    return prior, reference_valid.astype(bool), diagnostics


def build_veg_climate_coupling_prior(
    city: str,
    reference_profile: dict[str, Any],
    climate: np.ndarray,
    periods: list[str],
    climate_stats: dict[str, dict[str, float]],
    native_valid_mask: np.ndarray,
    source_profile: dict[str, Any],
    lag_gradient_weight: float = DEFAULT_LAG_GRADIENT_WEIGHT,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Build lagged vegetation-response regime transitions on the native climate grid."""
    if float(lag_gradient_weight) < 0.0:
        raise ValueError("lag_gradient_weight must be non-negative.")
    cache_key = (
        city.upper(),
        int(reference_profile["height"]),
        int(reference_profile["width"]),
        tuple(PRIOR_TRAIN_YEARS),
        float(lag_gradient_weight),
    )
    if cache_key in _COUPLING_PRIOR_CACHE:
        prior, reliability, diagnostics = _COUPLING_PRIOR_CACHE[cache_key]
        return prior.copy(), reliability.copy(), dict(diagnostics)
    filled_files = _discover_filled_files(city, years=PRIOR_TRAIN_YEARS)
    by_period = {
        f"{match.group(1)}_{match.group(2)}": path
        for path in filled_files
        if (match := re.search(r"((?:19|20)\d{2})_(\d{2})", path.name)) is not None
    }
    missing = [period for period in periods if period not in by_period]
    if missing:
        raise FileNotFoundError(f"Missing vegetation months required for lagged coupling: {missing[:6]}.")
    native_shape = (int(source_profile["height"]), int(source_profile["width"]))
    ndvi_months: list[np.ndarray] = []
    evi_months: list[np.ndarray] = []
    for period in periods:
        path = by_period[period]
        with rasterio.open(path) as dataset:
            values = dataset.read((3, 4)).astype("float32")
            nodata = dataset.nodata
            source_transform = dataset.transform
            source_crs = dataset.crs
        for band_values, target in zip(values, (ndvi_months, evi_months)):
            if nodata is not None:
                band_values[band_values == nodata] = np.nan
            destination = np.full(native_shape, np.nan, dtype="float32")
            reproject(
                source=band_values,
                destination=destination,
                src_transform=source_transform,
                src_crs=source_crs,
                dst_transform=source_profile["transform"],
                dst_crs=source_profile["crs"],
                resampling=Resampling.average,
                src_nodata=nodata,
                dst_nodata=np.nan,
            )
            target.append(destination)
    states = hydrothermal_states_np(climate, climate_stats)
    response_native, response = lagged_response_transition_np(
        ndvi=np.stack(ndvi_months, axis=0),
        evi=np.stack(evi_months, axis=0),
        water_stress=states["water_stress"],
        periods=periods,
        valid_mask=native_valid_mask,
        lags=(0, 1, 2, 3),
        min_samples=24,
        sensitivity_gradient_weight=0.70,
        sensitivity_heterogeneity_weight=0.30,
        lag_gradient_weight=float(lag_gradient_weight),
    )
    response_resampled, reprojection_support, reference_valid = (
        _resample_to_reference_mask_aware(
            response_native,
            source_profile,
            reference_profile,
            source_mask=response["valid"],
        )
    )
    coupling = robust_normalize_np(
        response_resampled,
        reference_valid,
    )
    reliability_resampled, _, reliability_valid = _resample_to_reference_mask_aware(
        response["reliability"],
        source_profile,
        reference_profile,
        source_mask=response["valid"],
    )
    reference_valid &= reliability_valid
    coupling[~reference_valid] = 0.0
    lag_reliability = np.clip(
        reliability_resampled,
        0.0,
        1.0,
    ).astype("float32")
    lag_reliability[~reference_valid] = 0.0
    values = coupling[reference_valid]
    lag_values = response["selected_lag"][response["valid"]]
    diagnostics: dict[str, Any] = {
        "coupling_type": "lagged_deseasonalized_response_regime_transition",
        "coupling_evidence_formula": (
            "robust_norm(normalized_weighted_sum("
            "sensitivity_gradient,sensitivity_heterogeneity,lag_gradient))"
        ),
        "coupling_component_weights": {
            "sensitivity_gradient": 0.70 / (1.0 + float(lag_gradient_weight)),
            "sensitivity_heterogeneity": 0.30 / (1.0 + float(lag_gradient_weight)),
            "lag_gradient": float(lag_gradient_weight) / (1.0 + float(lag_gradient_weight)),
        },
        "discrete_selected_lag_gradient_enabled": bool(float(lag_gradient_weight) > 0.0),
        "coupling_evidence_reliability_separated": True,
        "lag_reliability_formula": (
            "(observation_support*index_agreement*correlation_support"
            "*sign_stability)^(1/4)"
        ),
        "lag_reliability_usage": (
            "best_lag_selection_and_single_probability_consensus_source_quality"
        ),
        "training_years": list(PRIOR_TRAIN_YEARS),
        "lags_months": [0, 1, 2, 3],
        "reprojection_method": "mask_aware_normalized_bilinear",
        "reprojection_minimum_support": float(MASK_AWARE_MINIMUM_SUPPORT),
        "reprojection_support_mean_on_valid": float(
            reprojection_support[reference_valid].mean()
        )
        if np.any(reference_valid)
        else 0.0,
        "coupling_strength_mean": float(values.mean()) if values.size else 0.0,
        "coupling_strength_max": float(values.max()) if values.size else 0.0,
        "response_reliability_mean": float(response["reliability"][response["valid"]].mean())
        if np.any(response["valid"])
        else 0.0,
        "response_reliability_component_means": {
            name: float(response[name][response["valid"]].mean())
            if np.any(response["valid"])
            else 0.0
            for name in (
                "observation_support",
                "index_agreement",
                "correlation_support",
                "sign_stability",
            )
        },
        "selected_lag_mean_months": float(lag_values.mean()) if lag_values.size else 0.0,
        "selected_lag_distribution": {
            str(lag): float((lag_values == float(lag)).mean()) if lag_values.size else 0.0
            for lag in (0, 1, 2, 3)
        },
    }
    coupling = coupling.astype("float32")
    _COUPLING_PRIOR_CACHE[cache_key] = (
        coupling.copy(),
        lag_reliability.copy(),
        dict(diagnostics),
    )
    return coupling, lag_reliability, diagnostics


def _distance_transform(binary: np.ndarray) -> np.ndarray:
    if ndimage is not None:
        return ndimage.distance_transform_edt(~np.asarray(binary, dtype=bool)).astype("float32")
    # Fallback chamfer distance for environments without scipy.
    mask = np.asarray(binary, dtype=bool)
    inf = np.float32(mask.size + 1)
    dist = np.where(mask, 0.0, inf).astype("float32")
    for r in range(dist.shape[0]):
        for c in range(dist.shape[1]):
            if r:
                dist[r, c] = min(dist[r, c], dist[r - 1, c] + 1.0)
            if c:
                dist[r, c] = min(dist[r, c], dist[r, c - 1] + 1.0)
    for r in range(dist.shape[0] - 1, -1, -1):
        for c in range(dist.shape[1] - 1, -1, -1):
            if r + 1 < dist.shape[0]:
                dist[r, c] = min(dist[r, c], dist[r + 1, c] + 1.0)
            if c + 1 < dist.shape[1]:
                dist[r, c] = min(dist[r, c], dist[r, c + 1] + 1.0)
    return dist


def _aoi_mask_from_reference(city: str, reference_profile: dict[str, Any]) -> np.ndarray:
    """Rasterize project AOI to the reference grid."""
    _require_rasterio()
    _require_geopandas()
    city = city.upper()
    boundary_path = DATA_DIR / "boundary" / f"{city}_City.geojson"
    height = int(reference_profile["height"])
    width = int(reference_profile["width"])
    if not boundary_path.exists():
        _log(f"Warning: AOI boundary not found at {boundary_path}; using full reference grid as valid AOI.")
        return np.ones((height, width), dtype=bool)
    gdf = gpd.read_file(boundary_path)
    if gdf.empty:
        _log(f"Warning: AOI boundary is empty at {boundary_path}; using full reference grid as valid AOI.")
        return np.ones((height, width), dtype=bool)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    if gdf.crs != reference_profile["crs"]:
        gdf = gdf.to_crs(reference_profile["crs"])
    mask = rasterize(
        [(geom, 1) for geom in gdf.geometry if geom is not None and not geom.is_empty],
        out_shape=(height, width),
        transform=reference_profile["transform"],
        fill=0,
        dtype="uint8",
    )
    return mask.astype(bool)


def _remove_small_binary_components(binary: np.ndarray, min_pixels: int = 9) -> np.ndarray:
    mask = np.asarray(binary, dtype=bool)
    if not np.any(mask):
        return mask
    if ndimage is None:
        return mask
    labels, count = ndimage.label(mask, structure=ndimage.generate_binary_structure(2, 2))
    sizes = np.bincount(labels.ravel())
    keep = sizes >= int(min_pixels)
    keep[0] = False
    return keep[labels]


def _quality_weighted_pairwise_conflict(
    source_evidence: np.ndarray,
    base_weights: np.ndarray,
    source_quality: np.ndarray,
) -> np.ndarray:
    """Measure disagreement while suppressing unsupported source pairs.

    Pair disagreements are weighted by both configured source importance and
    pairwise observation quality. The denominator remains the configured
    active-pair mass so a very low-quality outlier cannot create high conflict;
    missing support is represented separately by coverage.
    """
    evidence = np.asarray(source_evidence, dtype="float32")
    quality = np.asarray(source_quality, dtype="float32")
    weights = np.asarray(base_weights, dtype="float32").reshape(-1)
    if evidence.ndim != 3 or quality.shape != evidence.shape:
        raise ValueError(
            "source_evidence and source_quality must share shape (sources, height, width)."
        )
    if weights.shape[0] != evidence.shape[0]:
        raise ValueError("base_weights must contain one value per evidence source.")
    active_indices = np.flatnonzero(weights > 1.0e-12)
    conflict = np.zeros(evidence.shape[1:], dtype="float32")
    if active_indices.size < 2:
        return conflict

    configured_pair_mass = 0.0
    for position, left in enumerate(active_indices[:-1]):
        for right in active_indices[position + 1 :]:
            pair_mass = float(weights[left] * weights[right])
            configured_pair_mass += pair_mass
            pair_quality = np.clip(quality[left] * quality[right], 0.0, 1.0)
            conflict += (
                pair_mass
                * pair_quality
                * np.abs(evidence[left] - evidence[right])
            ).astype("float32")
    return np.clip(
        conflict / max(configured_pair_mass, 1.0e-12),
        0.0,
        1.0,
    ).astype("float32")


def combine_gradient_ecotone_prior(
    vegetation_gradient_prior: np.ndarray,
    climate_gradient_prior: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    coupling_strength: np.ndarray | None = None,
    vegetation_observation_fraction: np.ndarray | None = None,
    climate_observation_fraction: np.ndarray | None = None,
    lag_reliability: np.ndarray | None = None,
    vegetation_gradient_weight: float = 0.30,
    climate_gradient_weight: float = 0.30,
    coupling_weight: float = 0.25,
    use_conflict_reliability: bool = True,
    use_observation_reliability: bool = True,
    conflict_strength: float = DEFAULT_CONFLICT_STRENGTH,
    min_consensus_reliability: float = 0.35,
    strict_core_probability: float = 2.0 / 3.0,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[str, Any],
]:
    """Build a conflict-aware probability consensus from process evidence.

    The continuous probability is never forced to a regional top-k prevalence
    and is not modified by morphology or belt dilation. Observation support
    and evidence disagreement form a continuous reliability map. Only pixels
    without valid observations are hard-masked; conflict is handled by soft
    abstention through reliability-weighted training losses.
    """
    vegetation = np.clip(
        np.nan_to_num(np.asarray(vegetation_gradient_prior, dtype="float32"), nan=0.0),
        0.0,
        1.0,
    )
    climate = np.clip(
        np.nan_to_num(np.asarray(climate_gradient_prior, dtype="float32"), nan=0.0),
        0.0,
        1.0,
    )
    coupling = (
        np.zeros_like(vegetation, dtype="float32")
        if coupling_strength is None
        else np.clip(
            np.nan_to_num(np.asarray(coupling_strength, dtype="float32"), nan=0.0),
            0.0,
            1.0,
        )
    )

    valid = np.ones(vegetation.shape, dtype=bool)
    if valid_mask is not None:
        valid &= np.asarray(valid_mask, dtype=bool)
    ones = np.ones_like(vegetation, dtype="float32")
    q_obs = ones if vegetation_observation_fraction is None else np.asarray(
        vegetation_observation_fraction,
        dtype="float32",
    )
    q_clim = ones if climate_observation_fraction is None else np.asarray(
        climate_observation_fraction,
        dtype="float32",
    )
    q_lag = ones if lag_reliability is None else np.asarray(lag_reliability, dtype="float32")
    for name, value in {
        "vegetation_observation_fraction": q_obs,
        "climate_observation_fraction": q_clim,
        "lag_reliability": q_lag,
    }.items():
        if value.shape != vegetation.shape:
            raise ValueError(f"{name} must match evidence shape {vegetation.shape}, got {value.shape}.")
    q_obs = np.clip(np.nan_to_num(q_obs, nan=0.0), 0.0, 1.0)
    q_clim = np.clip(np.nan_to_num(q_clim, nan=0.0), 0.0, 1.0)
    q_lag = np.clip(np.nan_to_num(q_lag, nan=0.0), 0.0, 1.0)

    source_evidence = np.stack((vegetation, climate, coupling), axis=0)
    base_weights = np.asarray(
        (vegetation_gradient_weight, climate_gradient_weight, coupling_weight),
        dtype="float32",
    ).reshape(3, 1, 1)
    if np.any(base_weights < 0.0) or float(base_weights.sum()) <= 0.0:
        raise ValueError("Process evidence weights must be non-negative and contain positive mass.")
    if float(conflict_strength) < 0.0:
        raise ValueError("conflict_strength must be non-negative.")
    source_quality = np.stack(
        (
            q_obs,
            q_clim,
            np.sqrt((q_obs * q_clim).clip(0.0, 1.0)) * q_lag,
        ),
        axis=0,
    ).astype("float32")
    effective_weights = base_weights * source_quality
    denominator = effective_weights.sum(axis=0)
    soft = (
        (effective_weights * source_evidence).sum(axis=0)
        / np.maximum(denominator, 1.0e-6)
    ).astype("float32")
    soft[~valid] = 0.0

    active = (base_weights[:, 0, 0] > 1.0e-12)
    conflict = _quality_weighted_pairwise_conflict(
        source_evidence,
        base_weights[:, 0, 0],
        source_quality,
    )
    active_weight_sum = float(base_weights[active].sum())
    observed_coverage = np.clip(
        denominator / max(active_weight_sum, 1.0e-6),
        0.0,
        1.0,
    )
    coverage = (
        observed_coverage
        if bool(use_observation_reliability)
        else np.ones_like(observed_coverage, dtype="float32")
    )
    reliability = coverage.astype("float32")
    if bool(use_conflict_reliability):
        reliability = reliability * np.exp(-float(conflict_strength) * conflict)
    reliability = np.clip(reliability, 0.0, 1.0).astype("float32")
    reliability[~valid] = 0.0
    conflict = conflict.astype("float32")
    conflict[~valid] = 1.0

    observation_mask = valid & (denominator > 1.0e-6)
    confident_consensus = observation_mask & (
        reliability >= float(min_consensus_reliability)
    )
    # Keep all observed pixels in the supervision domain. Reliability is the
    # continuous abstention weight, so conflicting evidence no longer creates
    # hard spatial holes in the target mask.
    mask = observation_mask
    vegetation_gate = valid & (vegetation >= 0.5)
    climate_gate = valid & (climate >= 0.5)
    coupling_gate = valid & (coupling >= 0.5)
    ridge = confident_consensus & (soft >= float(strict_core_probability))
    core_belt = (soft * mask.astype("float32")).astype("float32")
    valid_soft = soft[valid]
    valid_reliability = reliability[valid]
    high_confidence_ratio = float((valid_soft > 0.5).mean()) if valid_soft.size else 0.0

    def _corr(a: np.ndarray, b: np.ndarray, domain: np.ndarray) -> float:
        a_flat = np.asarray(a, dtype="float32").ravel()
        b_flat = np.asarray(b, dtype="float32").ravel()
        domain_flat = np.asarray(domain, dtype=bool).ravel()
        ok = domain_flat & np.isfinite(a_flat) & np.isfinite(b_flat)
        if not np.any(ok):
            return 0.0
        a_ok = a_flat[ok]
        b_ok = b_flat[ok]
        if float(a_ok.std()) < 1.0e-6 or float(b_ok.std()) < 1.0e-6:
            return 0.0
        return float(np.corrcoef(a_ok, b_ok)[0, 1])

    weight_share = effective_weights / np.maximum(denominator[None, ...], 1.0e-6)
    evidence_contribution = weight_share * source_evidence
    source_names = ("vegetation", "climate", "coupling")
    mean_effective_weight_share = {
        name: float(weight_share[index][valid].mean()) if np.any(valid) else 0.0
        for index, name in enumerate(source_names)
    }
    mean_probability_contribution = {
        name: float(evidence_contribution[index][valid].mean()) if np.any(valid) else 0.0
        for index, name in enumerate(source_names)
    }
    correlation_climate = _corr(soft, climate, valid)
    diagnostics = {
        "method": "conflict_aware_probabilistic_process_consensus",
        "evidence_calibration": "shared_process_valid_domain_p02_p98_robust_affine",
        "coupling_type": "lagged_deseasonalized_response_regime_transition",
        "fusion_rule": "reliability_weighted_probability_consensus",
        "probability_mean_formula": "sum(base_weight*source_quality*evidence)/sum(base_weight*source_quality)",
        "coupling_source_quality_formula": "sqrt(q_vegetation*q_climate)*q_lag",
        "source_quality_fusion_shared_across_l4_l5_l6": True,
        "coupling_reliability_applied_to_evidence_amplitude": False,
        "conflict_formula": (
            "sum_{i<j}(w_i*w_j*q_i*q_j*abs(e_i-e_j))"
            "/sum_{i<j}(w_i*w_j)"
        ),
        "reliability_formula": (
            f"coverage*exp(-{float(conflict_strength):g}*conflict)"
            if bool(use_conflict_reliability) and bool(use_observation_reliability)
            else (
                f"exp(-{float(conflict_strength):g}*conflict)"
                if bool(use_conflict_reliability)
                else ("coverage" if bool(use_observation_reliability) else "1")
            )
        ),
        "conflict_strength": float(conflict_strength),
        "use_conflict_reliability": bool(use_conflict_reliability),
        "use_observation_reliability": bool(use_observation_reliability),
        "observation_reliability_scope": (
            "reliability_coverage_only;probability_fusion_always_quality_adaptive"
        ),
        "min_consensus_reliability": float(min_consensus_reliability),
        "strict_core_probability": float(strict_core_probability),
        "vegetation_threshold": 0.5,
        "climate_threshold": 0.5,
        "coupling_threshold": 0.5,
        "vegetation_gate_ratio": float(vegetation_gate[valid].mean()) if np.any(valid) else 0.0,
        "climate_gate_ratio": float(climate_gate[valid].mean()) if np.any(valid) else 0.0,
        "coupling_gate_ratio": float(coupling_gate[valid].mean()) if np.any(valid) else 0.0,
        "process_gate_ratio": float(mask[valid].mean()) if np.any(valid) else 0.0,
        "ridge_ratio": float(ridge[valid].mean()) if np.any(valid) else 0.0,
        "regional_prevalence_forcing": False,
        "morphological_label_rewriting": False,
        "belt_expansion": False,
        "high_confidence_label_ratio": high_confidence_ratio,
        "medium_confidence_label_ratio": float((valid_soft > 0.25).mean()) if valid_soft.size else 0.0,
        "final_label_mean": float(valid_soft.mean()) if valid_soft.size else 0.0,
        "final_label_mean_domain": "process_valid_pixels_only",
        "final_label_mean_all_grid": float(soft.mean()),
        "ecotone_soft_label_min": float(valid_soft.min()) if valid_soft.size else 0.0,
        "ecotone_soft_label_mean": float(valid_soft.mean()) if valid_soft.size else 0.0,
        "ecotone_soft_label_max": float(valid_soft.max()) if valid_soft.size else 0.0,
        "soft_ratio_ge_0_3": float((valid_soft >= 0.3).mean()) if valid_soft.size else 0.0,
        "soft_ratio_ge_0_5": float((valid_soft >= 0.5).mean()) if valid_soft.size else 0.0,
        "soft_ratio_ge_2_over_3": float(
            (valid_soft >= float(strict_core_probability)).mean()
        )
        if valid_soft.size
        else 0.0,
        "ecotone_mask_valid_ratio": float(mask.mean()),
        "supervision_mask_source": "process_observation_validity_only",
        "abstention_mode": "continuous_reliability_weighting",
        "consensus_reliability_mean": float(reliability[valid].mean()) if np.any(valid) else 0.0,
        "consensus_conflict_mean": float(conflict[valid].mean()) if np.any(valid) else 0.0,
        "correlation_final_with_reliability": _corr(soft, reliability, valid),
        "correlation_final_with_conflict": _corr(soft, conflict, valid),
        "reliability_weighted_target_mean": float(
            np.sum(valid_soft * valid_reliability)
            / max(float(valid_reliability.sum()), 1.0e-6)
        )
        if valid_soft.size
        else 0.0,
        "positive_mass_retention": float(
            np.sum(valid_soft * valid_reliability)
            / max(float(valid_soft.sum()), 1.0e-6)
        )
        if valid_soft.size
        else 0.0,
        "negative_mass_retention": float(
            np.sum((1.0 - valid_soft) * valid_reliability)
            / max(float((1.0 - valid_soft).sum()), 1.0e-6)
        )
        if valid_soft.size
        else 0.0,
        "high_probability_reliable_ratio": float(
            (
                valid_reliability[
                    valid_soft >= float(strict_core_probability)
                ]
                >= float(min_consensus_reliability)
            ).mean()
        )
        if np.any(valid_soft >= float(strict_core_probability))
        else 0.0,
        "consensus_abstain_ratio": float(
            (observation_mask & ~confident_consensus).sum()
            / max(observation_mask.sum(), 1)
        ),
        "consensus_abstain_ratio_role": (
            "diagnostic_fraction_below_reliability_threshold_not_hard_masked"
        ),
        "soft_abstention_mean": float(
            (1.0 - reliability[observation_mask]).mean()
        )
        if np.any(observation_mask)
        else 0.0,
        "hard_invalid_ratio": float((~observation_mask).mean()),
        "confident_consensus_ratio": float(
            confident_consensus.sum() / max(observation_mask.sum(), 1)
        ),
        "correlation_domain": "process_valid_pixels_only",
        "correlation_final_with_veg_gradient": _corr(soft, vegetation, valid),
        "correlation_final_with_climate_gradient": correlation_climate,
        "correlation_final_with_coupling": _corr(soft, coupling, valid),
        "mean_effective_weight_share": mean_effective_weight_share,
        "mean_probability_contribution": mean_probability_contribution,
        "contribution_weight_vegetation": float(vegetation_gradient_weight),
        "contribution_weight_climate": float(climate_gradient_weight),
        "contribution_weight_coupling": float(coupling_weight),
    }
    return (
        soft.astype("float32"),
        mask.astype("uint8"),
        reliability.astype("float32"),
        conflict.astype("float32"),
        ridge.astype("uint8"),
        core_belt.astype("float32"),
        vegetation_gate.astype("uint8"),
        climate_gate.astype("uint8"),
        diagnostics,
    )


def save_prior_geotiff(
    output_path: str | Path,
    array: np.ndarray,
    reference_profile: dict[str, Any],
    dtype: str,
    nodata: float | int,
    description: str | None = None,
) -> None:
    """Save one prior or mask as a georeferenced single-band GeoTIFF."""
    _require_rasterio()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    profile = reference_profile.copy()
    profile.update(
        {
            "driver": "GTiff",
            "count": 1,
            "dtype": dtype,
            "nodata": nodata,
            "compress": "deflate",
            "tiled": True,
            "blockxsize": 256,
            "blockysize": 256,
        }
    )
    data = np.asarray(array, dtype=dtype)
    with rasterio.open(output_path, "w", **profile) as dataset:
        dataset.write(data, 1)
        dataset.update_tags(
            created_at=created_at(),
            artifact_role=description or "ecotone_prior_raster",
        )
        if description:
            dataset.set_band_description(1, description)


def normalize_prior_variant(variant: str | None) -> str:
    """Return a stable uppercase prior variant token."""
    if variant is None:
        return "L4"
    token = str(variant).strip().upper()
    if token in {"", "DEFAULT", "FULL", "BASE"}:
        return "L4"
    return token


def prior_variant_suffix(variant: str | None) -> str:
    """Return the canonical L4 filename suffix (empty by design)."""
    token = normalize_prior_variant(variant)
    if token == "L4":
        return ""
    raise ValueError(f"Only canonical prior L4 is supported, got {token!r}.")


# Private compatibility aliases for earlier project code and cached notebooks.
_normalize_prior_variant = normalize_prior_variant
_variant_suffix = prior_variant_suffix


def _variant_weights(
    variant: str | None,
) -> dict[str, float]:
    """Resolve the three canonical L4 process-evidence weights."""
    token = normalize_prior_variant(variant)
    if token not in ECOTONE_PRIOR_VARIANT_WEIGHTS:
        if token == "L0":
            raise ValueError(
                "L0 is an LC-only diagnostic. Use "
                "diagnostics.landcover.prior.build_landcover_diagnostic_prior_for_city "
                "or run.py --stage build-landcover-diagnostic-prior."
            )
        raise ValueError(
            f"Unknown ecotone prior variant {token!r}; expected one of "
            f"{sorted(ECOTONE_PRIOR_VARIANT_WEIGHTS)}."
        )
    return dict(ECOTONE_PRIOR_VARIANT_WEIGHTS[token])


def _variant_consensus_options(variant: str | None) -> dict[str, bool]:
    """Return the complete reliability consensus for canonical L4."""
    token = normalize_prior_variant(variant)
    if token != "L4":
        raise ValueError(f"Only canonical prior L4 is supported, got {token!r}.")
    return {
        "use_conflict_reliability": True,
        "use_observation_reliability": True,
    }


def build_weak_label_reliability(
    *,
    valid_mask: np.ndarray,
    vegetation_observation_fraction: np.ndarray,
    climate_observation_fraction: np.ndarray,
    vegetation_evidence: np.ndarray,
    climate_evidence: np.ndarray,
    coupling_evidence: np.ndarray,
    lag_reliability: np.ndarray,
    evidence_weights: dict[str, float],
    conflict_strength: float = DEFAULT_CONFLICT_STRENGTH,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build a variant-faithful conflict-aware reliability diagnostic.

    Agreement is computed only across evidence sources with nonzero weights.
    """
    valid = np.asarray(valid_mask, dtype=bool)
    arrays = {
        "q_obs": np.asarray(vegetation_observation_fraction, dtype="float32"),
        "q_clim": np.asarray(climate_observation_fraction, dtype="float32"),
        "vegetation": np.asarray(vegetation_evidence, dtype="float32"),
        "climate": np.asarray(climate_evidence, dtype="float32"),
        "coupling": np.asarray(coupling_evidence, dtype="float32"),
        "q_lag": np.asarray(lag_reliability, dtype="float32"),
    }
    expected = valid.shape
    mismatched = {name: value.shape for name, value in arrays.items() if value.shape != expected}
    if mismatched:
        raise ValueError(f"Reliability inputs must share shape {expected}; got {mismatched}.")

    q_obs = np.clip(np.nan_to_num(arrays["q_obs"], nan=0.0), 0.0, 1.0)
    q_clim = np.clip(np.nan_to_num(arrays["q_clim"], nan=0.0), 0.0, 1.0)
    process_evidence = {
        "vegetation": np.clip(np.nan_to_num(arrays["vegetation"], nan=0.0), 0.0, 1.0),
        "climate": np.clip(np.nan_to_num(arrays["climate"], nan=0.0), 0.0, 1.0),
        "coupling": np.clip(np.nan_to_num(arrays["coupling"], nan=0.0), 0.0, 1.0),
    }
    weight_keys = {
        "vegetation": "vegetation_gradient_weight",
        "climate": "climate_gradient_weight",
        "coupling": "coupling_weight",
    }
    active_names = [
        name
        for name, weight_key in weight_keys.items()
        if abs(float(evidence_weights.get(weight_key, 0.0))) > 1.0e-12
    ]
    coupling_enabled = "coupling" in active_names
    q_lag = (
        np.clip(np.nan_to_num(arrays["q_lag"], nan=0.0), 0.0, 1.0)
        if coupling_enabled
        else np.zeros(expected, dtype="float32")
    )
    if float(conflict_strength) < 0.0:
        raise ValueError("conflict_strength must be non-negative.")
    source_names = ("vegetation", "climate", "coupling")
    source_evidence = np.stack(
        [process_evidence[name] for name in source_names],
        axis=0,
    )
    base_weights = np.asarray(
        [
            float(evidence_weights.get(weight_keys[name], 0.0))
            for name in source_names
        ],
        dtype="float32",
    )
    if np.any(base_weights < 0.0):
        raise ValueError("Evidence weights must be non-negative.")
    source_quality = np.stack(
        (
            q_obs,
            q_clim,
            np.sqrt((q_obs * q_clim).clip(0.0, 1.0)) * q_lag,
        ),
        axis=0,
    ).astype("float32")
    active_weight_sum = float(base_weights.sum())
    if active_weight_sum > 1.0e-12:
        coverage = (
            (base_weights.reshape(-1, 1, 1) * source_quality).sum(axis=0)
            / active_weight_sum
        )
        conflict = _quality_weighted_pairwise_conflict(
            source_evidence,
            base_weights,
            source_quality,
        )
        q_agree = 1.0 - conflict
    else:
        coverage = np.zeros(expected, dtype="float32")
        conflict = np.ones(expected, dtype="float32")
        q_agree = np.zeros(expected, dtype="float32")
    q_agree = np.clip(q_agree, 0.0, 1.0).astype("float32", copy=False)
    reliability = (
        valid.astype("float32")
        * coverage
        * np.exp(-float(conflict_strength) * conflict)
    ).astype("float32")
    reliability = np.clip(
        np.nan_to_num(reliability, nan=0.0, posinf=1.0, neginf=0.0),
        0.0,
        1.0,
    ).astype("float32", copy=False)
    diagnostics = {
        "formula": (
            "valid*weighted_source_coverage"
            f"*exp(-{float(conflict_strength):g}*conflict)"
        ),
        "conflict_strength": float(conflict_strength),
        "active_agreement_evidence": active_names,
        "q_agree_definition": (
            "1-quality_weighted_pairwise_absolute_disagreement"
            if len(active_names) >= 2
            else "1_for_single_active_source;0_without_process_evidence"
        ),
        "q_lag_enabled": bool(coupling_enabled),
        "component_maps": {
            "q_obs": q_obs,
            "q_clim": q_clim,
            "q_agree": q_agree,
            "q_lag": q_lag,
            "conflict": conflict,
            "coverage": coverage,
        },
    }
    return reliability, diagnostics


def _output_paths(city: str, variant: str | None = None) -> dict[str, Path]:
    city = city.upper()
    root = DATA_DIR / "ecotone_prior" / city
    token = normalize_prior_variant(variant)
    if token not in ECOTONE_PRIOR_VARIANT_WEIGHTS:
        raise ValueError(
            f"Process-prior outputs support only canonical L4, got {token!r}. "
            "L0 artifacts belong under diagnostics/landcover."
        )
    suffix = prior_variant_suffix(variant)
    return {
        "vegetation": root / f"vegetation_gradient_prior_{city}.tif",
        "climate": root / f"climate_gradient_prior_{city}.tif",
        "coupling": root / f"veg_climate_coupling_prior_{city}.tif",
        "dynamic": root / f"dynamic_vegetation_climate_prior_{city}{suffix}.tif",
        "gradient_transition": root / f"gradient_transition_prior_{city}{suffix}.tif",
        "ecotone_strict_core": root / f"ecotone_strict_core_{city}{suffix}.tif",
        "ecotone_core_belt": root / f"ecotone_core_belt_{city}{suffix}.tif",
        "vegetation_gate": root / f"vegetation_gate_{city}{suffix}.tif",
        "climate_gate": root / f"climate_gate_{city}{suffix}.tif",
        "coupling_gate": root / f"coupling_gate_{city}{suffix}.tif",
        "soft": root / f"ecotone_soft_label_{city}{suffix}.tif",
        "mask": root / f"ecotone_supervision_mask_{city}{suffix}.tif",
        "task_domain": root / f"non_built_task_domain_mask_{city}{suffix}.tif",
        "reliability": root / f"ecotone_reliability_{city}{suffix}.tif",
        "conflict": root / f"ecotone_evidence_conflict_{city}{suffix}.tif",
        "diagnostics": root / f"ecotone_prior_diagnostics_{city}{suffix}.json",
        "manifest": root / f"ecotone_prior_artifact_manifest_{city}{suffix}.json",
    }


def _legacy_training_output_paths(city: str) -> dict[str, Path]:
    """Root-level compatibility paths used by the current training entry."""
    city = city.upper()
    root = DATA_DIR / "ecotone_prior" / city
    return {
        "landcover": root / f"landcover_transition_diagnostic_{city}.tif",
        "soft": root / f"ecotone_soft_label_{city}.tif",
        "mask": root / f"ecotone_supervision_mask_{city}.tif",
        "task_domain": root / f"non_built_task_domain_mask_{city}.tif",
        "reliability": root / f"ecotone_reliability_{city}.tif",
        "diagnostics": root / f"ecotone_prior_diagnostics_{city}.json",
    }


def _write_zero_canonical_landcover(city: str, reference_profile: dict[str, Any]) -> Path:
    """Enforce the canonical LC-transition raster as an all-zero placeholder."""
    city = city.upper()
    path = _legacy_training_output_paths(city)["landcover"]
    zeros = np.zeros(
        (int(reference_profile["height"]), int(reference_profile["width"])),
        dtype="float32",
    )
    save_prior_geotiff(
        path,
        zeros,
        reference_profile,
        "float32",
        NODATA,
        "landcover_transition_diagnostic_zero_placeholder",
    )
    return path


def build_ecotone_prior_for_city(
    city: str,
    overwrite: bool = False,
    *,
    prior_variant: str | None = None,
    ecotone_positive_width_pixels: int = 4,
    ecotone_uncertain_width_pixels: int = 10,
    ecotone_min_component_pixels: int = 128,
    conflict_strength: float = DEFAULT_CONFLICT_STRENGTH,
    lag_gradient_weight: float = DEFAULT_LAG_GRADIENT_WEIGHT,
) -> dict[str, Any]:
    """Build and save the canonical L4 process-evidence prior for one city."""
    if float(conflict_strength) < 0.0:
        raise ValueError("conflict_strength must be non-negative.")
    if float(lag_gradient_weight) < 0.0:
        raise ValueError("lag_gradient_weight must be non-negative.")
    city = city.upper()
    variant = _normalize_prior_variant(prior_variant)
    weights = _variant_weights(variant)
    consensus_options = _variant_consensus_options(variant)
    paths = _output_paths(city, variant)
    required = [
        paths[name]
        for name in (
            "vegetation",
            "climate",
            "coupling",
            "dynamic",
            "gradient_transition",
            "ecotone_strict_core",
            "ecotone_core_belt",
            "vegetation_gate",
            "climate_gate",
            "coupling_gate",
            "soft",
            "mask",
            "task_domain",
            "reliability",
            "conflict",
        )
    ]
    if all(path.exists() for path in required) and not overwrite:
        # Repair historical canonical pollution even when expensive process
        # priors do not need rebuilding. This compatibility file is never read
        # by the current process-prior training path.
        with rasterio.open(paths["vegetation"]) as dataset:
            placeholder_profile = dataset.profile.copy()
            placeholder_profile.update(
                crs=dataset.crs,
                transform=dataset.transform,
                width=dataset.width,
                height=dataset.height,
            )
        _write_zero_canonical_landcover(city, placeholder_profile)
        _log(f"Skipped ecotone prior for {city}: outputs already exist. Use --overwrite to rebuild.")
        return json.loads(paths["diagnostics"].read_text(encoding="utf-8")) if paths["diagnostics"].exists() else {}

    reference_profile, reference_path = get_reference_profile(city)
    height = int(reference_profile["height"])
    width = int(reference_profile["width"])
    diagnostics: dict[str, Any] = {
        "created_at": created_at(),
        "city": city,
        "method": "conflict_aware_probabilistic_process_consensus",
        "prior_variant": variant,
        "reference_path": str(reference_path),
        "uses_partition_model": False,
        "contribution_weights": dict(weights),
        "consensus_options": dict(consensus_options),
        "conflict_strength": float(conflict_strength),
        "lag_gradient_weight": float(lag_gradient_weight),
        "legacy_spatial_arguments_ignored": {
            "ecotone_positive_width_pixels": int(ecotone_positive_width_pixels),
            "ecotone_uncertain_width_pixels": int(ecotone_uncertain_width_pixels),
            "ecotone_min_component_pixels": int(ecotone_min_component_pixels),
        },
        "process_prior_sources": {
            "vegetation_gradient": bool(abs(float(weights.get("vegetation_gradient_weight", 0.0))) > 1.0e-12),
            "climate_gradient": bool(abs(float(weights.get("climate_gradient_weight", 0.0))) > 1.0e-12),
            "vegetation_climate_coupling": bool(abs(float(weights.get("coupling_weight", 0.0))) > 1.0e-12),
        },
        "description": (
            "Generalized ecological transition-zone priors are built from vegetation gradients, "
            "native-grid climate gradients, and vegetation-climate coupling inside a predefined "
            "non-built-up analysis domain."
        ),
    }

    from diagnostics.landcover.prior import build_non_built_task_domain_mask

    task_domain_mask = build_non_built_task_domain_mask(
        city,
        reference_profile,
        data_dir=DATA_DIR,
    ).astype(bool)
    diagnostics["task_domain"] = {
        "definition": "worldcover_compact_class_5_built_up_excluded",
        "non_built_ratio": float(task_domain_mask.mean()),
        "cropland_compact_class_4_retained": True,
        "role": "analysis_domain_only_not_positive_transition_evidence",
    }

    _log(f"Building native-grid climate gradient prior for {city}...", flush=True)
    climate_prior, climate_reference_valid, climate_diag = build_climate_gradient_prior(city, reference_profile)

    _log(f"Building raw vegetation observation support for {city}...", flush=True)
    vegetation_observation_fraction, observation_diag = build_vegetation_observation_fraction(
        city,
        reference_profile,
    )
    diagnostics["vegetation_observation_support"] = observation_diag

    aoi_mask = _aoi_mask_from_reference(city, reference_profile)
    initial_valid_mask = (
        np.asarray(aoi_mask, dtype=bool)
        & task_domain_mask
        & np.asarray(climate_reference_valid, dtype=bool)
        & (vegetation_observation_fraction > 0.0)
        & np.isfinite(climate_prior)
    )

    _log(f"Building vegetation gradient prior for {city}...", flush=True)
    vegetation_prior, vegetation_diag = build_vegetation_gradient_prior(city, reference_profile)
    initial_valid_mask &= np.isfinite(vegetation_prior)

    _log(f"Building lagged vegetation-climate response prior for {city}...", flush=True)
    climate_monthly, climate_periods, climate_stats, climate_native_valid, climate_source_profile = (
        _native_climate_stack(city, PRIOR_TRAIN_YEARS)
    )
    coupling_strength, lag_reliability, coupling_diag = build_veg_climate_coupling_prior(
        city=city,
        reference_profile=reference_profile,
        climate=climate_monthly,
        periods=climate_periods,
        climate_stats=climate_stats,
        native_valid_mask=climate_native_valid,
        source_profile=climate_source_profile,
        lag_gradient_weight=float(lag_gradient_weight),
    )
    coupling_strength[~initial_valid_mask] = 0.0
    lag_reliability[~initial_valid_mask] = 0.0

    (
        vegetation_prior,
        climate_prior,
        coupling_strength,
        valid_mask,
        calibration_diag,
    ) = calibrate_process_evidence(
        vegetation_gradient=vegetation_prior,
        climate_gradient=climate_prior,
        coupling_strength=coupling_strength,
        valid_mask=initial_valid_mask,
    )
    vegetation_observation_fraction[~valid_mask] = 0.0
    lag_reliability[~valid_mask] = 0.0
    diagnostics["evidence_calibration"] = calibration_diag
    diagnostics["vegetation_gradient_prior"] = {
        **vegetation_diag,
        **_diagnostics(vegetation_prior),
        "calibration": calibration_diag["sources"]["vegetation_gradient"],
    }
    diagnostics["climate_gradient_prior"] = {
        **climate_diag,
        **_diagnostics(climate_prior),
        "calibration": calibration_diag["sources"]["climate_gradient"],
    }
    diagnostics["vegetation_climate_coupling_prior"] = {
        **coupling_diag,
        **_diagnostics(coupling_strength),
        "calibration": calibration_diag["sources"]["vegetation_climate_coupling"],
    }

    climate_observation_fraction_native = np.isfinite(climate_monthly).mean(axis=(0, 1)).astype("float32")
    (
        climate_observation_fraction_resampled,
        climate_observation_reprojection_support,
        climate_observation_reference_valid,
    ) = _resample_to_reference_mask_aware(
            climate_observation_fraction_native,
            climate_source_profile,
            reference_profile,
            source_mask=climate_native_valid,
        )
    climate_observation_fraction = np.clip(
        climate_observation_fraction_resampled,
        0.0,
        1.0,
    ).astype("float32")
    climate_observation_fraction[~climate_observation_reference_valid] = 0.0
    climate_observation_fraction[~valid_mask] = 0.0
    diagnostics["climate_observation_support"] = {
        "reprojection_method": "mask_aware_normalized_bilinear",
        "reprojection_minimum_support": float(MASK_AWARE_MINIMUM_SUPPORT),
        "reference_valid_ratio": float(climate_observation_reference_valid.mean()),
        "reprojection_support_mean_on_valid": float(
            climate_observation_reprojection_support[
                climate_observation_reference_valid
            ].mean()
        )
        if np.any(climate_observation_reference_valid)
        else 0.0,
    }

    (
        soft_label,
        supervision_mask,
        reliability,
        consensus_conflict,
        ridge,
        core_belt,
        vegetation_gate,
        climate_gate,
        combine_diag,
    ) = combine_gradient_ecotone_prior(
        vegetation_gradient_prior=vegetation_prior,
        climate_gradient_prior=climate_prior,
        valid_mask=valid_mask,
        coupling_strength=coupling_strength,
        vegetation_observation_fraction=vegetation_observation_fraction,
        climate_observation_fraction=climate_observation_fraction,
        lag_reliability=lag_reliability,
        conflict_strength=float(conflict_strength),
        **consensus_options,
        **weights,
    )
    diagnostics["combined"] = combine_diag

    supervised = np.asarray(supervision_mask, dtype=bool)
    reliability_values = reliability[supervised]
    diagnostics["weak_label_reliability"] = {
        "formula": combine_diag["reliability_formula"],
        "mean": float(reliability_values.mean()) if reliability_values.size else 0.0,
        "min": float(reliability_values.min()) if reliability_values.size else 0.0,
        "max": float(reliability_values.max()) if reliability_values.size else 0.0,
        "positive_ratio": float((reliability > 0.0).mean()),
        "conflict_mean_on_process_valid": float(consensus_conflict[valid_mask].mean())
        if np.any(valid_mask)
        else 0.0,
    }

    dynamic_prior = np.clip(
        0.5 * vegetation_prior + 0.5 * climate_prior,
        0.0,
        1.0,
    ).astype("float32")
    dynamic_prior[~valid_mask] = 0.0
    gradient_transition = core_belt.astype("float32")
    ecotone_strict_core = ridge.astype("uint8")
    ecotone_core_belt = core_belt.astype("float32")
    coupling_gate_threshold = 0.5
    coupling_gate = (valid_mask & (coupling_strength >= coupling_gate_threshold)).astype("uint8")

    diagnostics["gradient_transition_prior"] = {
        "method": "continuous_probability_consensus_without_morphological_rewriting",
        "coupling_gate_threshold": coupling_gate_threshold,
        **_diagnostics(gradient_transition),
        **combine_diag,
    }
    diagnostics["transition"] = diagnostics["gradient_transition_prior"]

    _log("Saving gradient ecotone prior GeoTIFFs...", flush=True)
    save_prior_geotiff(paths["vegetation"], vegetation_prior, reference_profile, "float32", NODATA, "vegetation_gradient_prior")
    save_prior_geotiff(paths["climate"], climate_prior, reference_profile, "float32", NODATA, "climate_gradient_prior")
    save_prior_geotiff(paths["coupling"], coupling_strength, reference_profile, "float32", NODATA, "veg_climate_coupling_prior")
    save_prior_geotiff(paths["dynamic"], dynamic_prior, reference_profile, "float32", NODATA, "dynamic_vegetation_climate_prior")
    save_prior_geotiff(paths["gradient_transition"], gradient_transition, reference_profile, "float32", NODATA, "gradient_transition_prior")
    save_prior_geotiff(paths["ecotone_strict_core"], ecotone_strict_core, reference_profile, "uint8", 255, "ecotone_strict_core")
    save_prior_geotiff(paths["ecotone_core_belt"], ecotone_core_belt, reference_profile, "float32", NODATA, "ecotone_core_belt")
    save_prior_geotiff(paths["vegetation_gate"], vegetation_gate, reference_profile, "uint8", 255, "vegetation_gate")
    save_prior_geotiff(paths["climate_gate"], climate_gate, reference_profile, "uint8", 255, "climate_gate")
    save_prior_geotiff(paths["coupling_gate"], coupling_gate, reference_profile, "uint8", 255, "coupling_gate")
    _write_zero_canonical_landcover(city, reference_profile)
    save_prior_geotiff(paths["soft"], soft_label, reference_profile, "float32", NODATA, "ecotone_soft_label")
    save_prior_geotiff(paths["mask"], supervision_mask, reference_profile, "uint8", 255, "ecotone_supervision_mask")
    save_prior_geotiff(
        paths["task_domain"],
        task_domain_mask.astype("uint8"),
        reference_profile,
        "uint8",
        255,
        "non_built_task_domain_mask",
    )
    save_prior_geotiff(
        paths["reliability"],
        reliability,
        reference_profile,
        "float32",
        NODATA,
        "ecotone_reliability",
    )
    save_prior_geotiff(
        paths["conflict"],
        consensus_conflict,
        reference_profile,
        "float32",
        NODATA,
        "ecotone_evidence_conflict",
    )
    paths["diagnostics"].write_text(json.dumps(diagnostics, indent=2, sort_keys=True), encoding="utf-8")
    write_artifact_manifest(
        paths["manifest"],
        artifact_type="ecotone_prior_artifacts",
        files={
            key: value
            for key, value in paths.items()
            if key not in {"manifest"} and value.exists()
        },
        metadata={
            "city": city,
            "prior_variant": variant,
            "evidence_sources": ["vegetation", "climate", "vegetation_climate_coupling"],
        },
    )

    if not _variant_suffix(variant):
        legacy_paths = _legacy_training_output_paths(city)
        _write_zero_canonical_landcover(city, reference_profile)
        save_prior_geotiff(legacy_paths["soft"], soft_label, reference_profile, "float32", NODATA, "ecotone_soft_label")
        save_prior_geotiff(legacy_paths["mask"], supervision_mask, reference_profile, "uint8", 255, "ecotone_supervision_mask")
        save_prior_geotiff(
            legacy_paths["task_domain"],
            task_domain_mask.astype("uint8"),
            reference_profile,
            "uint8",
            255,
            "non_built_task_domain_mask",
        )
        save_prior_geotiff(
            legacy_paths["reliability"],
            reliability,
            reference_profile,
            "float32",
            NODATA,
            "ecotone_reliability",
        )
        legacy_paths["diagnostics"].write_text(json.dumps(diagnostics, indent=2, sort_keys=True), encoding="utf-8")

    _log("Ecotone prior diagnostics:\n" + json.dumps(diagnostics, indent=2, sort_keys=True))
    _log(f"Ecotone prior written to {paths['soft'].parent}")
    return diagnostics


def _read_prior_array(path: Path) -> np.ndarray:
    _require_rasterio()
    with rasterio.open(path) as dataset:
        array = dataset.read(1)
        nodata = dataset.nodata
    array = array.astype("float32", copy=False)
    if nodata is not None:
        array = np.where(array == nodata, np.nan, array)
    return array


if __name__ == "__main__":
    build_ecotone_prior_for_city("IM", overwrite=False)
