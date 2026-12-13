"""Vegetation Dataset/DataLoader for ecological temporal encoder inputs.

The Dataset assembles processed Sentinel-2 vegetation patches from three local
GeoTIFF sources:

1. Raw monthly ecological statistics in ``data/ndvi_evi/{CITY}``.
2. Filled NDVI/EVI rasters in ``data/ndvi_evi_filled/{CITY}``.
3. Semantic QA/gap rasters in ``data/ndvi_evi_gapmask/{CITY}``.

Returned vegetation tensors preserve QA semantics while sanitizing continuous
vegetation variables before they reach ``VegetationEncoder``.
"""

from __future__ import annotations

import random
import re
import time
import warnings
import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

try:
    import rasterio
    from affine import Affine
    from rasterio.errors import NodataShadowWarning, RasterioIOError
    from rasterio.windows import Window
except ModuleNotFoundError:
    rasterio = None
    Affine = object
    NodataShadowWarning = Warning
    RasterioIOError = RuntimeError
    Window = object


NODATA = -9999.0
DEFAULT_DATA_ROOT = Path("data")
CONTINUOUS_CHANNEL_COUNT = 8
FEATURE_ORDER = (
    "NDVI_filled",
    "EVI_filled",
    "NDVI_p25",
    "NDVI_p75",
    "NDVI_stddev",
    "EVI_p25",
    "EVI_p75",
    "EVI_stddev",
    "VALID_OBS_COUNT",
    "FILL_METHOD",
    "TEMPORAL_GAP_LENGTH",
    "MASK_REASON",
)

# Source GeoTIFF bands are one-based rasterio band indices.
RAW_STATS_BANDS = (2, 3, 4, 6, 7, 8)
FILLED_BANDS = (3, 4)
QA_BANDS = (1, 2, 3, 4)

FILL_METHOD_VALUES = (0, 1, 2, 255)
MASK_REASON_VALUES = (0, 1, 2, 3, 4, 5, 255)
FILL_METHOD_LABELS = {
    0: "original",
    1: "linear_interpolation",
    2: "climate_reconstruction",
    255: "invalid",
}
MASK_REASON_LABELS = {
    0: "valid_observation",
    1: "cloud",
    2: "cloud_shadow",
    3: "snow_ice",
    4: "water",
    5: "no_observation",
    255: "outside_or_invalid",
}

STATS_PATTERN = re.compile(r"^S2_NDVI_EVI_(?:V(\d+)_)?(\d{4})_(\d{2})_.*\.tif$", re.IGNORECASE)
FILLED_PATTERN = re.compile(
    r"^S2_NDVI_EVI_(?:V(\d+)_)?(\d{4})_(\d{2})_.*_filled\.tif$",
    re.IGNORECASE,
)
QA_PATTERN = re.compile(
    r"^S2_NDVI_EVI_(?:V(\d+)_)?(\d{4})_(\d{2})_.*_gapmask\.tif$",
    re.IGNORECASE,
)


def _require_rasterio() -> None:
    """Raise a clear dependency error when geospatial IO is unavailable."""
    if rasterio is None:
        raise ModuleNotFoundError(
            "VegetationDataset requires rasterio. Use the project geospatial environment."
        )


@dataclass(frozen=True)
class MonthlyVegetationFiles:
    """File triplet for one YYYY_MM vegetation time step."""

    period: str
    stats_path: Path
    filled_path: Path
    qa_path: Path


@dataclass(frozen=True)
class RasterGrid:
    """Reference raster grid used for patch sampling."""

    crs: object
    transform: Affine
    width: int
    height: int


def _period_from_match(match: re.Match[str]) -> tuple[int, str]:
    """Return file version and normalized YYYY_MM period."""
    version = int(match.group(1) or 0)
    period = f"{match.group(2)}_{match.group(3)}"
    return version, period


def _discover_versioned_files(
    directory: Path,
    pattern: re.Pattern[str],
    source_name: str,
) -> dict[str, Path]:
    """Discover one highest-version file per period within a directory."""
    if not directory.exists():
        raise FileNotFoundError(f"{source_name} directory not found: {directory}")

    grouped: dict[str, list[tuple[int, Path]]] = {}
    for path in sorted(directory.glob("*.tif")):
        match = pattern.match(path.name)
        if match is None:
            continue
        version, period = _period_from_match(match)
        grouped.setdefault(period, []).append((version, path))

    if not grouped:
        raise FileNotFoundError(f"No {source_name} GeoTIFF files found in {directory}")

    selected: dict[str, Path] = {}
    for period, candidates in sorted(grouped.items()):
        max_version = max(version for version, _ in candidates)
        paths = [path for version, path in candidates if version == max_version]
        if len(paths) != 1:
            raise RuntimeError(
                f"Multiple {source_name} files found for {period} at version V{max_version}: "
                f"{paths}"
            )
        selected[period] = paths[0]
    return selected


def _normalize_periods(
    available_periods: Iterable[str],
    years: Sequence[int | str] | None,
    periods: Sequence[str] | None,
) -> list[str]:
    """Filter and sort periods while preserving monthly order."""
    available = sorted(set(available_periods))
    if periods is not None:
        requested = [period.replace("-", "_") for period in periods]
        missing = sorted(set(requested) - set(available))
        if missing:
            raise FileNotFoundError(f"Requested vegetation periods not found: {missing}")
        return sorted(requested)

    if years is not None:
        requested = [
            f"{int(year):04d}_{month:02d}"
            for year in sorted({int(year) for year in years})
            for month in range(1, 13)
        ]
        missing = sorted(set(requested) - set(available))
        if missing:
            raise FileNotFoundError(f"Requested vegetation year periods not found: {missing}")
        return requested

    return available


def discover_monthly_vegetation_files(
    city: str,
    root_dir: str | Path = DEFAULT_DATA_ROOT,
    years: Sequence[int | str] | None = None,
    periods: Sequence[str] | None = None,
) -> list[MonthlyVegetationFiles]:
    """Pair raw stats, filled vegetation, and QA files in temporal order."""
    root = Path(root_dir)
    stats = _discover_versioned_files(root / "ndvi_evi" / city, STATS_PATTERN, "stats")
    filled = _discover_versioned_files(
        root / "ndvi_evi_filled" / city,
        FILLED_PATTERN,
        "filled vegetation",
    )
    qa = _discover_versioned_files(root / "ndvi_evi_gapmask" / city, QA_PATTERN, "QA")

    common_periods = set(stats) & set(filled) & set(qa)
    missing = {
        "stats": sorted((set(filled) | set(qa)) - set(stats)),
        "filled": sorted((set(stats) | set(qa)) - set(filled)),
        "qa": sorted((set(stats) | set(filled)) - set(qa)),
    }
    missing = {name: values for name, values in missing.items() if values}
    if missing:
        raise FileNotFoundError(f"Unpaired monthly vegetation files: {missing}")

    selected_periods = _normalize_periods(common_periods, years=years, periods=periods)
    return [
        MonthlyVegetationFiles(
            period=period,
            stats_path=stats[period],
            filled_path=filled[period],
            qa_path=qa[period],
        )
        for period in selected_periods
    ]


def _raster_grid(path: Path) -> RasterGrid:
    """Read raster grid metadata from one GeoTIFF."""
    _require_rasterio()
    with rasterio.open(path) as dataset:
        return RasterGrid(
            crs=dataset.crs,
            transform=dataset.transform,
            width=dataset.width,
            height=dataset.height,
        )


def _same_transform(left: Affine, right: Affine) -> bool:
    """Compare Affine transforms with tolerance when available."""
    if hasattr(left, "almost_equals"):
        return bool(left.almost_equals(right))
    return left == right


def _aligned_grid_window_offset(source: RasterGrid, target: RasterGrid) -> tuple[int, int]:
    """Return the integer source pixel offset of an aligned target grid.

    Processed vegetation rasters are clipped to the AOI while raw monthly
    statistics retain their source extent.  A clip can remove rows or columns
    from the top/left and therefore change the affine origin without changing
    the underlying pixel grid.  Dataset windows are expressed on the processed
    grid, so raw-stat reads must be translated by this offset.
    """
    if source.crs != target.crs:
        raise ValueError(f"CRS differs: source={source.crs}, target={target.crs}")

    source_basis = np.asarray(
        [source.transform.a, source.transform.b, source.transform.d, source.transform.e],
        dtype="float64",
    )
    target_basis = np.asarray(
        [target.transform.a, target.transform.b, target.transform.d, target.transform.e],
        dtype="float64",
    )
    basis_scale = max(float(np.max(np.abs(source_basis))), 1.0e-12)
    if not np.allclose(
        source_basis,
        target_basis,
        rtol=1.0e-7,
        atol=basis_scale * 1.0e-7,
    ):
        raise ValueError(
            "pixel size/rotation differs: "
            f"source={tuple(source_basis)}, target={tuple(target_basis)}"
        )

    col_offset_float, row_offset_float = (~source.transform) * (
        target.transform.c,
        target.transform.f,
    )
    col_offset = int(round(float(col_offset_float)))
    row_offset = int(round(float(row_offset_float)))
    pixel_alignment_tolerance = 1.0e-5
    if (
        abs(float(col_offset_float) - col_offset) > pixel_alignment_tolerance
        or abs(float(row_offset_float) - row_offset) > pixel_alignment_tolerance
    ):
        raise ValueError(
            "target origin is not aligned to the source pixel grid: "
            f"fractional offset=({col_offset_float}, {row_offset_float})"
        )
    if col_offset < 0 or row_offset < 0:
        raise ValueError(
            "target starts outside the source grid: "
            f"offset=({col_offset}, {row_offset})"
        )
    if (
        col_offset + target.width > source.width
        or row_offset + target.height > source.height
    ):
        raise ValueError(
            "source does not cover the target grid: "
            f"offset=({col_offset}, {row_offset}), "
            f"source_size=({source.width}, {source.height}), "
            f"target_size=({target.width}, {target.height})"
        )
    return col_offset, row_offset


def _validate_band_count(path: Path, count: int, source_name: str) -> None:
    """Validate minimum source band count."""
    with rasterio.open(path) as dataset:
        if dataset.count < count:
            raise ValueError(
                f"{source_name} file {path} has {dataset.count} band(s); expected >= {count}."
            )


def validate_monthly_grids(files: Sequence[MonthlyVegetationFiles]) -> RasterGrid:
    """Validate source grids and return the processed filled/QA reference grid.

    The processed filled and QA rasters must match exactly for every month.
    Raw stats rasters must share one grid across months and contain the
    processed reference grid on the same pixel lattice. Existing project stats
    exports can retain extra border rows/columns removed by AOI clipping.
    """
    if not files:
        raise ValueError("At least one monthly vegetation file triplet is required.")

    _require_rasterio()
    reference = _raster_grid(files[0].filled_path)
    first_stats_grid = _raster_grid(files[0].stats_path)

    for file_group in files:
        _validate_band_count(file_group.stats_path, 8, "stats")
        _validate_band_count(file_group.filled_path, 4, "filled vegetation")
        _validate_band_count(file_group.qa_path, 4, "QA")

        filled_grid = _raster_grid(file_group.filled_path)
        qa_grid = _raster_grid(file_group.qa_path)
        stats_grid = _raster_grid(file_group.stats_path)

        for source_name, grid in (("filled", filled_grid), ("qa", qa_grid)):
            if (
                grid.crs != reference.crs
                or not _same_transform(grid.transform, reference.transform)
                or grid.width != reference.width
                or grid.height != reference.height
            ):
                raise ValueError(
                    f"{source_name} grid mismatch for period {file_group.period}: "
                    f"{file_group}"
                )

        if (
            stats_grid.crs != first_stats_grid.crs
            or not _same_transform(stats_grid.transform, first_stats_grid.transform)
            or stats_grid.width != first_stats_grid.width
            or stats_grid.height != first_stats_grid.height
        ):
            raise ValueError(f"Stats monthly grid mismatch for period {file_group.period}")
        try:
            _aligned_grid_window_offset(stats_grid, reference)
        except ValueError as exc:
            raise ValueError(
                f"Stats grid is not aligned with the processed grid for period "
                f"{file_group.period}: {exc}"
            ) from exc

    return reference


def _axis_offsets(size: int, patch_size: int) -> list[int]:
    """Return deterministic fixed-size crop offsets for one axis."""
    if patch_size > size:
        raise ValueError(f"patch_size={patch_size} exceeds raster axis size={size}")
    offsets = list(range(0, size - patch_size + 1, patch_size))
    last = size - patch_size
    if offsets[-1] != last:
        offsets.append(last)
    return offsets


def _deterministic_windows(grid: RasterGrid, patch_size: int) -> list[tuple[int, int, int, int]]:
    """Return fixed-size row/column patch windows covering the reference grid."""
    row_offsets = _axis_offsets(grid.height, patch_size)
    col_offsets = _axis_offsets(grid.width, patch_size)
    return [
        (col_off, row_off, patch_size, patch_size)
        for row_off in row_offsets
        for col_off in col_offsets
    ]


def _external_windows(
    grid: RasterGrid,
    windows: Sequence[dict[str, int]],
) -> list[tuple[int, int, int, int]]:
    """Validate row/column sliding windows against a raster grid."""
    normalized: list[tuple[int, int, int, int]] = []
    required = {"row_off", "col_off", "height", "width"}
    for window in windows:
        if not required.issubset(window):
            raise ValueError(f"Vegetation window is missing keys {sorted(required - set(window))}.")
        row_off = int(window["row_off"])
        col_off = int(window["col_off"])
        height = int(window["height"])
        width = int(window["width"])
        if row_off < 0 or col_off < 0 or height <= 0 or width <= 0:
            raise ValueError(f"Invalid vegetation window: {window}")
        if row_off + height > grid.height or col_off + width > grid.width:
            raise ValueError(f"Vegetation window exceeds grid {grid.height}x{grid.width}: {window}")
        normalized.append((col_off, row_off, width, height))
    if not normalized:
        raise ValueError("At least one vegetation window is required.")
    return normalized


def _read_window_stack(dataset: rasterio.io.DatasetReader, bands: Sequence[int], window: Window) -> tuple[np.ndarray, np.ndarray]:
    """Read a window, falling back to one band at a time when GDAL block IO is unstable."""
    try:
        data = dataset.read(bands, window=window, masked=False, out_dtype="float32")
        masks = dataset.read_masks(bands, window=window)
        return np.asarray(data, dtype="float32"), np.asarray(masks)
    except RasterioIOError:
        data_parts: list[np.ndarray] = []
        mask_parts: list[np.ndarray] = []
        for band in bands:
            data_parts.append(dataset.read(int(band), window=window, masked=False, out_dtype="float32"))
            mask_parts.append(dataset.read_masks(int(band), window=window))
        return np.stack(data_parts, axis=0).astype("float32", copy=False), np.stack(mask_parts, axis=0)


def _read_masked_bands_from_dataset(
    dataset: rasterio.io.DatasetReader,
    bands: Sequence[int],
    window: Window,
    fill_value: float,
) -> np.ndarray:
    """Read and sanitize bands from an already-open raster dataset."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NodataShadowWarning)
        data, masks = _read_window_stack(dataset, bands, window)
    data = np.asarray(data, dtype="float32")
    invalid = masks == 0
    band_positions = {int(band): index for index, band in enumerate(bands)}
    for band_index, nodata in enumerate(dataset.nodatavals, start=1):
        target_index = band_positions.get(band_index)
        if target_index is None or nodata is None:
            continue
        try:
            nodata_value = float(nodata)
        except (TypeError, ValueError):
            continue
        if np.isfinite(nodata_value):
            invalid[target_index] |= data[target_index] == nodata_value
    invalid |= ~np.isfinite(data)
    data[invalid] = float(fill_value)
    return data


def _read_masked_bands_once(path: Path, bands: Sequence[int], window: Window, fill_value: float) -> np.ndarray:
    """Read source bands once while retaining the legacy open/close path."""
    with rasterio.Env(GDAL_CACHEMAX=4, GDAL_NUM_THREADS="1"):
        with rasterio.open(path, sharing=False) as dataset:
            return _read_masked_bands_from_dataset(dataset, bands, window, fill_value)


def _read_masked_bands(path: Path, bands: Sequence[int], window: Window, fill_value: float) -> np.ndarray:
    """Read source bands with a small GDAL cache and retries on transient GDAL IO failure."""
    last_error: Exception | None = None
    for attempt in range(4):
        try:
            return _read_masked_bands_once(path, bands, window, fill_value)
        except (RasterioIOError, MemoryError) as exc:
            last_error = exc
            if attempt == 3:
                break
            time.sleep(0.1 * (attempt + 1))
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    if last_error is not None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise RasterioIOError(
            f"Failed to read vegetation raster after retries: path={path}, "
            f"bands={tuple(bands)}, window={window}"
        ) from last_error
    raise RuntimeError("Unexpected empty read retry loop.")


def _sanitize_category(
    values: np.ndarray,
    allowed: Sequence[int],
    invalid_value: int = 255,
) -> np.ndarray:
    """Keep exported category ids and map NaN/unknown category ids to invalid."""
    rounded = np.rint(
        np.nan_to_num(values, nan=invalid_value, posinf=invalid_value, neginf=invalid_value)
    ).astype("int16", copy=False)
    return np.where(np.isin(rounded, allowed), rounded, invalid_value).astype("float32")


def _distribution(values: np.ndarray, labels: dict[int, str]) -> dict[str, dict[str, float | int]]:
    """Count fixed QA categories in a float category raster."""
    total = max(int(values.size), 1)
    return {
        label: {
            "count": int(np.count_nonzero(values == category)),
            "ratio": float(np.count_nonzero(values == category) / total),
        }
        for category, label in labels.items()
    }


def clean_vegetation_channels(
    continuous: np.ndarray,
    qa: np.ndarray,
    clamp_index_values: bool = True,
) -> tuple[np.ndarray, dict[str, object]]:
    """Clean one [12, H, W] monthly vegetation patch.

    Invalid token condition:
        NDVI_filled == -9999 OR EVI_filled == -9999 OR FILL_METHOD == 255.
    """
    if continuous.shape[0] != CONTINUOUS_CHANNEL_COUNT:
        raise ValueError(f"Expected 8 continuous channels, got {continuous.shape}")
    if qa.shape[0] != 4:
        raise ValueError(f"Expected 4 QA channels, got {qa.shape}")

    continuous = np.asarray(continuous, dtype="float32").copy()
    mask_reason = _sanitize_category(qa[0], MASK_REASON_VALUES)
    valid_obs_count = np.nan_to_num(qa[1], nan=0.0, posinf=254.0, neginf=0.0)
    valid_obs_count = np.clip(valid_obs_count, 0.0, 254.0).astype("float32")
    temporal_gap_length = np.nan_to_num(qa[2], nan=255.0, posinf=255.0, neginf=0.0)
    temporal_gap_length = np.clip(temporal_gap_length, 0.0, 255.0).astype("float32")
    fill_method = _sanitize_category(qa[3], FILL_METHOD_VALUES)

    pre_clean_nodata_count = int(np.count_nonzero(continuous == NODATA))
    invalid = (
        (continuous[0] == NODATA)
        | (continuous[1] == NODATA)
        | (fill_method == 255)
    )

    continuous = np.nan_to_num(continuous, nan=0.0, posinf=0.0, neginf=0.0)
    continuous[continuous == NODATA] = 0.0
    if clamp_index_values:
        continuous[[0, 1, 2, 3, 5, 6]] = np.clip(
            continuous[[0, 1, 2, 3, 5, 6]],
            -1.0,
            1.0,
        )
    continuous[[4, 7]] = np.maximum(continuous[[4, 7]], 0.0)

    continuous[:, invalid] = 0.0
    valid_obs_count[invalid] = 0.0
    fill_method[invalid] = 255.0
    temporal_gap_length[invalid] = 255.0
    mask_reason[invalid] = 255.0

    feature_stack = np.concatenate(
        [
            continuous,
            valid_obs_count[None],
            fill_method[None],
            temporal_gap_length[None],
            mask_reason[None],
        ],
        axis=0,
    ).astype("float32", copy=False)
    invalid_fill_mismatch = int(np.count_nonzero(feature_stack[9][invalid] != 255.0))
    debug = {
        "pre_clean_nodata_count": pre_clean_nodata_count,
        "post_clean_nodata_count": int(np.count_nonzero(feature_stack[:8] == NODATA)),
        "invalid_token_count": int(np.count_nonzero(invalid)),
        "token_count": int(invalid.size),
        "invalid_token_ratio": float(np.count_nonzero(invalid) / max(int(invalid.size), 1)),
        "invalid_fill_method_mismatch_count": invalid_fill_mismatch,
        "fill_method": _distribution(feature_stack[9], FILL_METHOD_LABELS),
        "mask_reason": _distribution(feature_stack[11], MASK_REASON_LABELS),
    }
    return feature_stack, debug


class VegetationPatchDataset(Dataset):
    """Patch Dataset for VegetationEncoder inputs.

    Each sample contains all selected monthly periods for one spatial patch:
        ``veg``: torch.float32 [T, 12, patch_size, patch_size].

    Training split uses random crop windows. Validation/test splits use
    deterministic fixed-size windows.
    """

    def __init__(
        self,
        city: str,
        root_dir: str | Path = DEFAULT_DATA_ROOT,
        patch_size: int = 128,
        split: str = "train",
        years: Sequence[int | str] | None = None,
        periods: Sequence[str] | None = None,
        samples_per_epoch: int | None = None,
        clamp_index_values: bool = True,
        windows: Sequence[dict[str, int]] | None = None,
    ) -> None:
        super().__init__()
        _require_rasterio()
        if patch_size <= 0:
            raise ValueError("patch_size must be positive.")

        self.city = city
        self.root_dir = Path(root_dir)
        self.patch_size = int(patch_size)
        self.split = split.lower()
        self.random_crop = self.split in {"train", "training"} and windows is None
        self.clamp_index_values = clamp_index_values
        self.files = discover_monthly_vegetation_files(
            city=city,
            root_dir=self.root_dir,
            years=years,
            periods=periods,
        )
        self.periods = [files.period for files in self.files]
        self.grid = validate_monthly_grids(self.files)
        self._stats_window_offsets = {
            files.period: _aligned_grid_window_offset(
                _raster_grid(files.stats_path),
                self.grid,
            )
            for files in self.files
        }
        self.windows = (
            _external_windows(self.grid, windows)
            if windows is not None
            else _deterministic_windows(self.grid, self.patch_size)
        )
        self.samples_per_epoch = samples_per_epoch or len(self.windows)
        # Open lazily inside the owning DataLoader process. Reusing read-only
        # handles avoids reopening three GeoTIFFs per month for every window.
        self._readers: dict[Path, rasterio.io.DatasetReader] = {}
        # GDAL configuration is process/thread local.  Entering a new
        # rasterio.Env for every band read is especially harmful during a
        # full-map pass: 12 months x 3 files x ~22k windows creates nearly
        # 800k native environments and makes RSS grow with every window.
        # Keep one environment per Dataset/DataLoader process instead.
        self._io_env: Any | None = None
        if self.samples_per_epoch <= 0:
            raise ValueError("samples_per_epoch must be positive.")

    def __len__(self) -> int:
        return self.samples_per_epoch if self.random_crop else len(self.windows)

    def __getstate__(self) -> dict[str, object]:
        """Do not pickle GDAL handles when DataLoader workers are spawned."""
        state = self.__dict__.copy()
        state["_readers"] = {}
        state["_io_env"] = None
        return state

    def _ensure_io_env(self) -> None:
        """Enter one bounded GDAL environment for this dataset process."""
        if getattr(self, "_io_env", None) is None:
            _require_rasterio()
            environment = rasterio.Env(GDAL_CACHEMAX=4, GDAL_NUM_THREADS="1")
            environment.__enter__()
            self._io_env = environment

    def _close_reader(self, path: Path) -> None:
        reader = self._readers.pop(Path(path), None)
        if reader is not None:
            try:
                reader.close()
            except Exception:
                pass

    def close(self) -> None:
        """Close cached rasters and the process-local GDAL environment."""
        for path in list(self._readers):
            self._close_reader(path)
        environment = getattr(self, "_io_env", None)
        self._io_env = None
        if environment is not None:
            try:
                environment.__exit__(None, None, None)
            except Exception:
                pass

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _reader(self, path: Path) -> rasterio.io.DatasetReader:
        self._ensure_io_env()
        normalized = Path(path)
        reader = self._readers.get(normalized)
        if reader is None or reader.closed:
            reader = rasterio.open(normalized, sharing=False)
            self._readers[normalized] = reader
        return reader

    def _read_cached_bands(
        self,
        path: Path,
        bands: Sequence[int],
        window: Window,
        fill_value: float,
    ) -> np.ndarray:
        """Read through a per-process handle cache with the legacy retry policy."""
        last_error: Exception | None = None
        for attempt in range(4):
            try:
                return _read_masked_bands_from_dataset(
                    self._reader(path),
                    bands,
                    window,
                    fill_value,
                )
            except (RasterioIOError, MemoryError) as exc:
                last_error = exc
                self._close_reader(path)
                if attempt == 3:
                    break
                time.sleep(0.1 * (attempt + 1))
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        if last_error is not None:
            raise RasterioIOError(
                f"Failed to read vegetation raster after retries: path={path}, "
                f"bands={tuple(bands)}, window={window}"
            ) from last_error
        raise RuntimeError("Unexpected empty cached vegetation read retry loop.")

    def _window_tuple(self, index: int) -> tuple[int, int, int, int]:
        """Choose deterministic or random fixed-size crop coordinates."""
        if not self.random_crop:
            return self.windows[index]
        col_off = random.randint(0, self.grid.width - self.patch_size)
        row_off = random.randint(0, self.grid.height - self.patch_size)
        return (col_off, row_off, self.patch_size, self.patch_size)

    def _assemble_window(
        self,
        window_tuple: tuple[int, int, int, int],
    ) -> tuple[Tensor, dict[str, object]]:
        """Read, clean, and stack all monthly vegetation sources for a patch."""
        col_off, row_off, width, height = window_tuple
        window = Window(col_off, row_off, width, height)
        months: list[np.ndarray] = []
        pre_clean_nodata_count = 0
        post_clean_nodata_count = 0
        invalid_token_count = 0
        token_count = 0
        invalid_fill_method_mismatch_count = 0

        for files in self.files:
            stats_col_offset, stats_row_offset = self._stats_window_offsets[files.period]
            stats_window = Window(
                col_off + stats_col_offset,
                row_off + stats_row_offset,
                width,
                height,
            )
            stats = self._read_cached_bands(
                files.stats_path,
                RAW_STATS_BANDS,
                stats_window,
                NODATA,
            )
            filled = self._read_cached_bands(files.filled_path, FILLED_BANDS, window, NODATA)
            qa = self._read_cached_bands(files.qa_path, QA_BANDS, window, 255.0)
            expected_hw = (int(height), int(width))
            shapes = {
                "stats": tuple(stats.shape[-2:]),
                "filled": tuple(filled.shape[-2:]),
                "qa": tuple(qa.shape[-2:]),
            }
            if any(shape != expected_hw for shape in shapes.values()):
                raise ValueError(
                    f"Partial vegetation window read for {files.period} at "
                    f"col_off={col_off}, row_off={row_off}, width={width}, height={height}. "
                    f"Expected H/W {expected_hw}, got {shapes}."
                )
            continuous = np.concatenate([filled, stats], axis=0)
            month, debug = clean_vegetation_channels(
                continuous=continuous,
                qa=qa,
                clamp_index_values=self.clamp_index_values,
            )
            months.append(month)
            pre_clean_nodata_count += int(debug["pre_clean_nodata_count"])
            post_clean_nodata_count += int(debug["post_clean_nodata_count"])
            invalid_token_count += int(debug["invalid_token_count"])
            token_count += int(debug["token_count"])
            invalid_fill_method_mismatch_count += int(
                debug["invalid_fill_method_mismatch_count"]
            )

        array = np.stack(months, axis=0).astype("float32", copy=False)
        metadata = {
            "city": self.city,
            "split": self.split,
            "window": {
                "col_off": col_off,
                "row_off": row_off,
                "width": width,
                "height": height,
            },
            "debug": {
                "pre_clean_nodata_count": pre_clean_nodata_count,
                "post_clean_nodata_count": post_clean_nodata_count,
                "invalid_token_count": invalid_token_count,
                "token_count": token_count,
                "invalid_token_ratio": float(invalid_token_count / max(token_count, 1)),
                "invalid_fill_method_mismatch_count": invalid_fill_method_mismatch_count,
            },
        }
        return torch.from_numpy(array), metadata

    def __getitem__(self, index: int) -> dict[str, object]:
        veg, metadata = self._assemble_window(self._window_tuple(index))
        return {
            "veg": veg,
            "periods": list(self.periods),
            "metadata": metadata,
        }

    def debug_statistics(self, max_patches: int | None = None) -> dict[str, object]:
        """Aggregate cleaning/debug statistics over deterministic patch windows."""
        windows = self.windows if max_patches is None else self.windows[:max_patches]
        fill_counts = {key: 0 for key in FILL_METHOD_LABELS}
        reason_counts = {key: 0 for key in MASK_REASON_LABELS}
        pre_clean_nodata_count = 0
        post_clean_nodata_count = 0
        invalid_token_count = 0
        token_count = 0

        for window_tuple in windows:
            veg, metadata = self._assemble_window(window_tuple)
            pre_clean_nodata_count += int(metadata["debug"]["pre_clean_nodata_count"])
            post_clean_nodata_count += int(metadata["debug"]["post_clean_nodata_count"])
            invalid_token_count += int(metadata["debug"]["invalid_token_count"])
            token_count += int(metadata["debug"]["token_count"])
            fill_values = veg[:, 9].numpy()
            reason_values = veg[:, 11].numpy()
            for value in fill_counts:
                fill_counts[value] += int(np.count_nonzero(fill_values == value))
            for value in reason_counts:
                reason_counts[value] += int(np.count_nonzero(reason_values == value))

        return {
            "pre_clean_nodata_count": pre_clean_nodata_count,
            "post_clean_nodata_count": post_clean_nodata_count,
            "invalid_token_count": invalid_token_count,
            "invalid_token_ratio": float(invalid_token_count / max(token_count, 1)),
            "fill_method": _distribution_from_counts(fill_counts, FILL_METHOD_LABELS),
            "mask_reason": _distribution_from_counts(reason_counts, MASK_REASON_LABELS),
        }


def _distribution_from_counts(
    counts: dict[int, int],
    labels: dict[int, str],
) -> dict[str, dict[str, float | int]]:
    """Build category distribution from accumulated counts."""
    total = max(sum(counts.values()), 1)
    return {
        label: {
            "count": int(counts[category]),
            "ratio": float(counts[category] / total),
        }
        for category, label in labels.items()
    }


def vegetation_collate_fn(samples: list[dict[str, object]]) -> dict[str, object]:
    """Collate same-period patch samples into the required batch dictionary."""
    if not samples:
        raise ValueError("Cannot collate an empty vegetation batch.")
    periods = samples[0]["periods"]
    if any(sample["periods"] != periods for sample in samples[1:]):
        raise ValueError("All vegetation samples in one batch must share temporal periods.")

    return {
        "veg": torch.stack([sample["veg"] for sample in samples], dim=0),
        "periods": list(periods),
        "metadata": {
            "city": samples[0]["metadata"]["city"],
            "split": samples[0]["metadata"]["split"],
            "patches": [sample["metadata"] for sample in samples],
        },
    }


def build_vegetation_dataloader(
    city: str,
    root_dir: str | Path = DEFAULT_DATA_ROOT,
    batch_size: int = 1,
    patch_size: int = 128,
    num_workers: int = 0,
    shuffle: bool = True,
    split: str = "train",
    years: Sequence[int | str] | None = None,
    periods: Sequence[str] | None = None,
    samples_per_epoch: int | None = None,
    windows: Sequence[dict[str, int]] | None = None,
    pin_memory: bool = False,
) -> DataLoader:
    """Build a DataLoader yielding clean VegetationEncoder patch batches."""
    dataset = VegetationPatchDataset(
        city=city,
        root_dir=root_dir,
        patch_size=patch_size,
        split=split,
        years=years,
        periods=periods,
        samples_per_epoch=samples_per_epoch,
        windows=windows,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=vegetation_collate_fn,
        persistent_workers=bool(num_workers > 0),
    )


def run_vegetation_dataloader_sanity_test(
    city: str = "IM",
    root_dir: str | Path = DEFAULT_DATA_ROOT,
    batch_size: int = 1,
    patch_size: int = 16,
    num_workers: int = 0,
    years: Sequence[int | str] | None = None,
    periods: Sequence[str] | None = None,
) -> None:
    """Load one vegetation batch and verify encoder-safe tensor semantics."""
    loader = build_vegetation_dataloader(
        city=city,
        root_dir=root_dir,
        batch_size=batch_size,
        patch_size=patch_size,
        num_workers=num_workers,
        shuffle=False,
        split="test",
        years=years,
        periods=periods,
    )
    batch = next(iter(loader))
    veg = batch["veg"]
    continuous = veg[:, :, :8]

    if veg.dim() != 5 or veg.shape[2] != 12:
        raise AssertionError(f"Expected [B, T, 12, H, W], got {tuple(veg.shape)}")
    if torch.any(continuous == NODATA):
        raise AssertionError("Continuous vegetation channels still contain -9999.")
    if not torch.isfinite(veg).all():
        raise AssertionError("Vegetation tensor contains NaN or inf values.")
    mismatches = [
        patch["debug"]["invalid_fill_method_mismatch_count"]
        for patch in batch["metadata"]["patches"]
    ]
    if any(mismatch != 0 for mismatch in mismatches):
        raise AssertionError("Invalid tokens were not assigned FILL_METHOD == 255.")
    invalid_representation = (
        (veg[:, :, 8] == 0)
        & (veg[:, :, 10] == 255)
        & (veg[:, :, 11] == 255)
    )
    if torch.any(veg[:, :, 9][invalid_representation] != 255):
        raise AssertionError("Final invalid-token QA representation has non-invalid FILL_METHOD.")

    from models.encoders.vegetation.encoder import VegetationEncoder

    embed_dim = 48
    encoder = VegetationEncoder(
        d_model=32,
        embed_dim=embed_dim,
        depth=1,
        num_heads=4,
        max_pixels_per_chunk=256,
    ).eval()
    with torch.no_grad():
        output = encoder(veg)
    expected_shape = (veg.shape[0], veg.shape[3], veg.shape[4], embed_dim)
    if tuple(output.shape) != expected_shape:
        raise AssertionError(f"VegetationEncoder output {tuple(output.shape)} != {expected_shape}")
    print(
        "Vegetation DataLoader sanity test passed:",
        f"veg={tuple(veg.shape)}",
        f"embedding={tuple(output.shape)}",
        f"periods={len(batch['periods'])}",
    )


if __name__ == "__main__":
    run_vegetation_dataloader_sanity_test()
