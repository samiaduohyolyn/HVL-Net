"""TerraClimate Dataset/DataLoader for climate temporal encoder inputs."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

try:
    import xarray as xr
except ModuleNotFoundError:
    xr = None


DEFAULT_DATA_ROOT = Path("data")
CLIMATE_FEATURE_ORDER = ("ppt", "tmax", "tmin", "vpd", "soil", "pet")
FILE_PATTERN = re.compile(r"^TerraClimate_([A-Za-z0-9]+)_(\d{4})(?:_.*)?\.nc$", re.IGNORECASE)
DEFAULT_NODATA_VALUES = (-9999.0, -32768.0, -2147483648.0)


def _require_xarray() -> None:
    """Raise a clear dependency error when NetCDF IO is unavailable."""
    if xr is None:
        raise ModuleNotFoundError(
            "ClimatePatchDataset requires xarray/netCDF dependencies in the active environment."
        )


@dataclass(frozen=True)
class ClimateMonthRef:
    """Reference to one monthly variable slice inside a yearly NetCDF."""

    variable: str
    period: str
    path: Path
    data_var: str
    time_index: int


@dataclass(frozen=True)
class ClimateGrid:
    """Native TerraClimate grid metadata."""

    crs: str
    x_dim: str
    y_dim: str
    width: int
    height: int
    x_values: np.ndarray
    y_values: np.ndarray


def _climate_dir(root_dir: str | Path, city: str) -> Path:
    """Return clipped TerraClimate directory for one city."""
    directory = Path(root_dir) / "terraclimate_cliped" / city
    if not directory.exists():
        raise FileNotFoundError(f"Clipped TerraClimate directory not found: {directory}")
    return directory


def _discover_year_files(root_dir: str | Path, city: str) -> dict[str, dict[int, Path]]:
    """Discover yearly NetCDF files for all required climate variables."""
    directory = _climate_dir(root_dir, city)
    files: dict[str, dict[int, Path]] = {variable: {} for variable in CLIMATE_FEATURE_ORDER}

    for path in sorted(directory.glob("*.nc")):
        match = FILE_PATTERN.match(path.name)
        if match is None:
            continue
        variable = match.group(1).lower()
        year = int(match.group(2))
        if variable not in files:
            continue
        if year in files[variable]:
            raise RuntimeError(f"Multiple {variable} NetCDF files found for {year}: {path}")
        files[variable][year] = path

    missing_variables = [variable for variable, year_files in files.items() if not year_files]
    if missing_variables:
        raise FileNotFoundError(f"Missing clipped TerraClimate variables: {missing_variables}")
    return files


def _data_variable(dataset: xr.Dataset, requested: str) -> str:
    """Resolve one climate data variable within a TerraClimate Dataset."""
    if requested in dataset.data_vars:
        return requested

    candidates = [
        name
        for name, data_array in dataset.data_vars.items()
        if name.lower() not in {"crs", "spatial_ref"} and data_array.ndim >= 2
    ]
    matching = [name for name in candidates if requested.lower() in name.lower()]
    if len(matching) == 1:
        return matching[0]
    if len(candidates) == 1:
        return candidates[0]
    raise ValueError(f"Could not resolve {requested!r} in NetCDF variables {list(dataset.data_vars)}")


def _spatial_dims(data_array: xr.DataArray) -> tuple[str, str]:
    """Return y/x spatial dimension names for a climate DataArray."""
    x_candidates = ("lon", "longitude", "x")
    y_candidates = ("lat", "latitude", "y")
    x_dim = next((name for name in x_candidates if name in data_array.dims), None)
    y_dim = next((name for name in y_candidates if name in data_array.dims), None)
    if x_dim is None or y_dim is None:
        raise ValueError(f"Could not find spatial dims in {data_array.dims}")
    return y_dim, x_dim


def _period_from_time_value(value, fallback_year: int, time_index: int) -> str:
    """Build YYYY_MM period from xarray time coordinate or index fallback."""
    try:
        timestamp = np.datetime64(value)
        year = int(str(timestamp)[:4])
        month = int(str(timestamp)[5:7])
    except Exception:
        year = fallback_year
        month = time_index + 1
    return f"{year:04d}_{month:02d}"


def _months_for_year_file(path: Path, variable: str, year: int) -> list[ClimateMonthRef]:
    """Enumerate monthly DataArray slices in one yearly NetCDF."""
    _require_xarray()
    with xr.open_dataset(path) as dataset:
        data_var = _data_variable(dataset, variable)
        data_array = dataset[data_var]
        if "time" not in data_array.dims:
            raise ValueError(f"Climate file has no monthly time dimension: {path}")
        periods = []
        for time_index in range(int(data_array.sizes["time"])):
            if "time" in data_array.coords:
                time_value = data_array["time"].isel(time=time_index).values
            else:
                time_value = None
            periods.append(
                ClimateMonthRef(
                    variable=variable,
                    period=_period_from_time_value(time_value, year, time_index),
                    path=path,
                    data_var=data_var,
                    time_index=time_index,
                )
            )
    return periods


def _normalize_period_selection(
    available_periods: Iterable[str],
    years: Sequence[int | str] | None,
    periods: Sequence[str] | None,
) -> list[str]:
    """Select temporal periods in vegetation-compatible sorted monthly order."""
    available = sorted(set(available_periods))
    if periods is not None:
        requested = [period.replace("-", "_") for period in periods]
        missing = sorted(set(requested) - set(available))
        if missing:
            raise FileNotFoundError(f"Requested climate periods not found: {missing}")
        return sorted(requested)

    if years is not None:
        requested = [
            f"{int(year):04d}_{month:02d}"
            for year in sorted({int(year) for year in years})
            for month in range(1, 13)
        ]
        missing = sorted(set(requested) - set(available))
        if missing:
            raise FileNotFoundError(f"Requested climate year periods not found: {missing}")
        return requested
    return available


def discover_climate_months(
    city: str,
    root_dir: str | Path = DEFAULT_DATA_ROOT,
    years: Sequence[int | str] | None = None,
    periods: Sequence[str] | None = None,
) -> tuple[list[str], dict[str, dict[str, ClimateMonthRef]]]:
    """Discover TerraClimate monthly references for requested variables."""
    year_files = _discover_year_files(root_dir, city)
    refs_by_variable: dict[str, dict[str, ClimateMonthRef]] = {}

    for variable, files in year_files.items():
        variable_refs: dict[str, ClimateMonthRef] = {}
        for year, path in sorted(files.items()):
            for month_ref in _months_for_year_file(path, variable, year):
                if month_ref.period in variable_refs:
                    raise RuntimeError(f"Duplicate climate period for {variable}: {month_ref.period}")
                variable_refs[month_ref.period] = month_ref
        refs_by_variable[variable] = variable_refs

    period_sets = {variable: set(refs) for variable, refs in refs_by_variable.items()}
    common_periods = set.intersection(*period_sets.values())
    missing = {
        variable: sorted(set.union(*period_sets.values()) - periods_for_variable)
        for variable, periods_for_variable in period_sets.items()
    }
    missing = {variable: values for variable, values in missing.items() if values}
    if missing:
        raise FileNotFoundError(f"Climate variables do not share complete monthly periods: {missing}")

    selected_periods = _normalize_period_selection(common_periods, years=years, periods=periods)
    return selected_periods, refs_by_variable


def _coordinate_crs(dataset: xr.Dataset, data_array: xr.DataArray) -> str:
    """Return a stable CRS/coordinate-system label for validation."""
    grid_mapping = data_array.attrs.get("grid_mapping")
    if grid_mapping and grid_mapping in dataset.variables:
        grid_attrs = dataset[grid_mapping].attrs
        return str(
            grid_attrs.get("spatial_ref")
            or grid_attrs.get("crs_wkt")
            or grid_attrs.get("epsg_code")
            or data_array.attrs.get("coordinate_system")
            or "unknown"
        )
    return str(data_array.attrs.get("coordinate_system") or dataset.attrs.get("crs") or "unknown")


def _grid_from_month_ref(month_ref: ClimateMonthRef) -> ClimateGrid:
    """Read grid metadata from one monthly reference."""
    with xr.open_dataset(month_ref.path) as dataset:
        data_array = dataset[month_ref.data_var]
        y_dim, x_dim = _spatial_dims(data_array)
        x_values = np.asarray(dataset[x_dim].values)
        y_values = np.asarray(dataset[y_dim].values)
        return ClimateGrid(
            crs=_coordinate_crs(dataset, data_array),
            x_dim=x_dim,
            y_dim=y_dim,
            width=int(data_array.sizes[x_dim]),
            height=int(data_array.sizes[y_dim]),
            x_values=x_values,
            y_values=y_values,
        )


def _coords_equal(left: np.ndarray, right: np.ndarray) -> bool:
    """Compare NetCDF coordinate arrays with numeric tolerance."""
    return left.shape == right.shape and bool(np.allclose(left, right, equal_nan=True))


def validate_climate_grid(
    periods: Sequence[str],
    refs_by_variable: dict[str, dict[str, ClimateMonthRef]],
) -> ClimateGrid:
    """Validate all climate variables/months on the same native grid."""
    if not periods:
        raise ValueError("At least one climate period is required.")
    reference = _grid_from_month_ref(refs_by_variable[CLIMATE_FEATURE_ORDER[0]][periods[0]])

    for variable in CLIMATE_FEATURE_ORDER:
        for period in periods:
            month_ref = refs_by_variable[variable][period]
            grid = _grid_from_month_ref(month_ref)
            if (
                grid.crs != reference.crs
                or grid.x_dim != reference.x_dim
                or grid.y_dim != reference.y_dim
                or grid.width != reference.width
                or grid.height != reference.height
                or not _coords_equal(grid.x_values, reference.x_values)
                or not _coords_equal(grid.y_values, reference.y_values)
            ):
                raise ValueError(f"Climate grid mismatch for {variable} {period}: {month_ref.path}")
    return reference


def _open_month_array(month_ref: ClimateMonthRef, window: tuple[int, int, int, int] | None = None):
    """Read one monthly climate slice, optionally with a native grid window."""
    with xr.open_dataset(month_ref.path) as dataset:
        data_array = dataset[month_ref.data_var].isel(time=month_ref.time_index)
        y_dim, x_dim = _spatial_dims(data_array)
        if window is not None:
            col_off, row_off, width, height = window
            data_array = data_array.isel(
                {
                    y_dim: slice(row_off, row_off + height),
                    x_dim: slice(col_off, col_off + width),
                }
            )
        values = np.asarray(data_array.values, dtype="float32")
        attrs = dict(data_array.attrs)
        encoding = dict(data_array.encoding)
    return values, attrs, encoding


def _invalid_climate_mask(
    values: np.ndarray,
    attrs: dict[str, object] | None = None,
    encoding: dict[str, object] | None = None,
) -> np.ndarray:
    """Return invalid/nodata mask for decoded climate values."""
    invalid = ~np.isfinite(values)
    nodata_candidates = list(DEFAULT_NODATA_VALUES)
    for mapping in (attrs or {}, encoding or {}):
        for key in ("_FillValue", "missing_value", "nodata"):
            candidate = mapping.get(key)
            if candidate is None:
                continue
            candidate_values = np.atleast_1d(candidate)
            for value in candidate_values:
                try:
                    nodata_candidates.append(float(value))
                except (TypeError, ValueError):
                    continue

    for nodata in nodata_candidates:
        if np.isfinite(nodata):
            invalid |= values == nodata
    return invalid


def _axis_offsets(size: int, patch_size: int) -> list[int]:
    """Return deterministic fixed-size patch offsets for one axis."""
    if patch_size > size:
        raise ValueError(f"patch_size={patch_size} exceeds climate axis size={size}")
    offsets = list(range(0, size - patch_size + 1, patch_size))
    last = size - patch_size
    if offsets[-1] != last:
        offsets.append(last)
    return offsets


def _deterministic_windows(grid: ClimateGrid, patch_size: int) -> list[tuple[int, int, int, int]]:
    """Tile the native climate grid with deterministic crop windows."""
    return [
        (col_off, row_off, patch_size, patch_size)
        for row_off in _axis_offsets(grid.height, patch_size)
        for col_off in _axis_offsets(grid.width, patch_size)
    ]


def _external_windows(
    grid: ClimateGrid,
    windows: Sequence[dict[str, int]],
) -> list[tuple[int, int, int, int]]:
    """Validate row/column sliding windows against the native climate grid."""
    normalized: list[tuple[int, int, int, int]] = []
    required = {"row_off", "col_off", "height", "width"}
    for window in windows:
        if not required.issubset(window):
            raise ValueError(f"Climate window is missing keys {sorted(required - set(window))}.")
        row_off = int(window["row_off"])
        col_off = int(window["col_off"])
        height = int(window["height"])
        width = int(window["width"])
        if row_off < 0 or col_off < 0 or height <= 0 or width <= 0:
            raise ValueError(f"Invalid climate window: {window}")
        if row_off + height > grid.height or col_off + width > grid.width:
            raise ValueError(f"Climate window exceeds grid {grid.height}x{grid.width}: {window}")
        normalized.append((col_off, row_off, width, height))
    if not normalized:
        raise ValueError("At least one climate window is required.")
    return normalized


def _stats_from_sums(count: int, total: float, total_squares: float) -> dict[str, float]:
    """Convert streaming moments to finite mean/std."""
    if count <= 0:
        raise ValueError("Cannot compute normalization stats from zero valid climate values.")
    mean = total / count
    variance = max(total_squares / count - mean * mean, 0.0)
    std = float(np.sqrt(variance))
    if not np.isfinite(std) or std <= 0.0:
        std = 1.0
    return {"mean": float(mean), "std": float(std)}


def compute_climate_normalization_stats(
    periods: Sequence[str],
    refs_by_variable: dict[str, dict[str, ClimateMonthRef]],
) -> dict[str, dict[str, float]]:
    """Compute per-variable train-period normalization stats with streaming moments."""
    stats: dict[str, dict[str, float]] = {}
    for variable in CLIMATE_FEATURE_ORDER:
        count = 0
        total = 0.0
        total_squares = 0.0
        for period in periods:
            values, attrs, encoding = _open_month_array(refs_by_variable[variable][period])
            valid = ~_invalid_climate_mask(values, attrs=attrs, encoding=encoding)
            if not valid.any():
                continue
            valid_values = values[valid].astype("float64", copy=False)
            count += int(valid_values.size)
            total += float(valid_values.sum())
            total_squares += float(np.square(valid_values).sum())
        stats[variable] = _stats_from_sums(count, total, total_squares)
    return stats


def _validate_normalization_stats(
    stats: dict[str, dict[str, float]],
) -> dict[str, dict[str, float]]:
    """Validate and sanitize user-provided normalization statistics."""
    validated: dict[str, dict[str, float]] = {}
    for variable in CLIMATE_FEATURE_ORDER:
        if variable not in stats:
            raise ValueError(f"Missing normalization stats for climate variable {variable!r}")
        mean = float(stats[variable]["mean"])
        std = float(stats[variable]["std"])
        if not np.isfinite(mean):
            raise ValueError(f"Non-finite climate mean for {variable}: {mean}")
        if not np.isfinite(std) or std <= 0.0:
            std = 1.0
        validated[variable] = {"mean": mean, "std": std}
    return validated


def _normalize_month(
    values: np.ndarray,
    attrs: dict[str, object],
    encoding: dict[str, object],
    stats: dict[str, float],
) -> np.ndarray:
    """Normalize one variable/month patch and zero invalid values."""
    invalid = _invalid_climate_mask(values, attrs=attrs, encoding=encoding)
    normalized = (values.astype("float32", copy=False) - stats["mean"]) / stats["std"]
    normalized[invalid] = 0.0
    return np.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0).astype("float32")


def _load_normalized_climate_stack(
    periods: Sequence[str],
    refs_by_variable: dict[str, dict[str, ClimateMonthRef]],
    normalization_stats: dict[str, dict[str, float]],
) -> np.ndarray:
    """Load selected TerraClimate months once as [T, C, H, W].

    TerraClimate is low resolution compared with Sentinel-2. Keeping the
    normalized climate stack in memory avoids repeatedly opening NetCDF/HDF
    files for every random training patch, which is slow and can trigger
    backend HDF errors on Windows.
    """
    climate, _validity = _load_normalized_climate_stack_with_validity(
        periods=periods,
        refs_by_variable=refs_by_variable,
        normalization_stats=normalization_stats,
    )
    return climate


def _load_normalized_climate_stack_with_validity(
    periods: Sequence[str],
    refs_by_variable: dict[str, dict[str, ClimateMonthRef]],
    normalization_stats: dict[str, dict[str, float]],
) -> tuple[np.ndarray, np.ndarray]:
    """Load normalized climate values and the corresponding raw-data validity.

    Invalid climate values are zero-filled for model input, so validity cannot
    be reconstructed from the normalized tensor.  Keeping the raw validity as
    a separate boolean stack lets evaluation define a process-clean domain without
    treating a legitimate normalized zero as missing data.
    """
    months: list[np.ndarray] = []
    validity_months: list[np.ndarray] = []
    for period in periods:
        variables: list[np.ndarray] = []
        validity_variables: list[np.ndarray] = []
        for variable in CLIMATE_FEATURE_ORDER:
            values, attrs, encoding = _open_month_array(refs_by_variable[variable][period])
            invalid = _invalid_climate_mask(values, attrs=attrs, encoding=encoding)
            variables.append(
                _normalize_month(
                    values,
                    attrs=attrs,
                    encoding=encoding,
                    stats=normalization_stats[variable],
                )
            )
            validity_variables.append(~invalid)
        months.append(np.stack(variables, axis=0))
        validity_months.append(np.stack(validity_variables, axis=0))
    climate = np.ascontiguousarray(np.stack(months, axis=0).astype("float32", copy=False))
    validity = np.ascontiguousarray(np.stack(validity_months, axis=0).astype(bool, copy=False))
    return climate, validity


class ClimatePatchDataset(Dataset):
    """Native-resolution TerraClimate patch Dataset for ClimateEncoder.

    Training split computes per-variable normalization stats from the selected
    training periods if stats are not passed. Validation/test splits require
    precomputed stats to prevent accidental evaluation-set statistics leakage.
    """

    def __init__(
        self,
        city: str,
        root_dir: str | Path = DEFAULT_DATA_ROOT,
        patch_size: int = 16,
        split: str = "train",
        years: Sequence[int | str] | None = None,
        periods: Sequence[str] | None = None,
        normalization_stats: dict[str, dict[str, float]] | None = None,
        samples_per_epoch: int | None = None,
        windows: Sequence[dict[str, int]] | None = None,
    ) -> None:
        super().__init__()
        _require_xarray()
        if patch_size <= 0:
            raise ValueError("patch_size must be positive.")

        self.city = city
        self.root_dir = Path(root_dir)
        self.patch_size = int(patch_size)
        self.split = split.lower()
        self.training_split = self.split in {"train", "training"}
        self.random_crop = self.training_split and windows is None
        self.periods, self.refs_by_variable = discover_climate_months(
            city=city,
            root_dir=self.root_dir,
            years=years,
            periods=periods,
        )
        self.grid = validate_climate_grid(self.periods, self.refs_by_variable)
        self.windows = (
            _external_windows(self.grid, windows)
            if windows is not None
            else _deterministic_windows(self.grid, self.patch_size)
        )
        self.samples_per_epoch = samples_per_epoch or len(self.windows)
        if self.samples_per_epoch <= 0:
            raise ValueError("samples_per_epoch must be positive.")

        if normalization_stats is None:
            if not self.training_split:
                raise ValueError(
                    "Validation/test ClimatePatchDataset requires training normalization_stats."
                )
            normalization_stats = compute_climate_normalization_stats(
                self.periods,
                self.refs_by_variable,
            )
        self.normalization_stats = _validate_normalization_stats(normalization_stats)
        self._climate_stack, self._climate_validity_stack = _load_normalized_climate_stack_with_validity(
            periods=self.periods,
            refs_by_variable=self.refs_by_variable,
            normalization_stats=self.normalization_stats,
        )
        expected_shape = (
            len(self.periods),
            len(CLIMATE_FEATURE_ORDER),
            int(self.grid.height),
            int(self.grid.width),
        )
        if self._climate_stack.shape != expected_shape:
            raise ValueError(
                f"Climate stack shape {self._climate_stack.shape} does not match expected "
                f"{expected_shape}."
            )
        if self._climate_validity_stack.shape != expected_shape:
            raise ValueError(
                f"Climate validity stack shape {self._climate_validity_stack.shape} does not match "
                f"expected {expected_shape}."
            )

    def __len__(self) -> int:
        return self.samples_per_epoch if self.random_crop else len(self.windows)

    def _window_tuple(self, index: int) -> tuple[int, int, int, int]:
        """Choose one random or deterministic climate crop window."""
        if not self.random_crop:
            return self.windows[index]
        col_off = random.randint(0, self.grid.width - self.patch_size)
        row_off = random.randint(0, self.grid.height - self.patch_size)
        return (col_off, row_off, self.patch_size, self.patch_size)

    def _read_window(self, window: tuple[int, int, int, int]) -> Tensor:
        """Read all selected months/variables for one normalized climate patch."""
        col_off, row_off, width, height = window
        patch = self._climate_stack[
            :,
            :,
            row_off : row_off + height,
            col_off : col_off + width,
        ]
        return torch.from_numpy(patch)

    def _read_validity_window(self, window: tuple[int, int, int, int]) -> Tensor:
        """Read raw climate-observation validity for one climate patch."""
        col_off, row_off, width, height = window
        patch = self._climate_validity_stack[
            :,
            :,
            row_off : row_off + height,
            col_off : col_off + width,
        ]
        return torch.from_numpy(patch)

    def __getitem__(self, index: int) -> dict[str, object]:
        col_off, row_off, width, height = self._window_tuple(index)
        climate = self._read_window((col_off, row_off, width, height))
        valid_mask = self._read_validity_window((col_off, row_off, width, height))
        return {
            "climate": climate,
            "valid_mask": valid_mask,
            "periods": list(self.periods),
            "metadata": {
                "city": self.city,
                "split": self.split,
                "window": {
                    "col_off": col_off,
                    "row_off": row_off,
                    "width": width,
                    "height": height,
                },
                "feature_order": list(CLIMATE_FEATURE_ORDER),
                "normalization": self.normalization_stats,
            },
        }


def climate_collate_fn(samples: list[dict[str, object]]) -> dict[str, object]:
    """Collate climate patches with shared temporal order."""
    if not samples:
        raise ValueError("Cannot collate an empty climate batch.")
    periods = samples[0]["periods"]
    if any(sample["periods"] != periods for sample in samples[1:]):
        raise ValueError("All climate samples in one batch must share periods.")
    batch = {
        "climate": torch.stack([sample["climate"] for sample in samples], dim=0),
        "periods": list(periods),
        "metadata": {
            "city": samples[0]["metadata"]["city"],
            "split": samples[0]["metadata"]["split"],
            "feature_order": list(CLIMATE_FEATURE_ORDER),
            "normalization": samples[0]["metadata"]["normalization"],
            "patches": [sample["metadata"] for sample in samples],
        },
    }
    if all("valid_mask" in sample for sample in samples):
        batch["valid_mask"] = torch.stack([sample["valid_mask"] for sample in samples], dim=0)
    return batch


def build_climate_dataloader(
    city: str,
    root_dir: str | Path = DEFAULT_DATA_ROOT,
    batch_size: int = 1,
    patch_size: int = 16,
    num_workers: int = 0,
    shuffle: bool = True,
    split: str = "train",
    years: Sequence[int | str] | None = None,
    periods: Sequence[str] | None = None,
    normalization_stats: dict[str, dict[str, float]] | None = None,
    samples_per_epoch: int | None = None,
    windows: Sequence[dict[str, int]] | None = None,
    pin_memory: bool = False,
) -> DataLoader:
    """Build a normalized native-resolution ClimateEncoder DataLoader."""
    dataset = ClimatePatchDataset(
        city=city,
        root_dir=root_dir,
        patch_size=patch_size,
        split=split,
        years=years,
        periods=periods,
        normalization_stats=normalization_stats,
        samples_per_epoch=samples_per_epoch,
        windows=windows,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=climate_collate_fn,
        persistent_workers=bool(num_workers > 0),
    )


def _stats_summary(stats: dict[str, dict[str, float]]) -> str:
    """Format compact normalization stats for sanity-test output."""
    return ", ".join(
        f"{variable}(mean={stats[variable]['mean']:.4f},std={stats[variable]['std']:.4f})"
        for variable in CLIMATE_FEATURE_ORDER
    )


def run_climate_dataloader_sanity_test(
    city: str = "IM",
    root_dir: str | Path = DEFAULT_DATA_ROOT,
    batch_size: int = 1,
    patch_size: int = 16,
    num_workers: int = 0,
    years: Sequence[int | str] | None = None,
    periods: Sequence[str] | None = None,
) -> None:
    """Load one climate batch and verify ClimateEncoder compatibility."""
    loader = build_climate_dataloader(
        city=city,
        root_dir=root_dir,
        batch_size=batch_size,
        patch_size=patch_size,
        num_workers=num_workers,
        shuffle=False,
        split="train",
        years=years,
        periods=periods,
        samples_per_epoch=max(batch_size, 1),
    )
    batch = next(iter(loader))
    climate = batch["climate"]
    if climate.dim() != 5 or climate.shape[2] != len(CLIMATE_FEATURE_ORDER):
        raise AssertionError(f"Expected [B, T, 6, H, W], got {tuple(climate.shape)}")
    if not torch.isfinite(climate).all():
        raise AssertionError("Climate tensor contains NaN or inf values.")
    for nodata in DEFAULT_NODATA_VALUES:
        if torch.any(climate == nodata):
            raise AssertionError(f"Climate tensor still contains nodata value {nodata}.")

    from models.encoders.climate.encoder import ClimateEncoder

    embed_dim = 48
    encoder = ClimateEncoder(
        d_model=32,
        embed_dim=embed_dim,
        depth=1,
        num_heads=4,
        max_pixels_per_chunk=256,
    ).eval()
    with torch.no_grad():
        embedding = encoder(climate)
    expected_shape = (climate.shape[0], climate.shape[3], climate.shape[4], embed_dim)
    if tuple(embedding.shape) != expected_shape:
        raise AssertionError(f"ClimateEncoder output {tuple(embedding.shape)} != {expected_shape}")

    print("Climate DataLoader sanity test passed:")
    print(f"  climate tensor: {tuple(climate.shape)}")
    print(f"  embedding: {tuple(embedding.shape)}")
    print(f"  periods: {len(batch['periods'])}")
    print(f"  normalization: {_stats_summary(batch['metadata']['normalization'])}")


if __name__ == "__main__":
    run_climate_dataloader_sanity_test()
