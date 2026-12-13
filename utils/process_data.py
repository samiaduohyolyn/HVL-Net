# -*- coding: utf-8 -*-
"""Process local project datasets after download.

This is the only local processing script in the project. It clips local
TerraClimate NetCDF files to the project AOI and builds ecological Sentinel-2
vegetation time series while preserving original observations, semantic masks,
and reconstruction uncertainty.
"""

from __future__ import annotations

import argparse
import re
import sys
import traceback
import warnings
from pathlib import Path
from typing import NamedTuple

from tqdm import tqdm

try:
    import geopandas as gpd
except ModuleNotFoundError:
    gpd = None

try:
    import numpy as np
except ModuleNotFoundError:
    np = None

try:
    import rasterio
    import rasterio.features
    import rasterio.windows
    from rasterio.errors import RasterioIOError
except ModuleNotFoundError:
    rasterio = None
    RasterioIOError = Exception

try:
    import rioxarray  # noqa: F401
    import xarray as xr
except ModuleNotFoundError:
    xr = None



# -----------------------------
# Project processing configuration
# -----------------------------

DEFAULT_CITY = "IM"
EXPORT_CRS = "EPSG:4326"

DATA_DIR = Path("data")
BOUNDARY_DIR = DATA_DIR / "boundary"
TERRACLIMATE_INPUT_DIR = DATA_DIR / "terraclimate"
TERRACLIMATE_OUTPUT_DIR = DATA_DIR / "terraclimate_cliped"
VEGETATION_INPUT_DIR = DATA_DIR / "ndvi_evi"
VEGETATION_FILLED_DIR = DATA_DIR / "ndvi_evi_filled"
VEGETATION_GAPMASK_DIR = DATA_DIR / "ndvi_evi_gapmask"
ECOTONE_PRIOR_INPUT_DIR = DATA_DIR / "ECo-geo"
ECOTONE_PRIOR_OUTPUT_DIR = DATA_DIR / "ECo-geo_cliped"
ECOTONE_PRIOR_SHAPEFILE = "ECO-geo.shp"

VEGETATION_PATTERN = re.compile(
    r"S2_NDVI_EVI_(?:V(\d+)_)?(\d{4})_(\d{2})_.*\.tif$",
    re.IGNORECASE,
)
RASTER_BLOCK_SIZE = 256
OUTPUT_NODATA = -9999.0
MAX_LINEAR_GAP_MONTHS = 2
MAX_RECONSTRUCTION_GAP_MONTHS = 4
OUTPUT_SCALE_LABEL = "500M"
DATASET_VERSION = "V2"
CLIMATE_VARIABLES = ("ppt", "tmax", "tmin", "vpd", "soil", "pet")
CLIMATE_TOP_K = 5
CLIMATE_REGULARIZATION = 1e-6
CLOUD_RECONSTRUCTABLE_REASONS = (1, 2)
FILL_ORIGINAL = 0
FILL_LINEAR = 1
FILL_CLIMATE = 2
FILL_INVALID = 255
MASK_OUTSIDE_AOI = 255
SPATIAL_CONSISTENCY_KERNEL = 5
SPATIAL_MIN_VALID_NEIGHBORS = 5
SPATIAL_MIN_DEVIATION = 0.10
SPATIAL_MAD_MULTIPLIER = 3.0
REGION_ID_CANDIDATES = (
    "NAME",
    "Name",
    "name",
    "REGION",
    "Region",
    "region",
    "TYPE",
    "Type",
    "type",
    "ZONE",
    "Zone",
    "zone",
    "Class",
    "CLASS",
    "class",
    "ID",
    "Id",
    "id",
)


class VegetationBandIndices(NamedTuple):
    """Band indices for monthly Sentinel-2 ecological vegetation exports."""

    ndvi: int
    evi: int
    valid_obs_count: int | None
    mask_reason: int | None


def require_dependencies(*names: str) -> None:
    """Raise a clear error when optional geospatial dependencies are missing."""
    missing = []
    if "geopandas" in names and gpd is None:
        missing.append("geopandas")
    if "numpy" in names and np is None:
        missing.append("numpy")
    if "rasterio" in names and rasterio is None:
        missing.append("rasterio")
    if "xarray" in names and xr is None:
        missing.append("xarray/rioxarray")

    if missing:
        raise ModuleNotFoundError(
            "Missing required processing dependencies: "
            f"{', '.join(missing)}. Install requirements.txt in the active environment."
        )


def normalize_city(city: str | None = DEFAULT_CITY) -> str:
    """Normalize a boundary city/region code such as IM, GX, QH, or XJ."""
    if city is None:
        city = DEFAULT_CITY
    city = city.strip().upper()
    if not city:
        raise ValueError("city must be a non-empty boundary code")
    return city


def available_city_codes() -> list[str]:
    """Return available boundary city codes from data/boundary."""
    if not BOUNDARY_DIR.exists():
        raise FileNotFoundError(f"Boundary directory not found: {BOUNDARY_DIR}")

    geojson_files = sorted(BOUNDARY_DIR.glob("*_City.geojson"))
    if not geojson_files:
        raise FileNotFoundError(f"No GeoJSON files found in {BOUNDARY_DIR}")

    return [path.stem.replace("_City", "") for path in geojson_files]


def boundary_path_for_city(city: str | None = DEFAULT_CITY) -> Path:
    """Resolve boundary GeoJSON by city/region code."""
    city = normalize_city(city)
    boundary_path = BOUNDARY_DIR / f"{city}_City.geojson"
    if not boundary_path.exists():
        raise FileNotFoundError(
            f"Boundary file not found for city code '{city}': {boundary_path}. "
            f"Available city codes: {', '.join(available_city_codes())}"
        )
    return boundary_path


def read_boundary_file(boundary_path: Path) -> gpd.GeoDataFrame:
    """Read one boundary file as an EPSG:4326 GeoDataFrame."""
    require_dependencies("geopandas")
    if not boundary_path.exists():
        raise FileNotFoundError(f"Boundary GeoJSON not found: {boundary_path}")

    gdf = gpd.read_file(boundary_path)
    if gdf.empty:
        raise ValueError(f"Boundary GeoJSON has no features: {boundary_path}")

    if gdf.crs is None:
        gdf = gdf.set_crs(EXPORT_CRS)
    else:
        gdf = gdf.to_crs(EXPORT_CRS)

    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    if gdf.empty:
        raise ValueError(f"Boundary GeoJSON has no valid geometries: {boundary_path}")

    return gdf


def load_aoi_by_city(city: str | None = DEFAULT_CITY) -> gpd.GeoDataFrame:
    """Load all features from data/boundary/{CITY}_City.geojson."""
    city = normalize_city(city)
    boundary_path = boundary_path_for_city(city)
    gdf = read_boundary_file(boundary_path)
    gdf["source_boundary"] = boundary_path.name
    return gdf


def find_spatial_dim(dataset: xr.Dataset, names: tuple[str, ...]) -> str:
    """Find spatial dimension/coordinate name in an xarray dataset."""
    for name in names:
        if name in dataset.dims or name in dataset.coords:
            return name

    available = sorted(set(dataset.dims) | set(dataset.coords))
    raise ValueError(
        f"Could not find any spatial coordinate from {names}. "
        f"Available dimensions/coordinates: {available}"
    )


def coordinate_is_ascending(dataset: xr.Dataset, coord_name: str) -> bool:
    """Check whether a one-dimensional coordinate is ascending."""
    coord = dataset[coord_name]
    if coord.size < 2:
        return True

    first = float(coord.isel({coord.dims[0]: 0}).values)
    last = float(coord.isel({coord.dims[0]: -1}).values)
    return first <= last


def subset_by_aoi_bounds(
    dataset: xr.Dataset,
    aoi_gdf: gpd.GeoDataFrame,
    lon_name: str,
    lat_name: str,
) -> xr.Dataset:
    """Subset dataset by AOI bounds before exact geometry clipping."""
    minx, miny, maxx, maxy = aoi_gdf.total_bounds

    margin = 0.25
    minx -= margin
    miny -= margin
    maxx += margin
    maxy += margin

    lon_slice = (
        slice(minx, maxx)
        if coordinate_is_ascending(dataset, lon_name)
        else slice(maxx, minx)
    )
    lat_slice = (
        slice(miny, maxy)
        if coordinate_is_ascending(dataset, lat_name)
        else slice(maxy, miny)
    )

    return dataset.sel({lon_name: lon_slice, lat_name: lat_slice})


def open_netcdf_dataset(input_path: Path) -> xr.Dataset:
    """Open NetCDF with common engines and report clear errors."""
    require_dependencies("xarray")
    errors: list[str] = []

    for engine in ("netcdf4", "h5netcdf", "scipy", None):
        try:
            if engine is None:
                return xr.open_dataset(input_path)
            return xr.open_dataset(input_path, engine=engine)
        except Exception as exc:
            engine_name = engine or "auto"
            errors.append(f"{engine_name}: {exc}")

    joined_errors = "\n".join(errors)
    raise RuntimeError(f"Could not open NetCDF file {input_path}:\n{joined_errors}")


def terraclimate_output_path(input_path: Path, output_dir: Path, city: str) -> Path:
    """Build clipped TerraClimate output path with a city-code suffix."""
    suffix = input_path.suffix
    stem = input_path.stem
    city_suffix = f"_{city}"
    if stem.endswith(city_suffix):
        return output_dir / f"{stem}{suffix}"
    return output_dir / f"{stem}{city_suffix}{suffix}"


def terraclimate_input_dir_for_city(city: str) -> Path:
    """Return TerraClimate input directory for a city, with shared-root fallback."""
    city_input_dir = TERRACLIMATE_INPUT_DIR / city
    if city_input_dir.exists() and any(city_input_dir.glob("*.nc")):
        return city_input_dir
    return TERRACLIMATE_INPUT_DIR


def clip_netcdf_to_aoi(
    input_path: Path,
    output_path: Path,
    aoi_gdf: gpd.GeoDataFrame,
    overwrite: bool = False,
) -> None:
    """Clip one TerraClimate NetCDF file to AOI and save as NetCDF."""
    if output_path.exists() and output_path.stat().st_size > 0 and not overwrite:
        return

    dataset = open_netcdf_dataset(input_path)

    try:
        lon_name = find_spatial_dim(dataset, ("lon", "longitude", "x"))
        lat_name = find_spatial_dim(dataset, ("lat", "latitude", "y"))

        subset = subset_by_aoi_bounds(dataset, aoi_gdf, lon_name, lat_name)
        if subset.sizes.get(lon_name, 0) == 0 or subset.sizes.get(lat_name, 0) == 0:
            raise ValueError(f"AOI bounds do not intersect {input_path}")

        subset = subset.rio.set_spatial_dims(x_dim=lon_name, y_dim=lat_name)
        subset = subset.rio.write_crs(EXPORT_CRS, inplace=False)

        geometries = [geometry.__geo_interface__ for geometry in aoi_gdf.geometry]
        clipped = subset.rio.clip(
            geometries,
            aoi_gdf.crs,
            drop=True,
            all_touched=True,
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        clipped.to_netcdf(output_path)
        clipped.close()
        subset.close()

    finally:
        dataset.close()



# -----------------------------
# Fill the NDVI/EVI gaps monthly
# -----------------------------


def discover_monthly_vegetation_files(input_dir: Path) -> list[tuple[str, Path]]:
    """Discover monthly two-band NDVI/EVI GeoTIFFs exported from GEE."""
    if not input_dir.exists():
        tqdm.write(f"No vegetation input directory found: {input_dir}")
        return []

    grouped: dict[str, list[tuple[int, Path]]] = {}
    for path in sorted(input_dir.rglob("*.tif")):
        match = VEGETATION_PATTERN.match(path.name)
        if not match:
            continue

        version = int(match.group(1) or 0)
        period = f"{match.group(2)}_{match.group(3)}"
        grouped.setdefault(period, []).append((version, path))

    monthly_files: list[tuple[str, Path]] = []
    for period, candidates in sorted(grouped.items()):
        max_version = max(version for version, _ in candidates)
        selected_paths = [path for version, path in candidates if version == max_version]
        if len(selected_paths) > 1:
            raise RuntimeError(
                f"Multiple GeoTIFF files found for {period} at version V{max_version}. "
                "Mosaic shards first or increase FILE_DIMENSIONS."
            )
        if len(candidates) > 1:
            tqdm.write(
                f"Using {selected_paths[0].name} for {period}; "
                f"ignored {len(candidates) - 1} older version file(s)."
            )
        monthly_files.append((period, selected_paths[0]))

    return monthly_files


def valid_raster_values(
    data: np.ndarray,
    nodata: float | int | None,
    internal_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Return boolean mask for finite, non-nodata raster values."""
    valid = np.isfinite(data)
    if internal_mask is not None:
        valid &= internal_mask > 0
    if nodata is not None and np.isfinite(nodata):
        valid &= data != nodata
    return valid


def normalize_band_name(name: str | None) -> str:
    """Normalize a raster band description for robust lookup."""
    if not name:
        return ""
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


def band_index_by_name(dataset, candidates: tuple[str, ...]) -> int | None:
    """Find a one-based band index from raster band descriptions."""
    normalized_candidates = {normalize_band_name(candidate) for candidate in candidates}
    for index, description in enumerate(dataset.descriptions or (), start=1):
        if normalize_band_name(description) in normalized_candidates:
            return index
    return None


def vegetation_band_indices(dataset) -> VegetationBandIndices:
    """Resolve vegetation, observation-count, and semantic-mask bands.

    New ecological exports are expected to contain:
    NDVI_median, EVI_median, VALID_OBS_COUNT, MASK_REASON.

    A fallback is kept for older two/six-band exports so the script fails less
    abruptly when legacy files are still present.
    """
    ndvi_index = band_index_by_name(dataset, ("NDVI_median", "NDVI"))
    evi_index = band_index_by_name(dataset, ("EVI_median", "EVI"))
    valid_count_index = band_index_by_name(dataset, ("VALID_OBS_COUNT", "valid_count"))
    mask_reason_index = band_index_by_name(dataset, ("MASK_REASON",))

    if ndvi_index is None:
        ndvi_index = 1
    if evi_index is None:
        evi_index = 5 if dataset.count >= 10 else 2
    if valid_count_index is None and dataset.count >= 10:
        valid_count_index = 9
    if mask_reason_index is None and dataset.count >= 10:
        mask_reason_index = 10

    if dataset.count < max(ndvi_index, evi_index):
        raise ValueError(
            f"Could not resolve NDVI/EVI bands in {dataset.name}. "
            f"Band descriptions: {dataset.descriptions}"
        )

    return VegetationBandIndices(
        ndvi=ndvi_index,
        evi=evi_index,
        valid_obs_count=valid_count_index if valid_count_index and valid_count_index <= dataset.count else None,
        mask_reason=mask_reason_index if mask_reason_index and mask_reason_index <= dataset.count else None,
    )


def read_semantic_mask_reason(
    dataset,
    band_index: int | None,
    window,
    fallback_valid: np.ndarray,
    inside_aoi: np.ndarray | None,
) -> np.ndarray:
    """Read MASK_REASON or derive a conservative cloud/missing mask for legacy exports."""
    if band_index is None:
        mask_reason = np.where(fallback_valid, 0, 1).astype("uint8")
    else:
        data = dataset.read(band_index, window=window).astype("float32")
        internal_mask = dataset.read_masks(band_index, window=window)
        finite = np.isfinite(data) & (internal_mask > 0)
        mask_reason = np.where(finite, np.rint(data), MASK_OUTSIDE_AOI).astype("uint16")
        mask_reason = np.where(mask_reason > MASK_OUTSIDE_AOI, 5, mask_reason)
        mask_reason = mask_reason.astype("uint8")

    if inside_aoi is not None:
        mask_reason = np.where(inside_aoi, mask_reason, MASK_OUTSIDE_AOI).astype("uint8")

    return mask_reason


def read_valid_obs_count(
    dataset,
    band_index: int | None,
    window,
    fallback_valid: np.ndarray,
    inside_aoi: np.ndarray | None,
) -> np.ndarray:
    """Read VALID_OBS_COUNT as uint8, reserving 255 for outside AOI."""
    if band_index is None:
        count = fallback_valid.astype("uint8")
    else:
        data = dataset.read(band_index, window=window).astype("float32")
        internal_mask = dataset.read_masks(band_index, window=window)
        finite = np.isfinite(data) & (internal_mask > 0)
        count = np.where(finite, np.rint(data), 0)
        count = np.clip(count, 0, 254).astype("uint8")

    if inside_aoi is not None:
        count = np.where(inside_aoi, count, MASK_OUTSIDE_AOI).astype("uint8")

    return count


def parse_year_month(period: str) -> tuple[int, int]:
    """Parse a YYYY_MM period string."""
    year_text, month_text = period.split("_")
    return int(year_text), int(month_text)


def climate_file_for_variable(city: str, variable: str, year: int) -> Path | None:
    """Find one clipped TerraClimate NetCDF file for city/variable/year."""
    climate_dir = TERRACLIMATE_OUTPUT_DIR / city
    if not climate_dir.exists():
        return None

    exact_path = climate_dir / f"TerraClimate_{variable}_{year}_{city}.nc"
    if exact_path.exists():
        return exact_path

    matches = sorted(climate_dir.glob(f"TerraClimate_{variable}_{year}*.nc"))
    return matches[0] if matches else None


def climate_data_variable(dataset: xr.Dataset, variable: str) -> str:
    """Select the TerraClimate data variable from a NetCDF dataset."""
    if variable in dataset.data_vars:
        return variable

    candidates = [
        name
        for name, data_array in dataset.data_vars.items()
        if name.lower() not in {"crs", "spatial_ref"} and data_array.ndim > 0
    ]
    for name in candidates:
        if variable.lower() in name.lower():
            return name

    if len(candidates) == 1:
        return candidates[0]

    raise ValueError(
        f"Could not identify variable '{variable}' in dataset variables: "
        f"{list(dataset.data_vars)}"
    )


def climate_monthly_series(input_path: Path, variable: str, year: int) -> dict[tuple[int, int], float]:
    """Read AOI-mean monthly climate values from one TerraClimate NetCDF file."""
    dataset = open_netcdf_dataset(input_path)

    try:
        variable_name = climate_data_variable(dataset, variable)
        data_array = dataset[variable_name]

        time_dim = "time" if "time" in data_array.dims else None
        spatial_dims = [dim for dim in data_array.dims if dim != time_dim]
        if spatial_dims:
            data_array = data_array.mean(dim=spatial_dims, skipna=True)

        result: dict[tuple[int, int], float] = {}
        if time_dim is None:
            value = float(data_array.values)
            if np.isfinite(value):
                result[(year, 1)] = value
            return result

        time_size = int(data_array.sizes[time_dim])
        for time_index in range(time_size):
            value = float(data_array.isel({time_dim: time_index}).values)
            if not np.isfinite(value):
                continue

            if time_dim in data_array.coords:
                time_value = data_array[time_dim].isel({time_dim: time_index})
                try:
                    value_year = int(time_value.dt.year.values)
                    value_month = int(time_value.dt.month.values)
                except Exception:
                    value_year = year
                    value_month = time_index + 1
            else:
                value_year = year
                value_month = time_index + 1

            result[(value_year, value_month)] = value

        return result

    finally:
        dataset.close()


def load_climate_feature_matrix(city: str, periods: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Load standardized-ready monthly climate vectors for the requested periods."""
    require_dependencies("numpy", "xarray")
    city = normalize_city(city)
    period_index = {parse_year_month(period): index for index, period in enumerate(periods)}
    features = np.full((len(periods), len(CLIMATE_VARIABLES)), np.nan, dtype="float32")
    years = sorted({year for year, _ in period_index})

    for variable_index, variable in enumerate(CLIMATE_VARIABLES):
        for year in years:
            input_path = climate_file_for_variable(city, variable, year)
            if input_path is None:
                continue

            for year_month, value in climate_monthly_series(input_path, variable, year).items():
                target_index = period_index.get(year_month)
                if target_index is not None:
                    features[target_index, variable_index] = value

    valid = np.isfinite(features).all(axis=1)
    return features, valid


def standardize_climate_features(
    features: np.ndarray,
    valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Standardize climate features and compute valid rows."""
    standardized = np.full_like(features, np.nan, dtype="float32")
    valid_features = features[valid]

    if valid_features.shape[0] == 0:
        return standardized, valid

    mean = np.nanmean(valid_features, axis=0)
    std = np.nanstd(valid_features, axis=0)
    std = np.where(std <= 0, 1.0, std)
    standardized[valid] = (features[valid] - mean) / std
    valid = valid & np.isfinite(standardized).all(axis=1)
    return standardized, valid


def climate_inverse_covariance(
    standardized_features: np.ndarray,
    valid: np.ndarray,
) -> np.ndarray:
    """Compute regularized inverse covariance for standardized climate vectors."""
    feature_count = standardized_features.shape[1]
    valid_features = standardized_features[valid]

    if valid_features.shape[0] < 2:
        return np.eye(feature_count, dtype="float32")

    covariance = np.cov(valid_features, rowvar=False)
    covariance = np.atleast_2d(covariance).astype("float32")
    covariance += CLIMATE_REGULARIZATION * np.eye(feature_count, dtype="float32")
    return np.linalg.pinv(covariance).astype("float32")


def climate_mahalanobis_distances(
    standardized_features: np.ndarray,
    valid: np.ndarray,
    inverse_covariance: np.ndarray,
) -> np.ndarray:
    """Compute pairwise Mahalanobis distances between monthly climate vectors."""
    time_count = standardized_features.shape[0]
    distances = np.full((time_count, time_count), np.inf, dtype="float32")
    valid_indices = np.where(valid)[0]

    for target_index in valid_indices:
        difference = standardized_features[valid_indices] - standardized_features[target_index]
        distance_squared = np.einsum(
            "ij,jk,ik->i",
            difference,
            inverse_covariance,
            difference,
        )
        distance_squared = np.maximum(distance_squared, 0.0)
        distances[target_index, valid_indices] = np.sqrt(distance_squared).astype("float32")
        distances[target_index, target_index] = np.inf

    return distances


def load_climate_similarity_model(city: str, periods: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Build climate-valid flags and Mahalanobis distances for all periods."""
    features, valid = load_climate_feature_matrix(city, periods)
    standardized, valid = standardize_climate_features(features, valid)
    inverse_covariance = climate_inverse_covariance(standardized, valid)
    distances = climate_mahalanobis_distances(standardized, valid, inverse_covariance)
    return distances, valid


def climate_reconstruction_value(
    target_time: int,
    pixel_values: np.ndarray,
    pixel_valid: np.ndarray,
    climate_distances: np.ndarray,
    climate_valid: np.ndarray,
) -> float | None:
    """Reconstruct one missing value from climate-similar valid months."""
    if not climate_valid[target_time]:
        return None

    candidate_mask = pixel_valid & climate_valid & np.isfinite(climate_distances[target_time])
    candidate_mask[target_time] = False
    candidate_indices = np.where(candidate_mask)[0]
    if candidate_indices.size == 0:
        return None

    candidate_distances = climate_distances[target_time, candidate_indices]
    order = np.argsort(candidate_distances)[:CLIMATE_TOP_K]
    nearest_indices = candidate_indices[order]
    nearest_distances = candidate_distances[order]

    weights = np.exp(-(nearest_distances - nearest_distances.min()))
    weight_sum = weights.sum()
    if not np.isfinite(weight_sum) or weight_sum <= 0:
        return None

    weights = weights / weight_sum
    return float(np.sum(weights * pixel_values[nearest_indices]))


def local_spatial_median_threshold(
    values: np.ndarray,
    valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute local median and adaptive MAD threshold for one 2D raster block."""
    kernel = SPATIAL_CONSISTENCY_KERNEL
    if kernel % 2 == 0:
        raise ValueError("SPATIAL_CONSISTENCY_KERNEL must be odd")

    radius = kernel // 2
    data = np.where(valid, values, np.nan).astype("float32")
    padded = np.pad(data, radius, mode="constant", constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kernel, kernel))
    flat_windows = windows.reshape(values.shape[0], values.shape[1], kernel * kernel)
    finite_count = np.isfinite(flat_windows).sum(axis=2)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        median = np.nanmedian(flat_windows, axis=2).astype("float32")
        absolute_deviation = np.abs(flat_windows - median[:, :, None])
        mad = np.nanmedian(absolute_deviation, axis=2).astype("float32")

    threshold = np.maximum(
        SPATIAL_MIN_DEVIATION,
        SPATIAL_MAD_MULTIPLIER * mad,
    ).astype("float32")
    stats_valid = (
        (finite_count >= SPATIAL_MIN_VALID_NEIGHBORS)
        & np.isfinite(median)
        & np.isfinite(threshold)
    )
    return median, threshold, stats_valid


def passes_spatial_consistency(
    value: float | None,
    row: int,
    col: int,
    local_median: np.ndarray,
    local_threshold: np.ndarray,
    local_valid: np.ndarray,
) -> bool:
    """Accept a reconstructed value only when it matches local ecological context."""
    if value is None or not np.isfinite(value):
        return False
    if not local_valid[row, col]:
        return False
    return abs(value - float(local_median[row, col])) <= float(local_threshold[row, col])


def reconstruct_vegetation_time_block(
    ndvi_values: np.ndarray,
    evi_values: np.ndarray,
    original_valid: np.ndarray,
    mask_reason: np.ndarray,
    valid_obs_count: np.ndarray,
    climate_distances: np.ndarray,
    climate_valid: np.ndarray,
    inside_aoi: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct one block while preserving raw observations and uncertainty.

    Output vegetation stack:
    0 NDVI_raw
    1 EVI_raw
    2 NDVI_filled
    3 EVI_filled

    Output QA stack:
    0 MASK_REASON
    1 VALID_OBS_COUNT
    2 TEMPORAL_GAP_LENGTH
    3 FILL_METHOD
    """
    time_count, height, width = ndvi_values.shape
    pixel_count = height * width

    flat_ndvi = ndvi_values.reshape(time_count, pixel_count).astype("float32", copy=False)
    flat_evi = evi_values.reshape(time_count, pixel_count).astype("float32", copy=False)
    flat_valid = original_valid.reshape(time_count, pixel_count).astype(bool, copy=False)
    flat_reason = mask_reason.reshape(time_count, pixel_count).astype("uint8", copy=False)
    flat_count = valid_obs_count.reshape(time_count, pixel_count).astype("uint8", copy=False)

    if inside_aoi is None:
        flat_inside_aoi = np.ones(pixel_count, dtype=bool)
    else:
        flat_inside_aoi = inside_aoi.reshape(pixel_count).astype(bool, copy=False)

    flat_valid &= flat_inside_aoi[None, :]

    ndvi_raw = np.where(flat_valid, flat_ndvi, OUTPUT_NODATA).astype("float32")
    evi_raw = np.where(flat_valid, flat_evi, OUTPUT_NODATA).astype("float32")
    ndvi_filled = ndvi_raw.copy()
    evi_filled = evi_raw.copy()

    output_reason = np.where(
        flat_inside_aoi[None, :],
        flat_reason,
        MASK_OUTSIDE_AOI,
    ).astype("uint8")
    output_count = np.where(
        flat_inside_aoi[None, :],
        flat_count,
        MASK_OUTSIDE_AOI,
    ).astype("uint8")
    gap_length = np.full((time_count, pixel_count), MASK_OUTSIDE_AOI, dtype="uint8")
    gap_length[:, flat_inside_aoi] = 0
    fill_method = np.full((time_count, pixel_count), FILL_INVALID, dtype="uint8")
    fill_method[flat_valid] = FILL_ORIGINAL

    valid_after = flat_valid.copy()
    climate_candidates = np.zeros((time_count, pixel_count), dtype=bool)

    for pixel_index in range(pixel_count):
        if not flat_inside_aoi[pixel_index]:
            continue

        pixel_valid = flat_valid[:, pixel_index]
        if not pixel_valid.any():
            missing_inside = output_reason[:, pixel_index] != MASK_OUTSIDE_AOI
            gap_length[missing_inside, pixel_index] = min(time_count, 254)
            continue

        target_time = 0
        while target_time < time_count:
            if pixel_valid[target_time]:
                target_time += 1
                continue

            gap_start = target_time
            while target_time < time_count and not pixel_valid[target_time]:
                target_time += 1
            gap_end = target_time - 1
            current_gap_length = gap_end - gap_start + 1
            gap_slice = slice(gap_start, gap_end + 1)
            gap_length[gap_slice, pixel_index] = min(current_gap_length, 254)

            gap_reasons = output_reason[gap_slice, pixel_index]
            reconstructable_reason = np.isin(gap_reasons, CLOUD_RECONSTRUCTABLE_REASONS)
            if not reconstructable_reason.all():
                continue
            if current_gap_length > MAX_RECONSTRUCTION_GAP_MONTHS:
                continue

            previous_time = gap_start - 1
            next_time = gap_end + 1
            can_linear = (
                current_gap_length <= MAX_LINEAR_GAP_MONTHS
                and previous_time >= 0
                and next_time < time_count
                and pixel_valid[previous_time]
                and pixel_valid[next_time]
            )

            if can_linear:
                previous_ndvi = flat_ndvi[previous_time, pixel_index]
                next_ndvi = flat_ndvi[next_time, pixel_index]
                previous_evi = flat_evi[previous_time, pixel_index]
                next_evi = flat_evi[next_time, pixel_index]
                span = next_time - previous_time

                for fill_time in range(gap_start, gap_end + 1):
                    ratio = (fill_time - previous_time) / span
                    ndvi_filled[fill_time, pixel_index] = previous_ndvi + ratio * (
                        next_ndvi - previous_ndvi
                    )
                    evi_filled[fill_time, pixel_index] = previous_evi + ratio * (
                        next_evi - previous_evi
                    )
                    valid_after[fill_time, pixel_index] = True
                    fill_method[fill_time, pixel_index] = FILL_LINEAR
                continue

            if current_gap_length > MAX_LINEAR_GAP_MONTHS:
                climate_candidates[gap_slice, pixel_index] = True

    for target_time in range(time_count):
        candidate_indices = np.where(climate_candidates[target_time])[0]
        if candidate_indices.size == 0 or not climate_valid[target_time]:
            continue

        ndvi_median, ndvi_threshold, ndvi_local_valid = local_spatial_median_threshold(
            flat_ndvi[target_time].reshape(height, width),
            flat_valid[target_time].reshape(height, width),
        )
        evi_median, evi_threshold, evi_local_valid = local_spatial_median_threshold(
            flat_evi[target_time].reshape(height, width),
            flat_valid[target_time].reshape(height, width),
        )

        for pixel_index in candidate_indices:
            row, col = divmod(pixel_index, width)
            reconstructed_ndvi = climate_reconstruction_value(
                target_time,
                flat_ndvi[:, pixel_index],
                flat_valid[:, pixel_index],
                climate_distances,
                climate_valid,
            )
            reconstructed_evi = climate_reconstruction_value(
                target_time,
                flat_evi[:, pixel_index],
                flat_valid[:, pixel_index],
                climate_distances,
                climate_valid,
            )

            if not passes_spatial_consistency(
                reconstructed_ndvi,
                row,
                col,
                ndvi_median,
                ndvi_threshold,
                ndvi_local_valid,
            ):
                continue
            if not passes_spatial_consistency(
                reconstructed_evi,
                row,
                col,
                evi_median,
                evi_threshold,
                evi_local_valid,
            ):
                continue

            ndvi_filled[target_time, pixel_index] = reconstructed_ndvi
            evi_filled[target_time, pixel_index] = reconstructed_evi
            valid_after[target_time, pixel_index] = True
            fill_method[target_time, pixel_index] = FILL_CLIMATE

    ndvi_filled[~valid_after] = OUTPUT_NODATA
    evi_filled[~valid_after] = OUTPUT_NODATA

    vegetation_stack = np.stack(
        [
            ndvi_raw.reshape(time_count, height, width),
            evi_raw.reshape(time_count, height, width),
            ndvi_filled.reshape(time_count, height, width),
            evi_filled.reshape(time_count, height, width),
        ],
        axis=1,
    ).astype("float32")
    qa_stack = np.stack(
        [
            output_reason.reshape(time_count, height, width),
            output_count.reshape(time_count, height, width),
            gap_length.reshape(time_count, height, width),
            fill_method.reshape(time_count, height, width),
        ],
        axis=1,
    ).astype("uint8")

    return vegetation_stack, qa_stack


def vegetation_output_paths(
    period: str,
    city: str,
    filled_dir: Path = VEGETATION_FILLED_DIR,
    gapmask_dir: Path = VEGETATION_GAPMASK_DIR,
) -> tuple[Path, Path]:
    """Return filled raster and gap-mask output paths for a period."""
    filled_path = filled_dir / f"S2_NDVI_EVI_{DATASET_VERSION}_{period}_{city}_{OUTPUT_SCALE_LABEL}_filled.tif"
    mask_path = gapmask_dir / f"S2_NDVI_EVI_{DATASET_VERSION}_{period}_{city}_{OUTPUT_SCALE_LABEL}_gapmask.tif"
    return filled_path, mask_path


def full_raster_window(dataset) -> object:
    """Return a rasterio window covering the full dataset."""
    return rasterio.windows.Window(0, 0, dataset.width, dataset.height)


def aoi_processing_window(dataset, aoi_gdf: gpd.GeoDataFrame | None) -> object:
    """Return the raster window covering AOI bounds, clipped to dataset extent."""
    if aoi_gdf is None:
        return full_raster_window(dataset)

    target_gdf = aoi_gdf
    if dataset.crs is not None and aoi_gdf.crs != dataset.crs:
        target_gdf = aoi_gdf.to_crs(dataset.crs)

    minx, miny, maxx, maxy = target_gdf.total_bounds
    window = rasterio.windows.from_bounds(
        minx,
        miny,
        maxx,
        maxy,
        transform=dataset.transform,
    )
    window = window.round_offsets().round_lengths()
    full_window = full_raster_window(dataset)
    return window.intersection(full_window)


def iter_processing_windows(base_window, block_size: int):
    """Yield source and destination windows inside a processing window."""
    base_col = int(base_window.col_off)
    base_row = int(base_window.row_off)
    base_width = int(base_window.width)
    base_height = int(base_window.height)

    for row_offset in range(0, base_height, block_size):
        height = min(block_size, base_height - row_offset)
        for col_offset in range(0, base_width, block_size):
            width = min(block_size, base_width - col_offset)
            source_window = rasterio.windows.Window(
                base_col + col_offset,
                base_row + row_offset,
                width,
                height,
            )
            destination_window = rasterio.windows.Window(
                col_offset,
                row_offset,
                width,
                height,
            )
            yield source_window, destination_window


def aoi_mask_for_window(
    aoi_gdf: gpd.GeoDataFrame | None,
    dataset,
    window,
) -> np.ndarray | None:
    """Build a boolean AOI mask for one raster window."""
    if aoi_gdf is None:
        return None

    target_gdf = aoi_gdf
    if dataset.crs is not None and aoi_gdf.crs != dataset.crs:
        target_gdf = aoi_gdf.to_crs(dataset.crs)

    geometries = [geometry.__geo_interface__ for geometry in target_gdf.geometry]
    transform = rasterio.windows.transform(window, dataset.transform)
    return rasterio.features.geometry_mask(
        geometries,
        out_shape=(int(window.height), int(window.width)),
        transform=transform,
        invert=True,
        all_touched=True,
    )


def raster_has_band_count(path: Path, expected_count: int) -> bool:
    """Return True when an existing raster has the expected band count."""
    if not path.exists() or path.stat().st_size <= 0:
        return False
    try:
        with rasterio.open(path) as dataset:
            return dataset.count == expected_count
    except Exception:
        return False


def set_vegetation_output_descriptions(dataset) -> None:
    """Attach stable band descriptions to the vegetation reconstruction output."""
    descriptions = ("NDVI_raw", "EVI_raw", "NDVI_filled", "EVI_filled")
    for band_index, description in enumerate(descriptions, start=1):
        dataset.set_band_description(band_index, description)


def set_qa_output_descriptions(dataset) -> None:
    """Attach stable band descriptions to the vegetation QA output."""
    descriptions = ("MASK_REASON", "VALID_OBS_COUNT", "TEMPORAL_GAP_LENGTH", "FILL_METHOD")
    for band_index, description in enumerate(descriptions, start=1):
        dataset.set_band_description(band_index, description)


def process_vegetation_time_interpolation(
    overwrite: bool = False,
    aoi_gdf: gpd.GeoDataFrame | None = None,
    city: str | None = DEFAULT_CITY,
) -> None:
    """Build ecological NDVI/EVI reconstruction with semantic uncertainty bands."""
    require_dependencies("numpy", "rasterio")
    city = normalize_city(city)
    input_dir = VEGETATION_INPUT_DIR / city
    monthly_files = discover_monthly_vegetation_files(input_dir)
    if not monthly_files:
        tqdm.write(
            f"No monthly S2_NDVI_EVI_YYYY_MM GeoTIFFs found in {input_dir}"
        )
        return

    periods = [period for period, _ in monthly_files]
    input_paths = [path for _, path in monthly_files]
    climate_distances, climate_valid = load_climate_similarity_model(city, periods)
    filled_dir = VEGETATION_FILLED_DIR / city
    gapmask_dir = VEGETATION_GAPMASK_DIR / city

    first_filled_path, first_mask_path = vegetation_output_paths(periods[0], city, filled_dir, gapmask_dir)
    last_filled_path, last_mask_path = vegetation_output_paths(periods[-1], city, filled_dir, gapmask_dir)
    if (
        raster_has_band_count(first_filled_path, 4)
        and raster_has_band_count(first_mask_path, 4)
        and raster_has_band_count(last_filled_path, 4)
        and raster_has_band_count(last_mask_path, 4)
        and not overwrite
    ):
        tqdm.write("Skipped vegetation reconstruction: outputs already exist")
        return

    filled_dir.mkdir(parents=True, exist_ok=True)
    gapmask_dir.mkdir(parents=True, exist_ok=True)

    sources = [rasterio.open(path) for path in input_paths]
    filled_outputs = []
    mask_outputs = []

    try:
        reference = sources[0]
        if reference.count < 2:
            raise ValueError(f"Expected at least 2 vegetation bands in {input_paths[0]}")

        processing_window = aoi_processing_window(reference, aoi_gdf)
        output_transform = rasterio.windows.transform(processing_window, reference.transform)

        for source in sources[1:]:
            if source.width != reference.width or source.height != reference.height:
                raise ValueError("Vegetation rasters do not share the same raster shape")
            if source.transform != reference.transform or source.crs != reference.crs:
                raise ValueError("Vegetation rasters do not share the same grid")
            if source.count < 2:
                raise ValueError(f"Expected at least 2 vegetation bands in {source.name}")

        source_bands = [vegetation_band_indices(source) for source in sources]

        filled_profile = reference.profile.copy()
        filled_profile.update(
            driver="GTiff",
            count=4,
            width=int(processing_window.width),
            height=int(processing_window.height),
            transform=output_transform,
            dtype="float32",
            nodata=OUTPUT_NODATA,
            compress="deflate",
            tiled=True,
            blockxsize=RASTER_BLOCK_SIZE,
            blockysize=RASTER_BLOCK_SIZE,
        )

        mask_profile = reference.profile.copy()
        mask_profile.update(
            driver="GTiff",
            count=4,
            width=int(processing_window.width),
            height=int(processing_window.height),
            transform=output_transform,
            dtype="uint8",
            nodata=255,
            compress="deflate",
            tiled=True,
            blockxsize=RASTER_BLOCK_SIZE,
            blockysize=RASTER_BLOCK_SIZE,
        )

        for period in periods:
            filled_path, mask_path = vegetation_output_paths(period, city, filled_dir, gapmask_dir)
            filled_dataset = rasterio.open(filled_path, "w", **filled_profile)
            mask_dataset = rasterio.open(mask_path, "w", **mask_profile)
            set_vegetation_output_descriptions(filled_dataset)
            set_qa_output_descriptions(mask_dataset)
            filled_outputs.append(filled_dataset)
            mask_outputs.append(mask_dataset)

        windows = list(iter_processing_windows(processing_window, RASTER_BLOCK_SIZE))
        for source_window, destination_window in tqdm(
            windows,
            desc="Reconstructing ecological NDVI/EVI gaps",
            unit="block",
        ):
            aoi_mask = aoi_mask_for_window(aoi_gdf, reference, source_window)
            ndvi_values = []
            evi_values = []
            valid_stack = []
            reason_stack = []
            count_stack = []

            for source, bands in zip(sources, source_bands):
                ndvi = source.read(bands.ndvi, window=source_window).astype("float32")
                evi = source.read(bands.evi, window=source_window).astype("float32")
                ndvi_mask = source.read_masks(bands.ndvi, window=source_window)
                evi_mask = source.read_masks(bands.evi, window=source_window)
                ndvi_valid = valid_raster_values(ndvi, source.nodata, ndvi_mask)
                evi_valid = valid_raster_values(evi, source.nodata, evi_mask)
                fallback_valid = ndvi_valid & evi_valid

                mask_reason = read_semantic_mask_reason(
                    source,
                    bands.mask_reason,
                    source_window,
                    fallback_valid,
                    aoi_mask,
                )
                valid_obs_count = read_valid_obs_count(
                    source,
                    bands.valid_obs_count,
                    source_window,
                    fallback_valid,
                    aoi_mask,
                )

                original_valid = (
                    fallback_valid
                    & (mask_reason == 0)
                    & (valid_obs_count > 0)
                    & (valid_obs_count != MASK_OUTSIDE_AOI)
                )
                if aoi_mask is not None:
                    original_valid &= aoi_mask

                ndvi_values.append(ndvi)
                evi_values.append(evi)
                valid_stack.append(original_valid)
                reason_stack.append(mask_reason)
                count_stack.append(valid_obs_count)

            vegetation_stack, qa_stack = reconstruct_vegetation_time_block(
                np.stack(ndvi_values, axis=0),
                np.stack(evi_values, axis=0),
                np.stack(valid_stack, axis=0),
                np.stack(reason_stack, axis=0),
                np.stack(count_stack, axis=0),
                climate_distances,
                climate_valid,
                inside_aoi=aoi_mask,
            )

            for time_index in range(len(periods)):
                for band_index in range(4):
                    filled_outputs[time_index].write(
                        vegetation_stack[time_index, band_index],
                        band_index + 1,
                        window=destination_window,
                    )
                    mask_outputs[time_index].write(
                        qa_stack[time_index, band_index],
                        band_index + 1,
                        window=destination_window,
                    )

        print(f"Vegetation reconstruction rasters written to {filled_dir}")
        print(f"Vegetation uncertainty rasters written to {gapmask_dir}")

    finally:
        for dataset in filled_outputs:
            dataset.close()
        for dataset in mask_outputs:
            dataset.close()
        for source in sources:
            source.close()


def process_terraclimate(
    overwrite: bool = False,
    city: str | None = DEFAULT_CITY,
    aoi_gdf: gpd.GeoDataFrame | None = None,
) -> None:
    """Clip all TerraClimate NetCDF files to AOI."""
    city = normalize_city(city)
    if aoi_gdf is None:
        aoi_gdf = load_aoi_by_city(city=city)
    output_dir = TERRACLIMATE_OUTPUT_DIR / city

    output_dir.mkdir(parents=True, exist_ok=True)
    if output_dir.exists() and any(output_dir.glob("*.nc")) and not overwrite:
        tqdm.write(
            f"Skipped TerraClimate clipping: output directory {output_dir} already contains NetCDF files. "
            "Use --overwrite to reprocess or remove existing files."
        )
        return
    
    input_dir = terraclimate_input_dir_for_city(city)
    if not input_dir.exists():
        raise FileNotFoundError(
            f"TerraClimate input directory not found: {input_dir}"
        )

    input_files = sorted(input_dir.glob("*.nc"))
    if not input_files:
        tqdm.write(f"No TerraClimate NetCDF files found in {input_dir}")
        return

    source_files = sorted(set(aoi_gdf.get("source_boundary", [])))
    print(f"AOI: {city}")
    print(f"TerraClimate input: {input_dir}")
    if source_files:
        print(f"Boundary source: {', '.join(source_files)}")
    failures: list[tuple[str, str]] = []

    for input_path in tqdm(input_files, desc="Clipping TerraClimate", unit="file"):
        output_path = terraclimate_output_path(input_path, output_dir, city)

        try:
            if output_path.exists() and output_path.stat().st_size > 0 and not overwrite:
                tqdm.write(f"Skipped existing file: {output_path}")
                continue

            clip_netcdf_to_aoi(
                input_path=input_path,
                output_path=output_path,
                aoi_gdf=aoi_gdf,
                overwrite=overwrite,
            )
        except (RasterioIOError, ValueError, RuntimeError, OSError) as exc:
            failures.append((input_path.name, str(exc)))
            tqdm.write(f"Failed {input_path.name}: {exc}")
        except Exception as exc:
            failures.append((input_path.name, str(exc)))
            tqdm.write(f"Failed {input_path.name}: {exc}")

    if failures:
        failure_text = "\n".join(f"{name}: {message}" for name, message in failures)
        raise RuntimeError(f"TerraClimate clipping failures:\n{failure_text}")


def _detect_region_id_column(columns: list[str]) -> str | None:
    """Return the first likely physical-geographical region id/name column."""
    for candidate in REGION_ID_CANDIDATES:
        if candidate in columns:
            return candidate
    normalized = {column.lower().replace("-", "_").replace(" ", "_"): column for column in columns}
    for candidate in (
        "region_id",
        "regionid",
        "region_code",
        "regioncode",
        "zone_id",
        "zoneid",
        "class_id",
        "classid",
        "type_id",
        "typeid",
    ):
        if candidate in normalized:
            return normalized[candidate]
    for column in columns:
        lower = column.lower()
        if lower.startswith(("name", "region", "zone", "class", "type")):
            return column
    return None


def _extract_geometry_family(geometry, geometry_family: str):
    """Keep only polygon or line components from a possibly mixed geometry."""
    if geometry is None or geometry.is_empty:
        return None
    if geometry_family not in {"polygon", "line"}:
        raise ValueError(f"Unsupported geometry family: {geometry_family}")

    from shapely.geometry import LineString, MultiLineString, MultiPolygon

    expected_type = "Polygon" if geometry_family == "polygon" else "LineString"
    parts = []

    def collect_parts(candidate) -> None:
        if candidate is None or candidate.is_empty:
            return
        if candidate.geom_type == expected_type:
            parts.append(candidate)
            return
        if candidate.geom_type == "LinearRing" and geometry_family == "line":
            parts.append(LineString(candidate))
            return
        for component in getattr(candidate, "geoms", ()):
            collect_parts(component)

    collect_parts(geometry)
    if not parts:
        return None
    if len(parts) == 1:
        return parts[0]
    if geometry_family == "polygon":
        return MultiPolygon(parts)
    return MultiLineString(parts)


def _prepare_vector_output(
    gdf: gpd.GeoDataFrame,
    geometry_family: str,
) -> gpd.GeoDataFrame:
    """Normalize a clipped layer to one Shapefile-compatible geometry family."""
    output = gdf.copy()
    input_feature_count = int(len(output))
    output.geometry = output.geometry.apply(
        lambda geometry: _extract_geometry_family(geometry, geometry_family)
    )
    output = output[output.geometry.notna() & ~output.geometry.is_empty].copy()
    discarded_count = input_feature_count - int(len(output))
    if discarded_count:
        tqdm.write(
            f"Discarded {discarded_count} non-{geometry_family} feature(s) created by clipping."
        )
    if output.empty:
        raise ValueError(
            f"Vector export has no {geometry_family} geometries after removing "
            "boundary-only intersections."
        )
    return output


def _write_vector_outputs(
    gdf: gpd.GeoDataFrame,
    geojson_path: Path,
    shp_path: Path,
    geometry_family: str,
) -> gpd.GeoDataFrame:
    """Write one geometry-family-safe vector layer as GeoJSON and Shapefile."""
    output = _prepare_vector_output(gdf, geometry_family)
    geojson_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_file(geojson_path, driver="GeoJSON")
    output.to_file(shp_path, driver="ESRI Shapefile", encoding="UTF-8")
    return output


def process_ecotone_prior_region_boundary(
    city: str,
    overwrite: bool = False,
    aoi_gdf: gpd.GeoDataFrame | None = None,
) -> None:
    """Clip China integrated physical geographical regionalization to AOI.

    The prior is optional. If ``data/ECo-geo/ECO-geo.shp`` is absent, the full
    processing pipeline continues. If the file exists but has no CRS, processing
    raises a clear error because spatial clipping would be ambiguous.
    """
    require_dependencies("geopandas")
    city = normalize_city(city)
    if aoi_gdf is None:
        aoi_gdf = load_aoi_by_city(city=city)

    input_path = ECOTONE_PRIOR_INPUT_DIR / ECOTONE_PRIOR_SHAPEFILE
    output_dir = ECOTONE_PRIOR_OUTPUT_DIR / city
    polygon_geojson = output_dir / f"physical_geographical_region_{city}.geojson"
    polygon_shp = output_dir / f"physical_geographical_region_{city}.shp"
    boundary_geojson = output_dir / f"physical_geographical_region_boundary_{city}.geojson"
    boundary_shp = output_dir / f"physical_geographical_region_boundary_{city}.shp"
    expected_outputs = (polygon_geojson, polygon_shp, boundary_geojson, boundary_shp)

    if all(path.exists() for path in expected_outputs) and not overwrite:
        tqdm.write(
            f"Skipped physical-geographical prior: outputs already exist in {output_dir}. "
            "Use --overwrite to reprocess."
        )
        return

    if not input_path.exists():
        tqdm.write(f"Skipped physical-geographical prior: optional file not found: {input_path}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    region_gdf = gpd.read_file(input_path)
    input_feature_count = int(len(region_gdf))
    if region_gdf.empty:
        tqdm.write(f"Skipped physical-geographical prior: input shapefile has no features: {input_path}")
        return
    if region_gdf.crs is None:
        raise ValueError(
            f"Physical-geographical prior CRS is missing: {input_path}. "
            "Set the CRS before running process."
        )

    if aoi_gdf.crs is None:
        raise ValueError("AOI CRS is missing; cannot clip physical-geographical prior.")

    region_gdf = region_gdf[region_gdf.geometry.notna() & ~region_gdf.geometry.is_empty].copy()
    if region_gdf.empty:
        tqdm.write(f"Skipped physical-geographical prior: input geometries are empty: {input_path}")
        return

    region_gdf = region_gdf.to_crs(aoi_gdf.crs)
    available_columns = [column for column in region_gdf.columns if column != region_gdf.geometry.name]
    region_id_column = _detect_region_id_column(available_columns)

    clipped = gpd.clip(region_gdf, aoi_gdf)
    clipped = clipped[clipped.geometry.notna() & ~clipped.geometry.is_empty].copy()
    clipped_feature_count = int(len(clipped))

    print("Physical-geographical prior diagnostics:")
    print(f"  input: {input_path}")
    print(f"  input feature count: {input_feature_count}")
    print(f"  clipped feature count: {clipped_feature_count}")
    print(f"  CRS: {clipped.crs}")
    print(f"  bounds: {tuple(float(value) for value in clipped.total_bounds) if not clipped.empty else 'EMPTY'}")
    print(f"  available attribute columns: {available_columns}")
    print(f"  selected region id column: {region_id_column or 'None'}")

    if clipped.empty:
        tqdm.write(
            f"Skipped physical-geographical prior export: no region polygons intersect AOI {city}."
        )
        return

    clipped = _write_vector_outputs(
        clipped,
        polygon_geojson,
        polygon_shp,
        geometry_family="polygon",
    )

    if region_id_column is not None:
        boundary_source = clipped.dissolve(by=region_id_column, as_index=False)
    else:
        tqdm.write(
            "Warning: no obvious physical region id column found; preserving all clipped polygon boundaries."
        )
        boundary_source = clipped.copy()

    boundary_gdf = boundary_source.copy()
    boundary_gdf["geometry"] = boundary_source.geometry.boundary
    boundary_gdf = boundary_gdf[boundary_gdf.geometry.notna() & ~boundary_gdf.geometry.is_empty].copy()
    if boundary_gdf.empty:
        tqdm.write(f"Skipped physical-geographical prior boundary export: no valid boundary lines for {city}.")
        return

    _write_vector_outputs(
        boundary_gdf,
        boundary_geojson,
        boundary_shp,
        geometry_family="line",
    )
    print(f"Physical-geographical clipped polygons written to {polygon_geojson} and {polygon_shp}")
    print(f"Physical-geographical boundary lines written to {boundary_geojson} and {boundary_shp}")


def process_all(
    overwrite: bool = False,
    city: str | None = DEFAULT_CITY,
) -> None:
    """Run all local processing steps."""
    city = normalize_city(city)
    aoi_gdf = load_aoi_by_city(city=city)
    process_terraclimate(
        overwrite=overwrite,
        city=city,
        aoi_gdf=aoi_gdf,
    )
    process_vegetation_time_interpolation(
        overwrite=overwrite,
        aoi_gdf=aoi_gdf,
        city=city,
    )
    process_ecotone_prior_region_boundary(
        overwrite=overwrite,
        city=city,
        aoi_gdf=aoi_gdf,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Process local EcoRegion data.")
    parser.add_argument("--city", default=DEFAULT_CITY, help="Boundary city code, e.g. IM, GX, QH, XJ.")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    process_all(
        overwrite=args.overwrite,
        city=args.city,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
