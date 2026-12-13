"""Georeferenced boundary visualization and export utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import Tensor

try:
    import geopandas as gpd
    import rasterio
    from affine import Affine
    from rasterio.features import shapes
    from rasterio.transform import xy
    from shapely.geometry import LineString, shape
except ModuleNotFoundError:  # pragma: no cover - dependency guarded at call time
    gpd = None
    rasterio = None
    Affine = object
    shapes = None
    xy = None
    LineString = None
    shape = None


def _require_geospatial_io() -> None:
    """Raise a clear error if geospatial export dependencies are missing."""
    missing = []
    if rasterio is None:
        missing.append("rasterio")
    if gpd is None:
        missing.append("geopandas")
    if LineString is None or shape is None:
        missing.append("shapely")
    if missing:
        raise ModuleNotFoundError(f"Missing geospatial visualization dependencies: {missing}")


def _to_2d_array(values: Tensor | np.ndarray) -> np.ndarray:
    """Convert tensors/arrays shaped [H,W], [1,H,W], or [B,1,H,W] to [H,W]."""
    if isinstance(values, Tensor):
        array = values.detach().cpu().numpy()
    else:
        array = np.asarray(values)
    if array.ndim == 4:
        if array.shape[0] != 1 or array.shape[1] != 1:
            raise ValueError(f"Expected [1,1,H,W] for 4D array, got {array.shape}.")
        array = array[0, 0]
    elif array.ndim == 3:
        if array.shape[0] != 1:
            raise ValueError(f"Expected [1,H,W] for 3D array, got {array.shape}.")
        array = array[0]
    elif array.ndim != 2:
        raise ValueError(f"Expected a 2D raster map, got shape {array.shape}.")
    return np.nan_to_num(array.astype("float32", copy=False), nan=-9999.0, posinf=-9999.0, neginf=-9999.0)


def _profile_bounds(profile: dict[str, Any]):
    """Return raster bounds from profile width/height/transform."""
    _require_geospatial_io()
    if "bounds" in profile and profile["bounds"] is not None:
        return profile["bounds"]
    transform = profile["transform"]
    width = int(profile["width"])
    height = int(profile["height"])
    left, bottom, right, top = rasterio.transform.array_bounds(height, width, transform)
    return rasterio.coords.BoundingBox(left=left, bottom=bottom, right=right, top=top)


def get_reference_raster_profile(dataset_or_path) -> dict[str, Any]:
    """Return CRS/transform/shape/bounds metadata for a reference GeoTIFF."""
    _require_geospatial_io()
    if isinstance(dataset_or_path, (str, Path)):
        with rasterio.open(dataset_or_path) as dataset:
            profile = dataset.profile.copy()
            bounds = dataset.bounds
            description = dataset.descriptions[0] if dataset.descriptions else None
    else:
        dataset = dataset_or_path
        profile = dataset.profile.copy()
        bounds = dataset.bounds
        description = dataset.descriptions[0] if dataset.descriptions else None
    return {
        "crs": profile.get("crs"),
        "transform": profile.get("transform"),
        "width": int(profile.get("width")),
        "height": int(profile.get("height")),
        "bounds": bounds,
        "dtype": profile.get("dtype"),
        "nodata": profile.get("nodata"),
        "driver": profile.get("driver", "GTiff"),
        "description": description,
    }


def _validate_shape(array: np.ndarray, reference_profile: dict[str, Any]) -> None:
    """Ensure the prediction grid matches the reference grid exactly."""
    expected = (int(reference_profile["height"]), int(reference_profile["width"]))
    if tuple(array.shape) != expected:
        raise ValueError(
            f"Prediction shape {tuple(array.shape)} does not match reference grid {expected}."
        )


def _base_profile(reference_profile: dict[str, Any], dtype: str, nodata: float | int | None) -> dict[str, Any]:
    """Build a single-band compressed GeoTIFF profile from a reference profile."""
    _require_geospatial_io()
    return {
        "driver": "GTiff",
        "height": int(reference_profile["height"]),
        "width": int(reference_profile["width"]),
        "count": 1,
        "dtype": dtype,
        "crs": reference_profile["crs"],
        "transform": reference_profile["transform"],
        "nodata": nodata,
        "compress": "deflate",
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
    }


def save_probability_geotiff(
    output_path,
    boundary_prob: Tensor | np.ndarray,
    reference_profile: dict[str, Any],
    nodata: float = -9999.0,
) -> None:
    """Write a Float32 ecological-boundary probability GeoTIFF."""
    _require_geospatial_io()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    probability = _to_2d_array(boundary_prob)
    _validate_shape(probability, reference_profile)
    output = np.where(np.isfinite(probability), probability, nodata).astype("float32", copy=False)
    profile = _base_profile(reference_profile, dtype="float32", nodata=nodata)
    with rasterio.open(path, "w", **profile) as dataset:
        dataset.write(output, 1)
        dataset.set_band_description(1, "ecological_boundary_probability")


def save_binary_boundary_geotiff(
    output_path,
    boundary_prob: Tensor | np.ndarray,
    reference_profile: dict[str, Any],
    threshold: float = 0.5,
    nodata: int = 255,
) -> None:
    """Write a uint8 thresholded ecological-boundary raster GeoTIFF."""
    _require_geospatial_io()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    probability = _to_2d_array(boundary_prob)
    _validate_shape(probability, reference_profile)
    valid = np.isfinite(probability)
    binary = np.full(probability.shape, int(nodata), dtype="uint8")
    binary[valid] = (probability[valid] >= float(threshold)).astype("uint8")
    profile = _base_profile(reference_profile, dtype="uint8", nodata=nodata)
    with rasterio.open(path, "w", **profile) as dataset:
        dataset.write(binary, 1)
        dataset.set_band_description(1, "ecological_boundary_binary")


def probability_to_contours(
    boundary_prob: Tensor | np.ndarray,
    reference_transform,
    threshold: float = 0.5,
    min_length_pixels: int = 3,
):
    """Convert boundary probability to georeferenced contour LineStrings."""
    _require_geospatial_io()
    probability = _to_2d_array(boundary_prob)
    contours = []
    try:
        from skimage.measure import find_contours

        for contour in find_contours(probability, float(threshold)):
            if contour.shape[0] < int(min_length_pixels):
                continue
            coords = []
            for row, col in contour:
                x_coord, y_coord = xy(reference_transform, float(row), float(col), offset="center")
                coords.append((float(x_coord), float(y_coord)))
            if len(coords) >= 2:
                line = LineString(coords)
                if line.length > 0:
                    contours.append(
                        {
                            "geometry": line,
                            "length": float(line.length),
                            "mean_prob": float(np.nanmean(probability)),
                        }
                    )
    except ModuleNotFoundError:
        binary = (probability >= float(threshold)).astype("uint8")
        for geometry, value in shapes(binary, mask=binary.astype(bool), transform=reference_transform):
            if int(value) != 1:
                continue
            boundary = shape(geometry).boundary
            if boundary.length <= 0:
                continue
            contours.append(
                {
                    "geometry": boundary,
                    "length": float(boundary.length),
                    "mean_prob": float(np.nanmean(probability[binary.astype(bool)])),
                }
            )
    return contours


def save_boundary_contours(
    output_path,
    boundary_prob: Tensor | np.ndarray,
    reference_profile: dict[str, Any],
    threshold: float = 0.5,
    min_length_pixels: int = 3,
) -> None:
    """Write predicted boundary contours to GeoJSON or Shapefile."""
    _require_geospatial_io()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    probability = _to_2d_array(boundary_prob)
    _validate_shape(probability, reference_profile)
    contours = probability_to_contours(
        probability,
        reference_profile["transform"],
        threshold=threshold,
        min_length_pixels=min_length_pixels,
    )
    records = [
        {
            "threshold": float(threshold),
            "length": float(item["length"]),
            "mean_prob": float(item["mean_prob"]),
            "geometry": item["geometry"],
        }
        for item in contours
    ]
    gdf = gpd.GeoDataFrame(records, geometry="geometry", crs=reference_profile["crs"])
    if gdf.empty:
        gdf = gpd.GeoDataFrame(
            {"threshold": [], "length": [], "mean_prob": []},
            geometry=[],
            crs=reference_profile["crs"],
        )
    driver = "ESRI Shapefile" if path.suffix.lower() == ".shp" else "GeoJSON"
    gdf.to_file(path, driver=driver)


def save_base_geotiff(
    output_path,
    base_raster: Tensor | np.ndarray,
    reference_profile: dict[str, Any],
    description: str = "vegetation_base",
    nodata: float = -9999.0,
) -> None:
    """Write a Float32 NDVI/EVI base raster GeoTIFF."""
    _require_geospatial_io()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    base = _to_2d_array(base_raster)
    _validate_shape(base, reference_profile)
    profile = _base_profile(reference_profile, dtype="float32", nodata=nodata)
    with rasterio.open(path, "w", **profile) as dataset:
        dataset.write(np.where(np.isfinite(base), base, nodata).astype("float32"), 1)
        dataset.set_band_description(1, description)


def save_geospatial_overlay_png(
    output_path,
    base_raster: Tensor | np.ndarray,
    boundary_prob: Tensor | np.ndarray,
    reference_profile: dict[str, Any],
    threshold: float = 0.5,
    title: str | None = None,
) -> None:
    """Save a geospatial-extent PNG preview with boundary contours."""
    _require_geospatial_io()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    base = _to_2d_array(base_raster)
    probability = _to_2d_array(boundary_prob)
    _validate_shape(base, reference_profile)
    _validate_shape(probability, reference_profile)
    bounds = _profile_bounds(reference_profile)
    extent = (bounds.left, bounds.right, bounds.bottom, bounds.top)
    figure, axis = plt.subplots(1, 1, figsize=(9, 7), constrained_layout=True)
    image = axis.imshow(
        base,
        cmap="RdYlGn",
        extent=extent,
        origin="upper",
        interpolation="nearest",
    )
    if np.nanmax(probability) >= threshold and np.nanmin(probability) <= threshold:
        rows = np.linspace(bounds.top, bounds.bottom, probability.shape[0])
        cols = np.linspace(bounds.left, bounds.right, probability.shape[1])
        axis.contour(cols, rows, probability, levels=[float(threshold)], colors="cyan", linewidths=0.8)
    axis.set_title(title or "Ecological boundary probability", fontsize=11)
    axis.set_xlabel("X")
    axis.set_ylabel("Y")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="vegetation base")
    figure.savefig(path, dpi=180)
    plt.close(figure)


def run_geospatial_visualization_sanity_test(
    output_dir: str | Path = "artifacts/checks/geospatial_visualization"
) -> None:
    """Create dummy georeferenced boundary products and verify files exist."""
    _require_geospatial_io()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    height, width = 64, 72
    transform = rasterio.transform.from_origin(105.0, 42.0, 0.01, 0.01)
    reference_profile = {
        "crs": "EPSG:4326",
        "transform": transform,
        "width": width,
        "height": height,
        "bounds": rasterio.coords.BoundingBox(
            left=105.0,
            bottom=42.0 - height * 0.01,
            right=105.0 + width * 0.01,
            top=42.0,
        ),
        "dtype": "float32",
        "nodata": -9999.0,
    }
    y = np.linspace(-1.0, 1.0, height, dtype="float32")[:, None]
    x = np.linspace(-1.0, 1.0, width, dtype="float32")[None, :]
    probability = np.exp(-((x * 2.0) ** 2 + (y * 0.7) ** 2)).astype("float32")
    base = (0.4 + 0.4 * y + 0.2 * x).astype("float32") + np.zeros_like(probability)

    outputs = {
        "probability": out_dir / "boundary_probability.tif",
        "binary": out_dir / "boundary_binary.tif",
        "contours": out_dir / "boundary_contours.geojson",
        "base": out_dir / "ndvi_base.tif",
        "overlay": out_dir / "boundary_overlay.png",
    }
    save_probability_geotiff(outputs["probability"], probability, reference_profile)
    save_binary_boundary_geotiff(outputs["binary"], probability, reference_profile, threshold=0.5)
    save_boundary_contours(outputs["contours"], probability, reference_profile, threshold=0.5)
    save_base_geotiff(outputs["base"], base, reference_profile, description="NDVI_mean")
    save_geospatial_overlay_png(outputs["overlay"], base, probability, reference_profile, threshold=0.5)
    missing = [path for path in outputs.values() if not path.exists()]
    if missing:
        raise AssertionError(f"Missing geospatial visualization outputs: {missing}")
    print("Geospatial visualization sanity test passed:", ", ".join(str(path) for path in outputs.values()))
