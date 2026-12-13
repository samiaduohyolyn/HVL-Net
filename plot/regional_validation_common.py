"""Aligned, source-traceable inputs and axes for regional validation maps."""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from rasterio.vrt import WarpedVRT
from rasterio.warp import reproject
from rasterio.windows import Window, from_bounds as window_from_bounds

from plot.plot_colormaps import HIGH_TAIL_COLOR, probability_colormap
from plot.publication_figure_common import MODEL_NAME, PROCESS_ROOT, PROJECT_ROOT, require_paths
from plot.publication_utils import export_figure_bundle, write_source_data


REGIONS = (
    ("hulunbeier", "Hulunbuer", "呼伦贝尔"),
    ("huhehaote", "Hohhot", "呼和浩特"),
    ("baotou", "Baotou", "包头"),
    ("xinganmeng", "Hinggan", "兴安盟"),
)
KINDS = ("historical_probability_validation", "CATCD_validation_maps", "CLCD_validation_maps")
REGIONAL_STEMS = {
    (region, kind): f"fig{13 + index * 3 + offset:02d}_{label}_{kind}"
    for index, (region, label, _) in enumerate(REGIONS)
    for offset, kind in enumerate(KINDS)
}
PROBABILITY = PROCESS_ROOT / "M3" / "seed_17" / "final_test" / "predictions" / "IM_2025_boundary_prob.tif"
DOMAIN = PROJECT_ROOT / "data" / "ecotone_prior" / "IM" / "non_built_task_domain_mask_IM.tif"
EXTERNAL = PROJECT_ROOT / "data" / "external_validation"
CATCD = EXTERNAL / "CATCD2025" / "CATCD_2025.tif"
CLCD = EXTERNAL / "CLCD2025" / "CLCD_v01_2025_albert_neimeng.tif"
HISTORICAL = EXTERNAL / "forest-grassland_ecotone" / "forest-grassland ecotone.shp"
HISTORICAL_COLOR = "#377EB8"
CATCD_GAMMA = 0.45
CATCD_NORM = PowerNorm(gamma=CATCD_GAMMA, vmin=0, vmax=100, clip=True)
CATCD_TICKS = [0, 5, 10, 25, 50, 100]
CLCD_LABELS = {1: "Cropland", 2: "Forest", 3: "Shrub", 4: "Grassland", 5: "Water", 6: "Snow / ice", 7: "Barren", 8: "Impervious", 9: "Wetland"}
CLCD_COLORS = {1: "#E8C84A", 2: "#2E7D32", 3: "#73A942", 4: "#B8D982", 5: "#4D8FD1", 6: "#D9E5EF", 7: "#C5A477", 8: "#C95B5B", 9: "#62BFC2"}


def catcd_colormap() -> LinearSegmentedColormap:
    """Keep zero and low tree cover visible against pure-white no-data."""
    return LinearSegmentedColormap.from_list(
        "catcd_visible_low_cover",
        ["#A99F8B", "#D9C779", "#D0DD75", "#9DCD6A", "#4A9B58", "#07462F"],
        N=256,
    ).with_extremes(bad="white")


def _inside(boundary: gpd.GeoDataFrame, transform: rasterio.Affine, shape: tuple[int, int]) -> np.ndarray:
    return rasterize([(g, 1) for g in boundary.geometry], out_shape=shape, transform=transform, dtype="uint8").astype(bool)


@lru_cache(maxsize=1)
def _historical_geometry() -> Any:
    reference = gpd.read_file(HISTORICAL)
    if reference.crs is None:
        raise ValueError("Historical range has no declared CRS.")
    reference = reference.loc[reference.geometry.notna() & ~reference.geometry.is_empty].copy()
    reference.geometry = reference.geometry.make_valid()
    return reference.to_crs(4326).geometry.union_all()


def _native_probability(boundary: gpd.GeoDataFrame) -> tuple[np.ndarray, np.ndarray, rasterio.Affine, float, dict[str, Any]]:
    """Select the top decile on the native model grid before any display resampling."""
    with rasterio.open(PROBABILITY) as source:
        projected_boundary = boundary.to_crs(source.crs)
        requested = window_from_bounds(*projected_boundary.total_bounds, transform=source.transform)
        col0, row0 = math.floor(requested.col_off), math.floor(requested.row_off)
        col1, row1 = math.ceil(requested.col_off + requested.width), math.ceil(requested.row_off + requested.height)
        window = Window(col0, row0, col1 - col0, row1 - row0).intersection(Window(0, 0, source.width, source.height))
        probability = source.read(1, window=window, masked=True).astype("float32")
        transform = source.window_transform(window)
        inside = _inside(projected_boundary, transform, probability.shape)
        with rasterio.open(DOMAIN) as domain_source, WarpedVRT(
            domain_source, crs=source.crs, transform=transform,
            height=probability.shape[0], width=probability.shape[1], resampling=Resampling.nearest,
        ) as domain:
            in_domain = domain.read(1, masked=True).filled(0) > 0
        values = np.asarray(probability.filled(np.nan))
        valid = inside & in_domain & np.isfinite(values) & ~np.ma.getmaskarray(probability)
        if not valid.any():
            raise ValueError("Region has no supported model probabilities.")
        if np.any((values[valid] < 0) | (values[valid] > 1)):
            raise ValueError("Model values must remain on the raw [0,1] probability scale.")
        threshold = float(np.quantile(values[valid], 0.9))
        top = valid & (values >= threshold)
        metadata = {
            "native_probability_cells": int(valid.sum()),
            "native_top10_cells": int(top.sum()),
            "native_top10_fraction": float(top.sum() / valid.sum()),
            "native_top10_threshold": threshold,
            "native_probability_mean": float(values[valid].mean()),
            "probability_crs": str(source.crs),
            "probability_resolution": list(source.res),
            "threshold_rule": "native-grid regional 90th percentile within declared non-built task domain; >= includes ties",
        }
        values[~valid] = np.nan
        return values, top, transform, threshold, metadata


@lru_cache(maxsize=1)
def load_region(region: str) -> dict[str, Any]:
    boundary_path = PROJECT_ROOT / "data" / "boundary" / f"{region}.geojson"
    require_paths([PROBABILITY, DOMAIN, CATCD, CLCD, HISTORICAL, boundary_path])
    boundary = gpd.read_file(boundary_path)
    if boundary.crs is None:
        raise ValueError("Regional boundary has no declared CRS.")
    boundary = boundary.loc[boundary.geometry.notna() & ~boundary.geometry.is_empty].to_crs(4326)
    if boundary.empty:
        raise ValueError("Regional boundary contains no usable geometry.")
    boundary.geometry = boundary.geometry.make_valid()
    bounds = tuple(float(v) for v in boundary.total_bounds)
    minx, miny, maxx, maxy = bounds
    aspect = (maxx - minx) * math.cos(math.radians((miny + maxy) / 2)) / (maxy - miny)
    width = 1100 if aspect >= 1 else max(300, round(1100 * aspect))
    height = 1100 if aspect < 1 else max(300, round(1100 / aspect))
    transform = from_bounds(*bounds, width, height)
    shape = (height, width)
    inside = _inside(boundary, transform, shape)
    native, native_top, native_transform, threshold, metadata = _native_probability(boundary)
    probability = np.full(shape, np.nan, dtype="float32")
    top = np.zeros(shape, dtype="uint8")
    reproject(native, probability, src_transform=native_transform, src_crs=metadata["probability_crs"], src_nodata=np.nan,
              dst_transform=transform, dst_crs="EPSG:4326", dst_nodata=np.nan, resampling=Resampling.nearest)
    reproject(native_top.astype("uint8"), top, src_transform=native_transform, src_crs=metadata["probability_crs"],
              dst_transform=transform, dst_crs="EPSG:4326", resampling=Resampling.nearest)
    valid = inside & np.isfinite(probability)
    top = top.astype(bool) & valid
    with rasterio.open(CATCD) as source:
        if source.crs != rasterio.crs.CRS.from_epsg(4326):
            raise ValueError("The windowed CATCD reader expects its declared EPSG:4326 grid.")
        window = window_from_bounds(*bounds, transform=source.transform)
        catcd = source.read(1, window=window, out_shape=shape, masked=True, out_dtype="float32", resampling=Resampling.average)
        catcd_values = np.asarray(catcd.filled(np.nan))
        if np.any((catcd_values[np.isfinite(catcd_values)] < 0) | (catcd_values[np.isfinite(catcd_values)] > 100)):
            raise ValueError("CATCD values must be on the original 0–100% scale.")
        catcd = np.ma.array(catcd_values, mask=~inside | ~np.isfinite(catcd_values))
        metadata["catcd_resolution"] = list(source.res)
    with rasterio.open(CLCD) as source, WarpedVRT(
        source, crs="EPSG:4326", transform=transform, width=width, height=height,
        resampling=Resampling.nearest, nodata=0,
    ) as warped:
        clcd_values = warped.read(1)
        clcd = np.ma.array(clcd_values, mask=~inside | ~np.isin(clcd_values, list(CLCD_LABELS)))
        metadata["clcd_resolution"] = list(source.res)
        metadata["clcd_crs"] = str(source.crs)
    historical_geometry = _historical_geometry().intersection(boundary.geometry.union_all())
    historical = np.zeros(shape, dtype=bool) if historical_geometry.is_empty else rasterize(
        [(historical_geometry, 1)], out_shape=shape, transform=transform, dtype="uint8",
    ).astype(bool) & inside
    if catcd.count() == 0 or clcd.count() == 0:
        raise ValueError("Missing external-reference coverage in region.")
    metadata.update({
        "region": region, "boundary_source": str(boundary_path.relative_to(PROJECT_ROOT)),
        "probability_source": str(PROBABILITY.relative_to(PROJECT_ROOT)),
        "task_domain_source": str(DOMAIN.relative_to(PROJECT_ROOT)),
        "historical_source": str(HISTORICAL.relative_to(PROJECT_ROOT)),
        "catcd_source": str(CATCD.relative_to(PROJECT_ROOT)), "clcd_source": str(CLCD.relative_to(PROJECT_ROOT)),
        "historical_period": "1990–2020 integrated range", "display_shape": [height, width],
        "display_transform": list(transform)[:6], "display_crs": "EPSG:4326",
        "probability_display_resampling": "nearest (original model values)",
        "catcd_display_resampling": "area average from 30 m source",
        "clcd_display_resampling": "nearest categorical classes from 30 m source",
        "catcd_display_normalization": f"PowerNorm(gamma={CATCD_GAMMA:g}, vmin=0, vmax=100); shared by all four regions",
        "catcd_zero_color": "#A99F8B", "no_data_color": "white",
        "display_historical_fraction_in_probability_domain": float(historical[valid].mean()),
        "display_historical_fraction_in_top10": float(historical[top].mean()),
        "display_catcd_mean_percent": float(catcd.mean()),
        "scope": "external spatial diagnostics only; excluded from clean score and model selection",
    })
    return {"region": region, "boundary": boundary, "bounds": bounds, "extent": (minx, maxx, miny, maxy),
            "transform": transform, "inside": inside, "valid": valid, "probability": np.ma.array(probability, mask=~valid),
            "top10": top, "threshold": threshold, "historical": historical, "catcd": catcd, "clcd": clcd,
            "metadata": metadata}


def region_label(region: str) -> str:
    return next(label for key, label, _ in REGIONS if key == region)


def style_map(
    axis: plt.Axes,
    spatial: dict[str, Any],
    panel: str | None,
    *,
    compact: bool = False,
) -> None:
    """Apply map framing; ``compact`` is used by the single-column revision.

    The raster values, extent, and aspect are unchanged.  Compact mode only
    reduces annotation footprint so the map axes can occupy more of the figure.
    """
    boundary = spatial["boundary"]
    minx, miny, maxx, maxy = spatial["bounds"]
    dx, dy = maxx - minx, maxy - miny
    boundary.boundary.plot(ax=axis, color="#292929", linewidth=0.65, zorder=10)
    axis.set_xlim(minx - dx * .025, maxx + dx * .025)
    axis.set_ylim(miny - dy * .025, maxy + dy * .025)
    axis.set_aspect(1 / math.cos(math.radians((miny + maxy) / 2)))
    axis.xaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
    axis.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}°E"))
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}°N"))
    axis.tick_params(labelsize=5.0 if compact else 6.4, length=2.2 if compact else 2.5)
    if panel is not None:
        axis.text(.02, .975, f"({panel})", transform=axis.transAxes, va="top", fontsize=8.5, fontweight="bold")
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(.65)
    width_km = dx * 111.32 * math.cos(math.radians((miny + maxy) / 2))
    length = max(v for v in (1, 2, 5, 10, 20, 50, 100, 200) if v <= width_km * .24)
    bar_dx = length / (111.32 * math.cos(math.radians((miny + maxy) / 2)))
    x1, y = maxx - dx * .04, miny + dy * .06
    axis.plot([x1 - bar_dx, x1], [y, y], color="#222222", lw=1.4, zorder=12)
    axis.text(x1 - bar_dx / 2, y + dy * .02, f"{length:g} km", ha="center",
              fontsize=4.7 if compact else 6,
              bbox={"facecolor": "white", "edgecolor": "none", "alpha": .85, "pad": .5}, zorder=13)


def top10_overlay(axis: plt.Axes, spatial: dict[str, Any], reference_valid: np.ndarray | None = None) -> None:
    selected = spatial["top10"].copy()
    if reference_valid is not None:
        selected &= reference_valid
    rgba = np.zeros((*selected.shape, 4), dtype="float32")
    rgba[selected] = (209 / 255, 0, 209 / 255, .55)
    axis.imshow(rgba, extent=spatial["extent"], origin="upper", interpolation="nearest", rasterized=True, zorder=4)


def probability_panel(axis: plt.Axes, spatial: dict[str, Any]) -> Any:
    image = axis.imshow(spatial["probability"], extent=spatial["extent"], origin="upper", interpolation="nearest",
                        cmap=probability_colormap("white"), vmin=0, vmax=1, rasterized=True)
    top10_overlay(axis, spatial)
    axis.set_title(f"{MODEL_NAME} · 2025 probability", fontsize=8)
    return image


def finish_figure(fig: plt.Figure, axes: Any, spatial: dict[str, Any], kind: str,
                  output_dir: Path, preview_dpi: int, publication_dpi: int) -> dict[str, object]:
    label = region_label(spatial["region"])
    for panel, axis in zip("ab", axes, strict=True):
        style_map(axis, spatial, panel)
    fig.suptitle(label, fontsize=10, fontweight="bold", y=.97)
    fig.legend(handles=[Patch(facecolor=HIGH_TAIL_COLOR, alpha=.55,
               label=f"HVL-Net: within-{label} top 10% (native-grid threshold {spatial['threshold']:.3f})")],
               loc="lower center", bbox_to_anchor=(.5, .025), fontsize=6.4)
    stem = REGIONAL_STEMS[(spatial["region"], kind)]
    rows = [spatial["metadata"]]
    if kind == KINDS[2]:
        rows = [{**spatial["metadata"], "clcd_class_code": code, "clcd_class_label": CLCD_LABELS[code],
                 "display_class_fraction": float(np.mean(spatial["clcd"].compressed() == code))}
                for code in CLCD_LABELS if np.any(spatial["clcd"].compressed() == code)]
    write_source_data(pd.DataFrame(rows), output_dir / "source_data" / f"{stem}.csv")
    array_path = output_dir / "source_data" / f"{label}_validation_display_arrays.npz"
    if kind == KINDS[0]:
        np.savez_compressed(array_path, probability=spatial["probability"].filled(np.nan),
                            valid=spatial["valid"], top10=spatial["top10"], historical=spatial["historical"],
                            catcd=spatial["catcd"].filled(np.nan), clcd=spatial["clcd"].filled(0),
                            extent=np.asarray(spatial["extent"]), transform=np.asarray(list(spatial["transform"])[:6]))
    record = export_figure_bundle(fig, output_dir / "figures" / stem,
                                 preview_dpi=preview_dpi, publication_dpi=publication_dpi, raster_panel=True)
    record["source_data"] = str((output_dir / "source_data" / f"{stem}.csv").relative_to(PROJECT_ROOT))
    record["display_arrays"] = str(array_path.relative_to(PROJECT_ROOT))
    return record
