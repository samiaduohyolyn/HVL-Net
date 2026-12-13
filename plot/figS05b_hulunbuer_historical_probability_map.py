"""Draw Fig. S5b: Hulunbuer historical-zone probability-map validation."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
from pyproj import Transformer

from plot.plot_colormaps import probability_colormap
from plot.publication_figure_common import (
    MODEL_GROUP,
    VALIDATION_ROOT,
    parse_figure_args,
    require_paths,
)
from plot.publication_utils import export_figure_bundle, setup_publication_style, write_source_data


PROBABILITY_CMAP = probability_colormap(masked_color="white")
HISTORICAL_COLOR = "#377EB8"
HIGH_COLOR = "#E69F00"
OVERLAP_COLOR = "#7A3E9D"
NEUTRAL_COLOR = "#E4E4E4"
PRIMARY_COLOR = "#0F4D92"
SENSITIVITY_COLOR = "#7A8793"


def _overlap_categories(
    historical: np.ndarray,
    high_probability: np.ndarray,
    valid: np.ndarray,
) -> np.ma.MaskedArray:
    """Encode 0=other, 1=historical only, 2=top only, 3=overlap."""
    if not (historical.shape == high_probability.shape == valid.shape):
        raise ValueError("Historical, high-probability, and valid masks must align.")
    categories = np.zeros(valid.shape, dtype="uint8")
    categories[historical & ~high_probability & valid] = 1
    categories[~historical & high_probability & valid] = 2
    categories[historical & high_probability & valid] = 3
    return np.ma.array(categories, mask=~valid)


def _geographic_edges(
    transform: rasterio.Affine,
    width: int,
    height: int,
    source_crs: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Transform exact projected cell edges/centres to lon/lat without resampling."""
    x_edges = transform.c + np.arange(width + 1, dtype="float64") * transform.a
    y_edges = transform.f + np.arange(height + 1, dtype="float64") * transform.e
    x_centres = (x_edges[:-1] + x_edges[1:]) / 2.0
    y_centres = (y_edges[:-1] + y_edges[1:]) / 2.0
    transformer = Transformer.from_crs(source_crs, "EPSG:4326", always_xy=True)
    mid_x = float(np.mean(x_edges))
    mid_y = float(np.mean(y_edges))
    lon_edges, _ = transformer.transform(x_edges, np.full_like(x_edges, mid_y))
    _, lat_edges = transformer.transform(np.full_like(y_edges, mid_x), y_edges)
    lon_centres, _ = transformer.transform(
        x_centres,
        np.full_like(x_centres, mid_y),
    )
    _, lat_centres = transformer.transform(
        np.full_like(y_centres, mid_x),
        y_centres,
    )
    return (
        np.asarray(lon_edges),
        np.asarray(lat_edges),
        np.asarray(lon_centres),
        np.asarray(lat_centres),
    )


def _read_spatial_inputs(
    raster_path: Path,
    boundary_path: Path,
) -> dict[str, Any]:
    with rasterio.open(raster_path) as source:
        if source.count != 4:
            raise ValueError(f"Expected four validation bands, found {source.count}.")
        expected_descriptions = (
            "M3_2025_mean_probability",
            "historical_forest_grassland_range",
            "main_top_probability_mask",
            "valid_source_support",
        )
        if source.descriptions != expected_descriptions:
            raise ValueError(
                "Unexpected band descriptions: " + repr(source.descriptions)
            )
        layers = source.read(masked=True)
        transform = source.transform
        source_crs = source.crs
        width = source.width
        height = source.height

    probability = np.asarray(layers[0].filled(np.nan), dtype="float64")
    layer_mask = np.ma.getmaskarray(layers[0])
    valid = np.isfinite(probability) & ~layer_mask
    historical = (np.asarray(layers[1].filled(0.0)) >= 0.5) & valid
    high_probability = (np.asarray(layers[2].filled(0.0)) >= 0.5) & valid
    valid_support = np.asarray(layers[3].filled(np.nan), dtype="float64")
    lon_edges, lat_edges, lon_centres, lat_centres = _geographic_edges(
        transform,
        width,
        height,
        source_crs,
    )

    boundary = gpd.read_file(boundary_path)
    if boundary.crs is None:
        raise ValueError("The boundary vector has no declared CRS.")
    boundary = boundary.loc[
        ~boundary.geometry.is_empty & boundary.geometry.notna()
    ].copy()
    if boundary.empty:
        raise ValueError("The boundary vector contains no usable geometry.")
    boundary = boundary.to_crs("EPSG:4326")

    return {
        "probability": probability,
        "historical": historical,
        "high_probability": high_probability,
        "valid": valid,
        "valid_support": valid_support,
        "lon_edges": lon_edges,
        "lat_edges": lat_edges,
        "lon_centres": lon_centres,
        "lat_centres": lat_centres,
        "boundary": boundary,
    }


def _select_primary_rows(metrics: pd.DataFrame) -> pd.DataFrame:
    required = {
        "top_fraction_requested",
        "block_km",
        "spatial_blocks",
        "enrichment_ratio",
        "enrichment_ci95_lower",
        "enrichment_ci95_upper",
        "bootstrap_replicates",
    }
    missing = sorted(required.difference(metrics.columns))
    if missing:
        raise ValueError("Metrics table is missing columns: " + ", ".join(missing))
    rows = metrics.loc[np.isclose(metrics["top_fraction_requested"], 0.10)].copy()
    rows = rows.sort_values("block_km").reset_index(drop=True)
    if rows["block_km"].tolist() != [50.0, 100.0, 150.0]:
        raise ValueError("Expected registered block sizes of 50, 100, and 150 km.")
    return rows


def _style_map_axis(
    axis: plt.Axes,
    boundary: gpd.GeoDataFrame,
    *,
    show_ylabels: bool,
) -> None:
    minx, miny, maxx, maxy = boundary.total_bounds
    pad_x = (maxx - minx) * 0.015
    pad_y = (maxy - miny) * 0.015
    axis.set_xlim(minx - pad_x, maxx + pad_x)
    axis.set_ylim(miny - pad_y, maxy + pad_y)
    axis.set_xticks(
        np.arange(
            np.ceil(minx / 2.0) * 2.0,
            np.floor(maxx / 2.0) * 2.0 + 0.1,
            2.0,
        )
    )
    axis.set_yticks(np.arange(np.ceil(miny), np.floor(maxy) + 0.1, 1.0))
    mean_latitude = (miny + maxy) / 2.0
    axis.set_aspect(1.0 / np.cos(np.deg2rad(mean_latitude)))
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0f}°E"))
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0f}°N"))
    axis.tick_params(length=2.5, width=0.7, labelsize=6.5)
    if not show_ylabels:
        axis.tick_params(left=False, labelleft=False)
    for spine in axis.spines.values():
        spine.set_linewidth(0.7)
        spine.set_color("#4D4D4D")


def _plot_boundary(axis: plt.Axes, boundary: gpd.GeoDataFrame) -> None:
    boundary.boundary.plot(ax=axis, color="#272727", linewidth=0.65, zorder=8)


def _add_scale_bar(axis: plt.Axes, boundary: gpd.GeoDataFrame) -> None:
    minx, miny, maxx, maxy = boundary.total_bounds
    mean_latitude = (miny + maxy) / 2.0
    length_degrees = 100.0 / (111.32 * np.cos(np.deg2rad(mean_latitude)))
    x1 = maxx - 0.35
    x0 = x1 - length_degrees
    y = miny + 0.35
    axis.plot([x0, x1], [y, y], color="#272727", lw=1.4, zorder=10)
    axis.plot([x0, x0], [y - 0.04, y + 0.04], color="#272727", lw=1.0, zorder=10)
    axis.plot([x1, x1], [y - 0.04, y + 0.04], color="#272727", lw=1.0, zorder=10)
    axis.text((x0 + x1) / 2.0, y + 0.09, "100 km", ha="center", va="bottom", fontsize=6)


def _add_panel_label(axis: plt.Axes, label: str) -> None:
    axis.text(
        -0.055,
        1.025,
        label,
        transform=axis.transAxes,
        fontsize=9,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def _create_figure(
    spatial: dict[str, Any],
    primary_rows: pd.DataFrame,
    summary: dict[str, Any],
    *,
    probability_vmin: float,
    probability_vmax: float,
) -> plt.Figure:
    if not probability_vmin < probability_vmax:
        raise ValueError("probability-vmin must be smaller than probability-vmax.")

    figure = plt.figure(figsize=(183.0 / 25.4, 143.0 / 25.4), facecolor="white")
    grid = figure.add_gridspec(
        2,
        2,
        height_ratios=[1.55, 1.0],
        left=0.125,
        right=0.985,
        bottom=0.085,
        top=0.965,
        wspace=0.18,
        hspace=0.40,
    )
    axis_a = figure.add_subplot(grid[0, 0])
    axis_b = figure.add_subplot(grid[0, 1])
    axis_c = figure.add_subplot(grid[1, :])

    probability = np.ma.masked_invalid(spatial["probability"])
    probability_norm = Normalize(vmin=probability_vmin, vmax=probability_vmax, clip=True)
    probability_image = axis_a.pcolormesh(
        spatial["lon_edges"],
        spatial["lat_edges"],
        probability,
        cmap=PROBABILITY_CMAP,
        norm=probability_norm,
        shading="flat",
        rasterized=True,
        zorder=1,
    )
    axis_a.contour(
        spatial["lon_centres"],
        spatial["lat_centres"],
        spatial["historical"].astype("float32"),
        levels=[0.5],
        colors="white",
        linewidths=1.7,
        zorder=5,
    )
    axis_a.contour(
        spatial["lon_centres"],
        spatial["lat_centres"],
        spatial["historical"].astype("float32"),
        levels=[0.5],
        colors=HISTORICAL_COLOR,
        linewidths=0.9,
        zorder=6,
    )
    _plot_boundary(axis_a, spatial["boundary"])
    _style_map_axis(axis_a, spatial["boundary"], show_ylabels=True)
    _add_scale_bar(axis_a, spatial["boundary"])
    axis_a.set_title("2025 transition-zone probability", fontsize=8, pad=4)
    axis_a.legend(
        handles=[Line2D([0], [0], color=HISTORICAL_COLOR, lw=1.3, label="Historical range")],
        loc="upper left",
        fontsize=6.2,
        frameon=True,
        framealpha=0.88,
        facecolor="white",
        edgecolor="none",
        handlelength=1.8,
    )
    colorbar = figure.colorbar(
        probability_image,
        ax=axis_a,
        orientation="horizontal",
        fraction=0.055,
        pad=0.08,
        aspect=35,
    )
    colorbar.set_label("Model probability", fontsize=6.5, labelpad=2)
    colorbar.set_ticks([0.10, 0.20, 0.30, 0.40, 0.50, 0.60])
    colorbar.ax.tick_params(labelsize=6, length=2)
    colorbar.outline.set_linewidth(0.5)
    _add_panel_label(axis_a, "a")

    categories = _overlap_categories(
        spatial["historical"],
        spatial["high_probability"],
        spatial["valid"],
    )
    category_cmap = ListedColormap(
        [NEUTRAL_COLOR, HISTORICAL_COLOR, HIGH_COLOR, OVERLAP_COLOR]
    )
    category_norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], category_cmap.N)
    axis_b.pcolormesh(
        spatial["lon_edges"],
        spatial["lat_edges"],
        categories,
        cmap=category_cmap,
        norm=category_norm,
        shading="flat",
        rasterized=True,
        zorder=1,
    )
    _plot_boundary(axis_b, spatial["boundary"])
    _style_map_axis(axis_b, spatial["boundary"], show_ylabels=False)
    axis_b.set_title("Spatial overlap of the top 10%", fontsize=8, pad=4)
    axis_b.legend(
        handles=[
            Patch(facecolor=NEUTRAL_COLOR, edgecolor="none", label="Other valid area"),
            Patch(facecolor=HISTORICAL_COLOR, edgecolor="none", label="Historical only"),
            Patch(facecolor=HIGH_COLOR, edgecolor="none", label="Top 10% only"),
            Patch(facecolor=OVERLAP_COLOR, edgecolor="none", label="Overlap"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.075),
        ncol=2,
        fontsize=6.0,
        frameon=False,
        handlelength=1.4,
        columnspacing=0.8,
        borderpad=0.4,
        labelspacing=0.35,
    )
    _add_panel_label(axis_b, "b")

    block_sizes = primary_rows["block_km"].to_numpy(dtype="float64")
    estimates = primary_rows["enrichment_ratio"].to_numpy(dtype="float64")
    lower = primary_rows["enrichment_ci95_lower"].to_numpy(dtype="float64")
    upper = primary_rows["enrichment_ci95_upper"].to_numpy(dtype="float64")
    block_counts = primary_rows["spatial_blocks"].to_numpy(dtype="int64")
    y_positions = np.arange(len(primary_rows))[::-1]

    axis_c.axvline(1.0, color="#767676", ls="--", lw=1.0, zorder=0)
    primary_index = int(np.flatnonzero(np.isclose(block_sizes, 100.0))[0])
    primary_y = int(y_positions[primary_index])
    axis_c.axhspan(
        primary_y - 0.36,
        primary_y + 0.36,
        color=PRIMARY_COLOR,
        alpha=0.055,
        zorder=-1,
    )
    for index, (y, estimate, low, high) in enumerate(
        zip(y_positions, estimates, lower, upper, strict=True)
    ):
        is_primary = index == primary_index
        color = PRIMARY_COLOR if is_primary else SENSITIVITY_COLOR
        axis_c.plot([low, high], [y, y], color=color, lw=1.8 if is_primary else 1.4)
        axis_c.plot(
            estimate,
            y,
            marker="o" if is_primary else "s",
            ms=5.0 if is_primary else 4.0,
            color=color,
            markeredgecolor="white",
            markeredgewidth=0.5,
        )
        axis_c.text(
            high + 0.04,
            y,
            f"{estimate:.2f} [{low:.2f}, {high:.2f}]",
            va="center",
            ha="left",
            fontsize=6.4,
            color="#272727",
            fontweight="bold" if is_primary else "normal",
        )

    axis_c.set_yticks(y_positions)
    axis_c.set_yticklabels(
        [
            f"{block:.0f} km\nn = {count} blocks"
            for block, count in zip(block_sizes, block_counts, strict=True)
        ],
        fontsize=6.5,
        linespacing=0.95,
    )
    axis_c.set_xlim(0.85, max(3.25, float(upper.max()) + 0.45))
    axis_c.set_xticks([1.0, 1.5, 2.0, 2.5, 3.0])
    axis_c.set_ylim(-0.65, len(y_positions) - 0.35)
    axis_c.set_xlabel("Enrichment ratio (spatial-block bootstrap 95% CI)", fontsize=7)
    axis_c.set_title("Robustness to spatial-block size", fontsize=8, pad=14)
    axis_c.tick_params(axis="x", labelsize=6.5, length=3)
    axis_c.tick_params(axis="y", length=0)
    axis_c.spines["left"].set_visible(False)
    axis_c.text(
        1.01,
        1.035,
        "Primary analysis: 100 km",
        transform=axis_c.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.4,
        color=PRIMARY_COLOR,
        fontweight="bold",
    )
    primary = summary["declared_primary_test"]
    axis_c.text(
        0.0,
        1.035,
        (
            f"Historical prevalence = {primary['historical_prevalence'] * 100:.2f}%   |   "
            f"Historical fraction in top 10% = "
            f"{primary['historical_fraction_within_high_probability'] * 100:.2f}%   |   "
            f"B = {int(primary['bootstrap_replicates']):,}"
        ),
        transform=axis_c.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.25,
        color="#4D4D4D",
    )
    _add_panel_label(axis_c, "c")
    return figure


def draw(output_dir: Path, preview_dpi: int, publication_dpi: int) -> dict[str, object]:
    root = VALIDATION_ROOT / f"{MODEL_GROUP}_seed17_IM2025_hulunbeier_boundary"
    raster_path = root / "rasters" / "hulunbeier_historical_fge_validation_1500m.tif"
    metrics_path = root / "tables" / "historical_fge_enrichment_block_bootstrap.csv"
    summary_path = root / "summary.json"
    boundary_path = PROJECT_ROOT / "data" / "boundary" / "hulunbeier.geojson"
    require_paths([raster_path, metrics_path, summary_path, boundary_path])
    spatial = _read_spatial_inputs(raster_path, boundary_path)
    primary_rows = _select_primary_rows(pd.read_csv(metrics_path)).copy()
    primary_rows["source_path"] = str(metrics_path.relative_to(PROJECT_ROOT))
    write_source_data(
        primary_rows,
        output_dir / "source_data" / "figS05b_Hulunbuer_historical_map.csv",
    )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    fig = _create_figure(
        spatial,
        primary_rows,
        summary,
        probability_vmin=0.08,
        probability_vmax=0.60,
    )
    return export_figure_bundle(
        fig,
        output_dir / "figures" / "figS05b_Hulunbuer_historical_probability_map",
        preview_dpi=preview_dpi,
        publication_dpi=publication_dpi,
        raster_panel=True,
    )


def main() -> None:
    args = parse_figure_args(__doc__ or "")
    setup_publication_style()
    record = draw(args.output_dir.resolve(), args.preview_dpi, args.publication_dpi)
    print(record["files"]["png"])


if __name__ == "__main__":
    main()
