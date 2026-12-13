"""Shared non-plotting data, naming, and raster helpers for paper figures.

Each publication figure has its own executable module.  This module deliberately
contains no figure-construction function so one file never silently generates a
collection of unrelated plots.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from PIL import Image

from plot.plot_colormaps import probability_colormap


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT / "artifacts" / "reports" / "publication" / "experiment_figures_current"
)
PROCESS_ROOT = PROJECT_ROOT / "artifacts" / "runs" / "process"
COMPARISON_ROOT = PROJECT_ROOT / "artifacts" / "runs" / "comparisons"
GENERALIZATION_ROOT = PROJECT_ROOT / "artifacts" / "runs" / "generalization"
VALIDATION_ROOT = (
    PROJECT_ROOT / "artifacts" / "validation" / "external_process_structure"
)

# M3 remains the immutable experiment-registry identifier.  Only manuscript-facing
# text uses the descriptive name below.
MODEL_GROUP = "M3"
MODEL_NAME = "HVL-Net"
MODEL_LONG_NAME = "HydroVeg-LagNet"
SCORE_LABEL = r"$S_{\mathrm{EcoPACE}}$"
MODEL_COLOR = "#C62828"
MODEL_LIGHT_COLOR = "#F2B8B5"
TEXT_COLOR = "#222222"
NEUTRAL_COLOR = "#6F7782"
GRID_COLOR = "#E7E7E7"
SCORE_HEATMAP_CMAP = "Blues"

COMPONENTS = (
    "process_rank_score",
    "process_topk_score",
    "process_monotonicity_score",
    "process_contrast_score",
    "clean_probability_score",
    "morphology_quality_score",
)
COMPONENT_LABELS = (
    "Process\nrank",
    "Top-k",
    "Monotonicity",
    "Contrast",
    "Probability\nquality",
    "Morphology",
)
SEED_COLORS = {17: "#0072B2", 29: "#D55E00", 43: "#009E73"}
SEED_MARKERS = {17: "o", 29: "s", 43: "^"}
SEED_LINESTYLES = {17: "-", 29: "--", 43: ":"}

METHOD_MAPS = (
    (
        MODEL_NAME,
        "proposed",
        PROCESS_ROOT
        / MODEL_GROUP
        / "seed_17"
        / "final_test"
        / "predictions"
        / "IM_2025_boundary_prob.tif",
    ),
    (
        "U-TAE",
        "temporal_deep",
        COMPARISON_ROOT
        / "deep"
        / "utae_full"
        / "final_test"
        / "predictions"
        / "IM_utae_full_prob_final_test.tif",
    ),
    (
        "TSViT",
        "temporal_deep",
        COMPARISON_ROOT
        / "deep"
        / "tsvit_full"
        / "final_test"
        / "predictions"
        / "IM_tsvit_full_prob_final_test.tif",
    ),
    (
        "VistaFormer",
        "temporal_deep",
        COMPARISON_ROOT
        / "deep"
        / "vistaformer_full"
        / "final_test"
        / "predictions"
        / "IM_vistaformer_full_prob_final_test.tif",
    ),
    (
        "U-Net",
        "deep",
        COMPARISON_ROOT
        / "deep"
        / "unet_full"
        / "final_test"
        / "predictions"
        / "IM_unet_full_prob_final_test.tif",
    ),
    (
        "SegFormer-B2",
        "deep",
        COMPARISON_ROOT
        / "deep"
        / "segformer_b2_full"
        / "final_test"
        / "predictions"
        / "IM_segformer_b2_full_prob_final_test.tif",
    ),
    (
        "UNetFormer",
        "deep",
        COMPARISON_ROOT
        / "deep"
        / "unetformer_full"
        / "final_test"
        / "predictions"
        / "IM_unetformer_full_prob_final_test.tif",
    ),
    (
        "UNetMamba",
        "deep",
        COMPARISON_ROOT
        / "deep"
        / "unetmamba_full"
        / "final_test"
        / "predictions"
        / "IM_unetmamba_full_prob_final_test.tif",
    ),
    (
        "Random Forest",
        "classical",
        COMPARISON_ROOT
        / "classical"
        / "random_forest_full"
        / "final_test"
        / "predictions"
        / "IM_random_forest_full_prob_final_test.tif",
    ),
    (
        "XGBoost",
        "classical",
        COMPARISON_ROOT
        / "classical"
        / "xgboost_full"
        / "final_test"
        / "predictions"
        / "IM_xgboost_full_prob_final_test.tif",
    ),
)


def parse_figure_args(description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--preview-dpi", type=int, default=300)
    parser.add_argument("--publication-dpi", type=int, default=600)
    return parser.parse_args()


def require_paths(paths: Iterable[Path]) -> None:
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing frozen artifact(s): " + ", ".join(missing))


def read_metric_row(path: Path) -> dict[str, float]:
    table = pd.read_csv(path, nrows=1)
    if len(table) != 1:
        raise ValueError(f"Expected exactly one metrics row: {path}")
    row: dict[str, float] = {}
    for key, value in table.iloc[0].items():
        try:
            row[str(key)] = float(value)
        except (TypeError, ValueError):
            continue
    return row


def final_metrics_path(run_root: Path) -> Path:
    return run_root / "final_test" / "metrics" / "final_test_metrics.csv"


def load_process_final(groups: Iterable[str]) -> pd.DataFrame:
    allowed = {"M1", "M2", "M3"}
    rows: list[dict[str, Any]] = []
    for group in groups:
        if group not in allowed:
            raise ValueError(f"Unregistered architecture group requested: {group}")
        group_root = PROCESS_ROOT / group
        require_paths([group_root])
        for seed_dir in sorted(group_root.glob("seed_*")):
            path = final_metrics_path(seed_dir)
            if not path.exists():
                continue
            rows.append(
                {
                    "group": group,
                    "seed": int(seed_dir.name.split("_")[-1]),
                    "source": str(path.relative_to(PROJECT_ROOT)),
                    **read_metric_row(path),
                }
            )
    return pd.DataFrame(rows)


def validation_curve_for_run(root: Path) -> pd.DataFrame:
    """Read frozen validation scores without recomputing a registered metric."""
    compact = root / "tables" / "full_map_validation_curve.csv"
    if compact.exists():
        table = pd.read_csv(
            compact,
            usecols=["epoch", "step", "generalized_ecotone_clean_score"],
        )
        table["curve_source"] = str(compact.relative_to(PROJECT_ROOT))
        return table

    epoch_paths = sorted((root / "metrics").glob("threshold_sweep_epoch_*.csv"))
    if not epoch_paths:
        raise FileNotFoundError(f"No frozen validation curve found under {root}")
    rows: list[dict[str, Any]] = []
    for path in epoch_paths:
        epoch = int(path.stem.rsplit("_", 1)[1])
        table = pd.read_csv(
            path,
            usecols=["threshold", "generalized_ecotone_clean_score"],
        )
        selected = table.loc[np.isclose(table["threshold"], 0.3, atol=1.0e-9)]
        if len(selected) != 1:
            raise ValueError(f"Expected one threshold=0.3 row in {path}")
        rows.append(
            {
                "epoch": epoch,
                "step": epoch * 500,
                "generalized_ecotone_clean_score": float(
                    selected["generalized_ecotone_clean_score"].iloc[0]
                ),
                "curve_source": str(path.relative_to(PROJECT_ROOT)),
            }
        )
    return pd.DataFrame(rows).sort_values("epoch").reset_index(drop=True)


def _recover_probability_display_from_png(path: Path) -> np.ma.MaskedArray:
    """Recover display-only values from a fixed-scale probability preview."""
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    dark = np.max(rgb, axis=2) < 64
    row_candidates = np.flatnonzero(dark.sum(axis=1) > rgb.shape[1] * 0.45)
    col_candidates = np.flatnonzero(dark.sum(axis=0) > rgb.shape[0] * 0.35)

    def group_centres(indices: np.ndarray) -> list[int]:
        if indices.size == 0:
            return []
        split_points = np.flatnonzero(np.diff(indices) > 1) + 1
        return [int(round(float(group.mean()))) for group in np.split(indices, split_points)]

    rows = group_centres(row_candidates)
    cols = group_centres(col_candidates)
    if len(rows) < 2 or len(cols) < 2:
        raise ValueError(f"Could not identify the heatmap frame in preview: {path}")
    crop = rgb[rows[0] + 1 : rows[-1], cols[0] + 1 : cols[1]]
    if crop.size == 0:
        raise ValueError(f"Recovered an empty heatmap crop from preview: {path}")
    flat = crop.reshape(-1, 3)
    unique_rgb, inverse = np.unique(flat, axis=0, return_inverse=True)
    cmap = probability_colormap(masked_color="white")
    levels = np.linspace(0.0, 1.0, 4096, dtype=np.float32)
    lut = np.rint(cmap(levels)[:, :3] * 255.0).astype(np.int16)
    recovered_unique = np.empty(len(unique_rgb), dtype=np.float32)
    for start in range(0, len(unique_rgb), 4096):
        stop = min(start + 4096, len(unique_rgb))
        colors = unique_rgb[start:stop].astype(np.int16)
        distances = np.sum(
            (colors[:, None, :] - lut[None, :, :]).astype(np.int32) ** 2,
            axis=2,
        )
        recovered_unique[start:stop] = levels[np.argmin(distances, axis=1)]
    values = recovered_unique[inverse].reshape(crop.shape[:2])
    return np.ma.array(values, mask=np.all(crop >= 254, axis=2))


def load_probability_display(
    path: Path,
    *,
    boundary_path: Path | None = None,
    max_dimension: int = 1400,
    crop_to_boundary: bool = False,
) -> tuple[np.ma.MaskedArray, dict[str, Any]]:
    """Load one probability raster on a fixed scale and optional shared AOI crop."""
    import geopandas as gpd
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.errors import RasterioIOError
    from rasterio.features import rasterize
    from rasterio.transform import Affine

    path = path.resolve()
    require_paths([path])
    with rasterio.open(path) as dataset:
        scale = max(1, int(math.ceil(max(dataset.height, dataset.width) / max_dimension)))
        out_height = int(math.ceil(dataset.height / scale))
        out_width = int(math.ceil(dataset.width / scale))
        try:
            data = dataset.read(
                1,
                out_shape=(out_height, out_width),
                masked=True,
                resampling=Resampling.average,
            ).astype("float32")
            display_source = path
            reconstruction = "none"
        except RasterioIOError:
            preview_path = path.with_suffix(".png")
            require_paths([preview_path])
            data = _recover_probability_display_from_png(preview_path)
            out_height, out_width = data.shape
            scale = float(dataset.height) / float(out_height)
            display_source = preview_path
            reconstruction = "inverse_fixed_scale_colormap_from_png"

        transform = dataset.transform * Affine.scale(
            dataset.width / out_width,
            dataset.height / out_height,
        )
        city = path.name.split("_", 1)[0].upper()
        if boundary_path is None:
            boundary_path = PROJECT_ROOT / "data" / "boundary" / f"{city}_City.geojson"
        require_paths([boundary_path])
        boundary = gpd.read_file(boundary_path)
        if boundary.crs is None:
            boundary = boundary.set_crs("EPSG:4326")
        if boundary.crs != dataset.crs:
            boundary = boundary.to_crs(dataset.crs)
        geometries = [
            geometry
            for geometry in boundary.geometry
            if geometry is not None and not geometry.is_empty
        ]
        aoi = rasterize(
            [(geometry, 1) for geometry in geometries],
            out_shape=(out_height, out_width),
            transform=transform,
            fill=0,
            dtype="uint8",
        ).astype(bool)
        values = np.asarray(data.filled(np.nan), dtype="float32")
        mask = (~aoi) | (~np.isfinite(values))
        clipped = np.ma.array(
            np.clip(np.nan_to_num(values, nan=0.0), 0.0, 1.0),
            mask=mask,
        )
        crop_bounds: list[int] | None = None
        if crop_to_boundary:
            rows, cols = np.where(aoi)
            if rows.size == 0 or cols.size == 0:
                raise ValueError(f"Boundary does not overlap raster grid: {boundary_path}")
            pad = max(2, int(round(max(np.ptp(rows), np.ptp(cols)) * 0.025)))
            row0 = max(0, int(rows.min()) - pad)
            row1 = min(out_height, int(rows.max()) + pad + 1)
            col0 = max(0, int(cols.min()) - pad)
            col1 = min(out_width, int(cols.max()) + pad + 1)
            clipped = clipped[row0:row1, col0:col1]
            crop_bounds = [row0, row1, col0, col1]
        valid = clipped.compressed()
        if valid.size == 0:
            raise ValueError(f"No valid probabilities remain after clipping: {path}")
        stats = {
            "source": str(display_source.relative_to(PROJECT_ROOT)),
            "georeferencing_source": str(path.relative_to(PROJECT_ROOT)),
            "boundary_source": str(boundary_path.resolve().relative_to(PROJECT_ROOT)),
            "display_reconstruction": reconstruction,
            "display_scale": scale,
            "display_height": int(clipped.shape[0]),
            "display_width": int(clipped.shape[1]),
            "crop_bounds": crop_bounds,
            "valid_display_cells": int(valid.size),
            "mean": float(valid.mean()),
            "q10": float(np.quantile(valid, 0.10)),
            "median": float(np.quantile(valid, 0.50)),
            "q90": float(np.quantile(valid, 0.90)),
            "q99": float(np.quantile(valid, 0.99)),
        }
    return clipped, stats
