"""Independent process/structure validation for generalized ecotone maps.

This script deliberately separates three questions:

1. MCD12Q2: is high predicted probability enriched for an independent
   land-surface phenology transition score?
2. CATCD: is high predicted probability enriched for an independent,
   continuous tree-cover structural gradient?
3. CLCD/WorldCover: is probability spuriously elevated on the vegetation
   side of built-up boundaries?

The first two are clean external concordance checks.  Land-cover products are
used only by the isolated negative-control branch and never contribute to
``generalized_ecotone_clean_score``, model selection, or a positive label.
All comparisons use a common equal-area grid and spatial-block bootstrap.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import rasterio
from affine import Affine
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject, transform_bounds


EQUAL_AREA_CRS = "EPSG:6933"
MCD12Q2_BANDS = (
    "NumCycles",
    "Greenup_1",
    "Peak_1",
    "Dormancy_1",
    "EVI_Amplitude_1",
    "EVI_Area_1",
    "QA_Overall_1",
)
WORLDCOVER_BUILT = (50,)
WORLDCOVER_VEGETATION = (10, 20, 30, 40, 90, 95, 100)
CLCD_BUILT = (8,)
CLCD_VEGETATION = (1, 2, 3, 4, 9)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prediction",
        default=(
            "artifacts/runs/process/M3/seed_17/final_test/predictions/"
            "IM_2025_boundary_prob.tif"
        ),
    )
    parser.add_argument("--prediction-year", type=int, default=2025)
    parser.add_argument(
        "--task-domain-mask",
        default="data/ecotone_prior/IM/non_built_task_domain_mask_IM.tif",
    )
    parser.add_argument(
        "--mcd12q2",
        default=None,
        help=(
            "Seven-band MCD12Q2 GeoTIFF in the fixed order NumCycles, "
            "Greenup_1, Peak_1, Dormancy_1, EVI_Amplitude_1, EVI_Area_1, "
            "QA_Overall_1. Band descriptions are used when present."
        ),
    )
    parser.add_argument("--mcd-year", type=int, default=2024)
    parser.add_argument("--mcd-max-qa", type=int, choices=(0, 1, 2, 3), default=1)
    parser.add_argument("--catcd", default=None, help="CATCD GeoTIFF.")
    parser.add_argument("--catcd-year", type=int, default=2025)
    parser.add_argument("--catcd-band", type=int, default=1)
    parser.add_argument(
        "--catcd-uncertainty-band",
        type=int,
        default=0,
        help="Optional 1-based uncertainty band in the CATCD file; 0 disables it.",
    )
    parser.add_argument(
        "--catcd-max-uncertainty",
        type=float,
        default=None,
        help="Optional fixed uncertainty exclusion threshold.",
    )
    parser.add_argument(
        "--worldcover",
        default="data/worldcover/IM/worldcover_2021_V2_IM_500M.tif",
    )
    parser.add_argument("--worldcover-year", type=int, default=2021)
    parser.add_argument("--clcd", default=None)
    parser.add_argument("--clcd-year", type=int, default=2025)
    parser.add_argument("--resolution-m", type=float, default=1500.0)
    parser.add_argument("--minimum-valid-support", type=float, default=0.50)
    parser.add_argument(
        "--top-fractions", nargs="+", type=float, default=[0.05, 0.10, 0.20]
    )
    parser.add_argument("--main-top-fraction", type=float, default=0.10)
    parser.add_argument(
        "--block-km", nargs="+", type=float, default=[50.0, 100.0, 150.0]
    )
    parser.add_argument("--main-block-km", type=float, default=100.0)
    parser.add_argument(
        "--built-boundary-km", nargs="+", type=float, default=[1.5, 3.0]
    )
    parser.add_argument("--main-built-boundary-km", type=float, default=1.5)
    parser.add_argument("--built-background-inner-km", type=float, default=3.0)
    parser.add_argument("--built-background-outer-km", type=float, default=7.5)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20250908)
    parser.add_argument("--max-rank-cells", type=int, default=500_000)
    parser.add_argument(
        "--output-dir",
        default=(
            "artifacts/validation/external_process_structure/"
            "M3_seed17_IM2025"
        ),
    )
    return parser.parse_args()


def _write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    records = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for record in records:
        for key in record:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def _close_to(value: float, values: Sequence[float]) -> bool:
    return any(math.isclose(float(value), float(item), abs_tol=1.0e-9) for item in values)


def _validate_args(args: argparse.Namespace) -> None:
    if args.resolution_m <= 0:
        raise ValueError("resolution-m must be positive.")
    if not 0.0 <= args.minimum_valid_support <= 1.0:
        raise ValueError("minimum-valid-support must lie in [0, 1].")
    if args.bootstrap_replicates < 100:
        raise ValueError("Use at least 100 spatial-block bootstrap replicates.")
    if args.max_rank_cells < 100:
        raise ValueError("max-rank-cells must be at least 100.")
    if not all(0.0 < value < 1.0 for value in args.top_fractions):
        raise ValueError("Every top fraction must lie in (0, 1).")
    if not _close_to(args.main_top_fraction, args.top_fractions):
        raise ValueError("main-top-fraction must be included in top-fractions.")
    if not _close_to(args.main_block_km, args.block_km):
        raise ValueError("main-block-km must be included in block-km.")
    if not _close_to(args.main_built_boundary_km, args.built_boundary_km):
        raise ValueError(
            "main-built-boundary-km must be included in built-boundary-km."
        )
    if args.built_background_inner_km >= args.built_background_outer_km:
        raise ValueError("The built-background outer radius must exceed the inner radius.")
    for path in (args.prediction, args.task_domain_mask):
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    for path in (args.mcd12q2, args.catcd, args.worldcover, args.clcd):
        if path is not None and not Path(path).is_file():
            raise FileNotFoundError(path)


def _same_grid(first: rasterio.io.DatasetReader, second: rasterio.io.DatasetReader) -> bool:
    return (
        first.crs == second.crs
        and first.width == second.width
        and first.height == second.height
        and first.transform.almost_equals(second.transform)
    )


def _equal_area_grid_from_raster(
    path: Path, resolution_m: float
) -> tuple[Affine, int, int, dict[str, Any]]:
    with rasterio.open(path) as source:
        if source.crs is None:
            raise ValueError(f"Raster has no CRS: {path}")
        left, bottom, right, top = transform_bounds(
            source.crs, EQUAL_AREA_CRS, *source.bounds, densify_pts=41
        )
        grid_left = math.floor(left / resolution_m) * resolution_m
        grid_bottom = math.floor(bottom / resolution_m) * resolution_m
        grid_right = math.ceil(right / resolution_m) * resolution_m
        grid_top = math.ceil(top / resolution_m) * resolution_m
        width = int(round((grid_right - grid_left) / resolution_m))
        height = int(round((grid_top - grid_bottom) / resolution_m))
        metadata = {
            "source": str(path.resolve()),
            "source_crs": str(source.crs),
            "source_shape": [source.height, source.width],
            "source_resolution": [float(value) for value in source.res],
            "source_bounds": [float(value) for value in source.bounds],
        }
    return from_origin(grid_left, grid_top, resolution_m, resolution_m), width, height, metadata


def _reproject_weighted(
    values: np.ndarray,
    valid: np.ndarray,
    *,
    src_transform: Affine,
    src_crs: Any,
    target_transform: Affine,
    target_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    numerator = np.zeros(target_shape, dtype="float32")
    support = np.zeros(target_shape, dtype="float32")
    common = {
        "src_transform": src_transform,
        "src_crs": src_crs,
        "dst_transform": target_transform,
        "dst_crs": EQUAL_AREA_CRS,
        "src_nodata": None,
        "dst_nodata": 0.0,
        "resampling": Resampling.average,
        "num_threads": 2,
    }
    reproject(
        source=np.where(valid, values, 0.0).astype("float32"),
        destination=numerator,
        **common,
    )
    reproject(source=valid.astype("float32"), destination=support, **common)
    aggregated = np.divide(
        numerator,
        np.maximum(support, 1.0e-8),
        out=np.full(target_shape, np.nan, dtype="float32"),
        where=support > 0.0,
    )
    return aggregated, support


def _aggregate_probability(
    prediction_path: Path,
    task_domain_path: Path,
    target_transform: Affine,
    target_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    with rasterio.open(prediction_path) as prediction, rasterio.open(
        task_domain_path
    ) as domain:
        if not _same_grid(prediction, domain):
            raise ValueError(
                "Prediction and task-domain mask must share CRS, shape, and transform."
            )
        probability = prediction.read(1).astype("float32")
        domain_values = domain.read(1)
        valid = np.isfinite(probability) & (domain_values > 0)
        if prediction.nodata is not None:
            valid &= probability != float(prediction.nodata)
        if domain.nodata is not None:
            valid &= domain_values != domain.nodata
        valid &= (probability >= 0.0) & (probability <= 1.0)
        aggregated, support = _reproject_weighted(
            probability,
            valid,
            src_transform=prediction.transform,
            src_crs=prediction.crs,
            target_transform=target_transform,
            target_shape=target_shape,
        )
        metadata = {
            "prediction": str(prediction_path.resolve()),
            "task_domain_mask": str(task_domain_path.resolve()),
            "source_valid_pixels": int(valid.sum()),
            "task_domain_rule": "non-built analysis mask; no land-cover positive evidence",
        }
    return aggregated, support, metadata


def _band_index(source: rasterio.io.DatasetReader, name: str, fallback: int) -> int:
    descriptions = tuple(item or "" for item in source.descriptions)
    if name in descriptions:
        return descriptions.index(name) + 1
    if fallback <= source.count:
        return fallback
    raise ValueError(
        f"Missing band {name!r}; descriptions={descriptions}, count={source.count}."
    )


def _band_valid(
    source: rasterio.io.DatasetReader, band_index: int, values: np.ndarray
) -> np.ndarray:
    valid = source.read_masks(band_index) > 0
    valid &= np.isfinite(values)
    nodata = source.nodatavals[band_index - 1]
    if nodata is not None:
        valid &= values != float(nodata)
    return valid


def _finite_difference_gradient(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Return an edge-safe local gradient without interpolating across data gaps."""
    values = np.asarray(values, dtype="float64")
    valid = np.asarray(valid, dtype=bool) & np.isfinite(values)
    dx = np.full(values.shape, np.nan, dtype="float64")
    dy = np.full(values.shape, np.nan, dtype="float64")

    centered_x = valid[:, :-2] & valid[:, 2:]
    dx[:, 1:-1][centered_x] = np.abs(
        values[:, 2:][centered_x] - values[:, :-2][centered_x]
    ) / 2.0
    forward_x = valid[:, :-1] & valid[:, 1:]
    candidate = np.abs(values[:, 1:] - values[:, :-1])
    left_view = dx[:, :-1]
    use = forward_x & ~np.isfinite(left_view)
    left_view[use] = candidate[use]
    right_view = dx[:, 1:]
    use = forward_x & ~np.isfinite(right_view)
    right_view[use] = candidate[use]

    centered_y = valid[:-2, :] & valid[2:, :]
    dy[1:-1, :][centered_y] = np.abs(
        values[2:, :][centered_y] - values[:-2, :][centered_y]
    ) / 2.0
    forward_y = valid[:-1, :] & valid[1:, :]
    candidate = np.abs(values[1:, :] - values[:-1, :])
    upper_view = dy[:-1, :]
    use = forward_y & ~np.isfinite(upper_view)
    upper_view[use] = candidate[use]
    lower_view = dy[1:, :]
    use = forward_y & ~np.isfinite(lower_view)
    lower_view[use] = candidate[use]

    gradient = np.sqrt(np.nan_to_num(dx) ** 2 + np.nan_to_num(dy) ** 2)
    gradient[~valid | (~np.isfinite(dx) & ~np.isfinite(dy))] = np.nan
    return gradient.astype("float32")


def _robust_unit(values: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    selected = values[valid & np.isfinite(values)].astype("float64")
    if selected.size < 10:
        raise RuntimeError("Too few values to robustly normalize an external gradient.")
    lower, upper = np.percentile(selected, (5.0, 95.0))
    if upper <= lower:
        raise RuntimeError("External gradient is constant after masking.")
    scaled = np.clip((values - lower) / (upper - lower), 0.0, 1.0)
    scaled[~valid | ~np.isfinite(values)] = np.nan
    return scaled.astype("float32"), {
        "normalization_p05": float(lower),
        "normalization_p95": float(upper),
    }


def _mcd12q2_transition_score(
    path: Path,
    year: int,
    max_qa: int,
    target_transform: Affine,
    target_shape: tuple[int, int],
    minimum_support: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    with rasterio.open(path) as source:
        indices = {
            name: _band_index(source, name, offset + 1)
            for offset, name in enumerate(MCD12Q2_BANDS)
        }
        raw = {
            name: source.read(index).astype("float32")
            for name, index in indices.items()
        }
        valid = np.ones((source.height, source.width), dtype=bool)
        for name, index in indices.items():
            valid &= _band_valid(source, index, raw[name])
        epoch_offset = (date(int(year), 1, 1) - date(1970, 1, 1)).days
        greenup = raw["Greenup_1"] - float(epoch_offset)
        peak = raw["Peak_1"] - float(epoch_offset)
        dormancy = raw["Dormancy_1"] - float(epoch_offset)
        valid &= raw["NumCycles"] >= 1
        valid &= raw["QA_Overall_1"] <= int(max_qa)
        valid &= (greenup >= -120) & (greenup <= 550)
        valid &= (peak >= -120) & (peak <= 550)
        valid &= (dormancy >= -120) & (dormancy <= 550)
        valid &= (greenup <= peak) & (peak <= dormancy)
        valid &= raw["EVI_Amplitude_1"] > 0
        valid &= raw["EVI_Area_1"] > 0
        source_components = {
            "greenup_timing": greenup,
            "peak_timing": peak,
            "dormancy_timing": dormancy,
            "season_length": dormancy - greenup,
            "evi_amplitude": raw["EVI_Amplitude_1"],
            "evi_integral": raw["EVI_Area_1"],
        }
        projected: dict[str, np.ndarray] = {}
        support: np.ndarray | None = None
        for name, values in source_components.items():
            projected[name], current_support = _reproject_weighted(
                values,
                valid,
                src_transform=source.transform,
                src_crs=source.crs,
                target_transform=target_transform,
                target_shape=target_shape,
            )
            support = current_support if support is None else np.minimum(support, current_support)
        descriptions = [item or "" for item in source.descriptions]
        source_metadata = {
            "source": str(path.resolve()),
            "source_crs": str(source.crs),
            "source_shape": [source.height, source.width],
            "source_resolution": [float(value) for value in source.res],
            "band_indices": indices,
            "band_descriptions": descriptions,
            "source_high_quality_pixels": int(valid.sum()),
        }
    assert support is not None
    base_valid = support >= float(minimum_support)
    normalized_components: dict[str, np.ndarray] = {}
    normalization: dict[str, dict[str, float]] = {}
    for name, values in projected.items():
        gradient = _finite_difference_gradient(values, base_valid)
        component_valid = base_valid & np.isfinite(gradient)
        normalized_components[name], normalization[name] = _robust_unit(
            gradient, component_valid
        )
    stack = np.stack(list(normalized_components.values()), axis=0)
    finite_count = np.isfinite(stack).sum(axis=0)
    score = np.divide(
        np.nansum(stack, axis=0),
        np.maximum(finite_count, 1),
        out=np.full(target_shape, np.nan, dtype="float32"),
        where=finite_count >= 4,
    ).astype("float32")
    score_valid = base_valid & np.isfinite(score)
    metadata = {
        **source_metadata,
        "dataset": "MODIS/061/MCD12Q2",
        "year": int(year),
        "max_QA_Overall_1": int(max_qa),
        "date_encoding": "converted from days since 1970-01-01 to product-year-relative day",
        "score_definition": (
            "equal-weight mean of robust [P05,P95] local gradients for Greenup_1, "
            "Peak_1, Dormancy_1, season length, EVI amplitude, and EVI integral"
        ),
        "component_normalization": normalization,
        "valid_analysis_cells": int(score_valid.sum()),
    }
    return score, score_valid, metadata


def _local_standard_deviation(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    padded_values = np.pad(np.where(valid, values, 0.0), 1, mode="constant")
    padded_valid = np.pad(valid.astype("float32"), 1, mode="constant")
    total = np.zeros(values.shape, dtype="float64")
    total_sq = np.zeros(values.shape, dtype="float64")
    count = np.zeros(values.shape, dtype="float64")
    for row_offset in range(3):
        for col_offset in range(3):
            window = padded_values[
                row_offset : row_offset + values.shape[0],
                col_offset : col_offset + values.shape[1],
            ]
            available = padded_valid[
                row_offset : row_offset + values.shape[0],
                col_offset : col_offset + values.shape[1],
            ]
            total += window * available
            total_sq += window * window * available
            count += available
    mean = total / np.maximum(count, 1.0)
    variance = np.maximum(total_sq / np.maximum(count, 1.0) - mean * mean, 0.0)
    result = np.sqrt(variance).astype("float32")
    result[(count < 3) | ~valid] = np.nan
    return result


def _catcd_structure_score(
    path: Path,
    treecover_band: int,
    uncertainty_band: int,
    max_uncertainty: float | None,
    target_transform: Affine,
    target_shape: tuple[int, int],
    minimum_support: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], np.ndarray]:
    with rasterio.open(path) as source:
        if treecover_band < 1 or treecover_band > source.count:
            raise ValueError(f"CATCD tree-cover band {treecover_band} is unavailable.")
        treecover = source.read(treecover_band).astype("float32")
        valid = _band_valid(source, treecover_band, treecover)
        valid &= (treecover >= 0.0) & (treecover <= 100.0)
        uncertainty_used = uncertainty_band > 0
        uncertainty = None
        if uncertainty_used:
            if uncertainty_band > source.count:
                raise ValueError(
                    f"CATCD uncertainty band {uncertainty_band} is unavailable."
                )
            uncertainty = source.read(uncertainty_band).astype("float32")
            valid &= _band_valid(source, uncertainty_band, uncertainty)
            if max_uncertainty is not None:
                valid &= uncertainty <= float(max_uncertainty)
        aggregated, support = _reproject_weighted(
            treecover,
            valid,
            src_transform=source.transform,
            src_crs=source.crs,
            target_transform=target_transform,
            target_shape=target_shape,
        )
        metadata = {
            "source": str(path.resolve()),
            "source_crs": str(source.crs),
            "source_shape": [source.height, source.width],
            "source_resolution": [float(value) for value in source.res],
            "treecover_band": int(treecover_band),
            "uncertainty_band": int(uncertainty_band),
            "max_uncertainty": max_uncertainty,
            "source_valid_pixels": int(valid.sum()),
        }
    base_valid = support >= float(minimum_support)
    gradient = _finite_difference_gradient(aggregated, base_valid)
    score_valid = base_valid & np.isfinite(gradient)
    score, normalization = _robust_unit(gradient, score_valid)
    heterogeneity = _local_standard_deviation(aggregated, base_valid)
    metadata.update(
        {
            "score_definition": (
                "robust [P05,P95] local gradient magnitude of continuous tree-cover percentage"
            ),
            "normalization": normalization,
            "local_3x3_standard_deviation_is_secondary_only": True,
            "valid_analysis_cells": int(score_valid.sum()),
        }
    )
    return score, score_valid, metadata, heterogeneity


def _rankdata(values: np.ndarray) -> np.ndarray:
    unique, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    del unique
    ends = np.cumsum(counts, dtype="float64")
    starts = ends - counts
    average_ranks = (starts + 1.0 + ends) / 2.0
    return average_ranks[inverse]


def _spearman(
    first: np.ndarray, second: np.ndarray, max_cells: int, seed: int
) -> tuple[float, int]:
    valid = np.isfinite(first) & np.isfinite(second)
    first_values = first[valid].astype("float64")
    second_values = second[valid].astype("float64")
    if first_values.size > max_cells:
        rng = np.random.default_rng(int(seed))
        chosen = rng.choice(first_values.size, size=int(max_cells), replace=False)
        first_values = first_values[chosen]
        second_values = second_values[chosen]
    if first_values.size < 3:
        return float("nan"), int(first_values.size)
    first_rank = _rankdata(first_values)
    second_rank = _rankdata(second_values)
    if np.std(first_rank) == 0 or np.std(second_rank) == 0:
        return float("nan"), int(first_values.size)
    return float(np.corrcoef(first_rank, second_rank)[0, 1]), int(first_values.size)


def _decile_means(probability: np.ndarray, target: np.ndarray) -> tuple[list[float], float]:
    order = np.argsort(probability, kind="stable")
    groups = np.array_split(order, 10)
    means = [float(np.mean(target[group])) for group in groups if group.size]
    if len(means) < 3:
        return means, float("nan")
    rho, _ = _spearman(
        np.arange(len(means), dtype="float64"),
        np.asarray(means, dtype="float64"),
        max_cells=len(means),
        seed=0,
    )
    return means, rho


def _block_inverse(
    valid_mask: np.ndarray, transform: Affine, block_km: float
) -> tuple[np.ndarray, int]:
    rows, cols = np.where(valid_mask)
    x = (
        transform.a * (cols.astype("float64") + 0.5)
        + transform.b * (rows.astype("float64") + 0.5)
        + transform.c
    )
    y = (
        transform.d * (cols.astype("float64") + 0.5)
        + transform.e * (rows.astype("float64") + 0.5)
        + transform.f
    )
    block_m = float(block_km) * 1000.0
    pairs = np.column_stack(
        (np.floor(y / block_m).astype("int64"), np.floor(x / block_m).astype("int64"))
    )
    unique, inverse = np.unique(pairs, axis=0, return_inverse=True)
    return inverse, int(unique.shape[0])


def _block_sum(inverse: np.ndarray, values: np.ndarray, count: int) -> np.ndarray:
    return np.bincount(
        inverse, weights=np.asarray(values, dtype="float64"), minlength=count
    ).astype("float64")


def _bootstrap_continuous(
    target: np.ndarray,
    valid_mask: np.ndarray,
    high_mask: np.ndarray,
    transform: Affine,
    block_km: float,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    inverse, block_count = _block_inverse(valid_mask, transform, block_km)
    if block_count < 2:
        raise RuntimeError("Spatial bootstrap requires at least two occupied blocks.")
    target_values = target[valid_mask].astype("float64")
    high_values = high_mask[valid_mask].astype("float64")
    outside_values = 1.0 - high_values
    count_by_block = _block_sum(inverse, np.ones_like(target_values), block_count)
    target_by_block = _block_sum(inverse, target_values, block_count)
    high_count_by_block = _block_sum(inverse, high_values, block_count)
    high_target_by_block = _block_sum(inverse, target_values * high_values, block_count)
    outside_count_by_block = _block_sum(inverse, outside_values, block_count)
    outside_target_by_block = _block_sum(
        inverse, target_values * outside_values, block_count
    )
    rng = np.random.default_rng(int(seed))
    sampled = rng.integers(0, block_count, size=(int(replicates), block_count))

    def total(values: np.ndarray) -> np.ndarray:
        return values[sampled].sum(axis=1)

    total_count = total(count_by_block)
    total_target = total(target_by_block)
    high_count = total(high_count_by_block)
    outside_count = total(outside_count_by_block)
    high_mean = total(high_target_by_block) / np.maximum(high_count, 1.0)
    overall_mean = total_target / np.maximum(total_count, 1.0)
    outside_mean = total(outside_target_by_block) / np.maximum(outside_count, 1.0)
    enrichment = high_mean / np.maximum(overall_mean, 1.0e-12)
    contrast = high_mean - outside_mean
    enrichment_ci = np.percentile(enrichment[np.isfinite(enrichment)], (2.5, 97.5))
    contrast_ci = np.percentile(contrast[np.isfinite(contrast)], (2.5, 97.5))
    return {
        "block_km": float(block_km),
        "spatial_blocks": int(block_count),
        "target_enrichment_ci95_lower": float(enrichment_ci[0]),
        "target_enrichment_ci95_upper": float(enrichment_ci[1]),
        "target_contrast_ci95_lower": float(contrast_ci[0]),
        "target_contrast_ci95_upper": float(contrast_ci[1]),
        "bootstrap_probability_enrichment_gt_1": float(np.mean(enrichment > 1.0)),
        "bootstrap_probability_contrast_gt_0": float(np.mean(contrast > 0.0)),
        "bootstrap_replicates": int(replicates),
    }


def _continuous_rows(
    *,
    source_name: str,
    source_year: int,
    probability: np.ndarray,
    target: np.ndarray,
    valid_mask: np.ndarray,
    transform: Affine,
    top_fractions: Sequence[float],
    block_sizes: Sequence[float],
    replicates: int,
    seed: int,
    max_rank_cells: int,
) -> tuple[list[dict[str, Any]], dict[float, np.ndarray]]:
    if int(valid_mask.sum()) < 100:
        raise RuntimeError(f"{source_name} has fewer than 100 valid comparison cells.")
    probability_values = probability[valid_mask]
    target_values = target[valid_mask]
    rho, rank_cells = _spearman(
        probability_values, target_values, max_rank_cells, seed
    )
    deciles, decile_rho = _decile_means(probability_values, target_values)
    rows: list[dict[str, Any]] = []
    high_masks: dict[float, np.ndarray] = {}
    for top_fraction in top_fractions:
        threshold = float(np.quantile(probability_values, 1.0 - top_fraction))
        high = valid_mask & (probability >= threshold)
        high_masks[float(top_fraction)] = high
        high_target = target[high]
        outside_target = target[valid_mask & ~high]
        common = {
            "source": source_name,
            "source_year": int(source_year),
            "top_fraction_requested": float(top_fraction),
            "probability_threshold": threshold,
            "top_fraction_realized": float(high.sum() / valid_mask.sum()),
            "valid_cells": int(valid_mask.sum()),
            "high_probability_cells": int(high.sum()),
            "overall_mean_target": float(target_values.mean()),
            "mean_target_top_probability": float(high_target.mean()),
            "mean_target_outside_top": float(outside_target.mean()),
            "target_enrichment": float(high_target.mean() / max(target_values.mean(), 1e-12)),
            "target_contrast_top_vs_outside": float(
                high_target.mean() - outside_target.mean()
            ),
            "spearman_rho": rho,
            "spearman_cells": int(rank_cells),
            "probability_decile_target_means": json.dumps(deciles),
            "decile_monotonicity_spearman": decile_rho,
        }
        for block_km in block_sizes:
            bootstrap = _bootstrap_continuous(
                target,
                valid_mask,
                high,
                transform,
                block_km,
                replicates,
                seed
                + int(round(top_fraction * 10_000))
                + int(round(block_km * 10)),
            )
            rows.append({**common, **bootstrap})
    return rows, high_masks


def _reproject_categories(
    path: Path,
    target_transform: Affine,
    target_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    with rasterio.open(path) as source:
        raw = source.read(1)
        valid = source.read_masks(1) > 0
        if source.nodata is not None:
            valid &= raw != source.nodata
        destination = np.full(target_shape, -32768, dtype="int16")
        destination_valid = np.zeros(target_shape, dtype="uint8")
        reproject(
            source=raw.astype("int16"),
            destination=destination,
            src_transform=source.transform,
            src_crs=source.crs,
            dst_transform=target_transform,
            dst_crs=EQUAL_AREA_CRS,
            src_nodata=source.nodata,
            dst_nodata=-32768,
            resampling=Resampling.nearest,
            num_threads=2,
        )
        reproject(
            source=valid.astype("uint8"),
            destination=destination_valid,
            src_transform=source.transform,
            src_crs=source.crs,
            dst_transform=target_transform,
            dst_crs=EQUAL_AREA_CRS,
            src_nodata=0,
            dst_nodata=0,
            resampling=Resampling.nearest,
            num_threads=2,
        )
        metadata = {
            "source": str(path.resolve()),
            "source_crs": str(source.crs),
            "source_shape": [source.height, source.width],
            "source_resolution": [float(value) for value in source.res],
        }
    return destination, destination_valid > 0, metadata


def _dilate(mask: np.ndarray, iterations: int) -> np.ndarray:
    result = np.asarray(mask, dtype=bool).copy()
    for _ in range(max(int(iterations), 0)):
        padded = np.pad(result, 1, mode="constant", constant_values=False)
        expanded = np.zeros_like(result)
        for row_offset in range(3):
            for col_offset in range(3):
                expanded |= padded[
                    row_offset : row_offset + result.shape[0],
                    col_offset : col_offset + result.shape[1],
                ]
        result = expanded
    return result


def _built_control_masks(
    categories: np.ndarray,
    category_valid: np.ndarray,
    analysis_valid: np.ndarray,
    built_codes: Sequence[int],
    vegetation_codes: Sequence[int],
    boundary_km: float,
    background_inner_km: float,
    background_outer_km: float,
    resolution_m: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    built = category_valid & np.isin(categories, list(built_codes))
    vegetation = category_valid & np.isin(categories, list(vegetation_codes))

    def pixels(km: float) -> int:
        return max(1, int(math.ceil(float(km) * 1000.0 / float(resolution_m))))

    boundary_px = pixels(boundary_km)
    inner_px = max(boundary_px + 1, pixels(background_inner_km))
    outer_px = max(inner_px + 1, pixels(background_outer_km))
    near = _dilate(built, boundary_px)
    inner = _dilate(built, inner_px)
    outer = _dilate(built, outer_px)
    boundary = analysis_valid & vegetation & near & ~built
    background = analysis_valid & vegetation & outer & ~inner & ~built
    return boundary, background, {
        "boundary_pixels": boundary_px,
        "background_inner_pixels": inner_px,
        "background_outer_pixels": outer_px,
    }


def _bootstrap_two_group(
    probability: np.ndarray,
    high_mask: np.ndarray,
    boundary: np.ndarray,
    background: np.ndarray,
    transform: Affine,
    block_km: float,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    union = boundary | background
    inverse, block_count = _block_inverse(union, transform, block_km)
    if block_count < 2:
        raise RuntimeError("Built-boundary bootstrap requires at least two blocks.")
    probability_values = probability[union].astype("float64")
    high_values = high_mask[union].astype("float64")
    boundary_values = boundary[union].astype("float64")
    background_values = background[union].astype("float64")
    boundary_count = _block_sum(inverse, boundary_values, block_count)
    background_count = _block_sum(inverse, background_values, block_count)
    boundary_sum = _block_sum(
        inverse, probability_values * boundary_values, block_count
    )
    background_sum = _block_sum(
        inverse, probability_values * background_values, block_count
    )
    boundary_high = _block_sum(inverse, high_values * boundary_values, block_count)
    background_high = _block_sum(
        inverse, high_values * background_values, block_count
    )
    rng = np.random.default_rng(int(seed))
    sampled = rng.integers(0, block_count, size=(int(replicates), block_count))

    def total(values: np.ndarray) -> np.ndarray:
        return values[sampled].sum(axis=1)

    b_count = total(boundary_count)
    c_count = total(background_count)
    contrast = total(boundary_sum) / np.maximum(b_count, 1.0) - total(
        background_sum
    ) / np.maximum(c_count, 1.0)
    b_high = total(boundary_high)
    c_high = total(background_high)
    enrichment = (b_high / np.maximum(b_count, 1.0)) / np.maximum(
        c_high / np.maximum(c_count, 1.0), 1.0e-12
    )
    valid = (
        (b_count > 0)
        & (c_count > 0)
        & (c_high > 0)
        & np.isfinite(enrichment)
    )
    contrast_ci = np.percentile(contrast[valid], (2.5, 97.5))
    enrichment_ci = np.percentile(enrichment[valid], (2.5, 97.5))
    return {
        "block_km": float(block_km),
        "spatial_blocks": int(block_count),
        "probability_contrast_ci95_lower": float(contrast_ci[0]),
        "probability_contrast_ci95_upper": float(contrast_ci[1]),
        "top_probability_enrichment_ci95_lower": float(enrichment_ci[0]),
        "top_probability_enrichment_ci95_upper": float(enrichment_ci[1]),
        "bootstrap_probability_contrast_gt_0": float(np.mean(contrast[valid] > 0.0)),
        "bootstrap_probability_enrichment_gt_1": float(
            np.mean(enrichment[valid] > 1.0)
        ),
        "bootstrap_replicates_effective": int(valid.sum()),
    }


def _built_control_rows(
    *,
    source_name: str,
    source_year: int,
    categories: np.ndarray,
    category_valid: np.ndarray,
    probability: np.ndarray,
    analysis_valid: np.ndarray,
    transform: Affine,
    resolution_m: float,
    built_codes: Sequence[int],
    vegetation_codes: Sequence[int],
    boundary_widths: Sequence[float],
    background_inner_km: float,
    background_outer_km: float,
    top_fraction: float,
    block_sizes: Sequence[float],
    replicates: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[float, tuple[np.ndarray, np.ndarray]]]:
    vegetation_valid = (
        analysis_valid & category_valid & np.isin(categories, list(vegetation_codes))
    )
    if vegetation_valid.sum() < 100:
        raise RuntimeError(f"{source_name} has too little valid vegetation support.")
    threshold = float(
        np.quantile(probability[vegetation_valid], 1.0 - float(top_fraction))
    )
    high = vegetation_valid & (probability >= threshold)
    rows: list[dict[str, Any]] = []
    masks: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    for boundary_km in boundary_widths:
        boundary, background, pixel_radii = _built_control_masks(
            categories,
            category_valid,
            analysis_valid,
            built_codes,
            vegetation_codes,
            boundary_km,
            background_inner_km,
            background_outer_km,
            resolution_m,
        )
        masks[float(boundary_km)] = (boundary, background)
        if boundary.sum() < 20 or background.sum() < 20:
            rows.append(
                {
                    "source": source_name,
                    "source_year": int(source_year),
                    "boundary_km": float(boundary_km),
                    "status": "INSUFFICIENT_SUPPORT",
                    "boundary_cells": int(boundary.sum()),
                    "background_cells": int(background.sum()),
                    **pixel_radii,
                }
            )
            continue
        boundary_mean = float(probability[boundary].mean())
        background_mean = float(probability[background].mean())
        boundary_high = float(high[boundary].mean())
        background_high = float(high[background].mean())
        common = {
            "source": source_name,
            "source_year": int(source_year),
            "boundary_km": float(boundary_km),
            "status": "ANALYZED",
            "built_codes": ",".join(str(value) for value in built_codes),
            "vegetation_codes": ",".join(str(value) for value in vegetation_codes),
            "buffer_geometry": "Chebyshev/square dilation on equal-area grid",
            "background_inner_km_requested": float(background_inner_km),
            "background_outer_km_requested": float(background_outer_km),
            "top_fraction_requested": float(top_fraction),
            "probability_threshold_among_vegetation": threshold,
            "boundary_cells": int(boundary.sum()),
            "background_cells": int(background.sum()),
            "mean_probability_boundary": boundary_mean,
            "mean_probability_background": background_mean,
            "probability_contrast_boundary_minus_background": (
                boundary_mean - background_mean
            ),
            "top_probability_fraction_boundary": boundary_high,
            "top_probability_fraction_background": background_high,
            "top_probability_enrichment": boundary_high / max(background_high, 1e-12),
            **pixel_radii,
        }
        for block_km in block_sizes:
            bootstrap = _bootstrap_two_group(
                probability,
                high,
                boundary,
                background,
                transform,
                block_km,
                replicates,
                seed + int(round(boundary_km * 100)) + int(round(block_km * 10)),
            )
            lower_positive = (
                bootstrap["probability_contrast_ci95_lower"] > 0.0
                and bootstrap["top_probability_enrichment_ci95_lower"] > 1.0
            )
            upper_nonpositive = (
                bootstrap["probability_contrast_ci95_upper"] <= 0.0
                and bootstrap["top_probability_enrichment_ci95_upper"] <= 1.0
            )
            diagnostic = (
                "SHORTCUT_SIGNAL_DETECTED"
                if lower_positive
                else "NO_DETECTABLE_SHORTCUT"
                if upper_nonpositive
                else "INCONCLUSIVE"
            )
            rows.append({**common, **bootstrap, "diagnostic": diagnostic})
    return rows, masks


def _main_row(
    rows: Sequence[dict[str, Any]],
    main_top_fraction: float,
    main_block_km: float,
) -> dict[str, Any] | None:
    for row in rows:
        if (
            math.isclose(
                float(row.get("top_fraction_requested", -1)), main_top_fraction
            )
            and math.isclose(float(row.get("block_km", -1)), main_block_km)
        ):
            return row
    return None


def _main_control_row(
    rows: Sequence[dict[str, Any]], main_boundary_km: float, main_block_km: float
) -> dict[str, Any] | None:
    for row in rows:
        if row.get("status") != "ANALYZED":
            continue
        if math.isclose(float(row["boundary_km"]), main_boundary_km) and math.isclose(
            float(row["block_km"]), main_block_km
        ):
            return row
    return None


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    raise TypeError(type(value).__name__)


def _write_raster(
    path: Path,
    arrays: Sequence[np.ndarray],
    descriptions: Sequence[str],
    transform: Affine,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    layers = np.stack(
        [np.where(np.isfinite(array), array, -9999.0) for array in arrays], axis=0
    ).astype("float32")
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=layers.shape[1],
        width=layers.shape[2],
        count=layers.shape[0],
        dtype="float32",
        crs=EQUAL_AREA_CRS,
        transform=transform,
        nodata=-9999.0,
        compress="deflate",
        predictor=2,
    ) as destination:
        destination.write(layers)
        for index, description in enumerate(descriptions, start=1):
            destination.set_band_description(index, description)


def main() -> None:
    args = _parse_args()
    _validate_args(args)
    top_fractions = sorted({float(value) for value in args.top_fractions})
    block_sizes = sorted({float(value) for value in args.block_km})
    boundary_widths = sorted({float(value) for value in args.built_boundary_km})
    output_dir = Path(args.output_dir)
    tables_dir = output_dir / "tables"
    rasters_dir = output_dir / "rasters"
    output_dir.mkdir(parents=True, exist_ok=True)

    transform, width, height, grid_source = _equal_area_grid_from_raster(
        Path(args.prediction), float(args.resolution_m)
    )
    target_shape = (height, width)
    probability, probability_support, prediction_metadata = _aggregate_probability(
        Path(args.prediction),
        Path(args.task_domain_mask),
        transform,
        target_shape,
    )
    analysis_valid = (
        np.isfinite(probability)
        & (probability_support >= float(args.minimum_valid_support))
    )
    if analysis_valid.sum() < 100:
        raise RuntimeError("Fewer than 100 valid model cells remain on the analysis grid.")

    continuous_rows: list[dict[str, Any]] = []
    continuous_main: dict[str, Any] = {}
    continuous_metadata: dict[str, Any] = {}
    raster_arrays: list[np.ndarray] = [
        np.where(analysis_valid, probability, np.nan),
        np.where(np.isfinite(probability_support), probability_support, np.nan),
    ]
    raster_descriptions = ["model_probability", "valid_source_support"]

    if args.mcd12q2:
        score, source_valid, metadata = _mcd12q2_transition_score(
            Path(args.mcd12q2),
            int(args.mcd_year),
            int(args.mcd_max_qa),
            transform,
            target_shape,
            float(args.minimum_valid_support),
        )
        comparison_valid = analysis_valid & source_valid
        rows, high_masks = _continuous_rows(
            source_name="MCD12Q2_phenology_transition",
            source_year=int(args.mcd_year),
            probability=probability,
            target=score,
            valid_mask=comparison_valid,
            transform=transform,
            top_fractions=top_fractions,
            block_sizes=block_sizes,
            replicates=int(args.bootstrap_replicates),
            seed=int(args.seed) + 10_000,
            max_rank_cells=int(args.max_rank_cells),
        )
        continuous_rows.extend(rows)
        continuous_main["MCD12Q2"] = _main_row(
            rows, float(args.main_top_fraction), float(args.main_block_km)
        )
        continuous_metadata["MCD12Q2"] = metadata
        raster_arrays.extend(
            [np.where(comparison_valid, score, np.nan), high_masks[args.main_top_fraction].astype("float32")]
        )
        raster_descriptions.extend(["MCD12Q2_transition_score", "MCD12Q2_main_top_probability"])

    if args.catcd:
        score, source_valid, metadata, heterogeneity = _catcd_structure_score(
            Path(args.catcd),
            int(args.catcd_band),
            int(args.catcd_uncertainty_band),
            args.catcd_max_uncertainty,
            transform,
            target_shape,
            float(args.minimum_valid_support),
        )
        metadata["year"] = int(args.catcd_year)
        metadata["dataset"] = "CATCD"
        comparison_valid = analysis_valid & source_valid
        rows, high_masks = _continuous_rows(
            source_name="CATCD_treecover_structure_gradient",
            source_year=int(args.catcd_year),
            probability=probability,
            target=score,
            valid_mask=comparison_valid,
            transform=transform,
            top_fractions=top_fractions,
            block_sizes=block_sizes,
            replicates=int(args.bootstrap_replicates),
            seed=int(args.seed) + 20_000,
            max_rank_cells=int(args.max_rank_cells),
        )
        continuous_rows.extend(rows)
        continuous_main["CATCD"] = _main_row(
            rows, float(args.main_top_fraction), float(args.main_block_km)
        )
        continuous_metadata["CATCD"] = metadata
        raster_arrays.extend(
            [
                np.where(comparison_valid, score, np.nan),
                np.where(comparison_valid, heterogeneity, np.nan),
                high_masks[args.main_top_fraction].astype("float32"),
            ]
        )
        raster_descriptions.extend(
            ["CATCD_structure_gradient", "CATCD_local_std_secondary", "CATCD_main_top_probability"]
        )

    control_rows: list[dict[str, Any]] = []
    control_main: dict[str, Any] = {}
    control_metadata: dict[str, Any] = {}
    control_specs = []
    if args.worldcover:
        control_specs.append(
            (
                "WorldCover_built_boundary",
                Path(args.worldcover),
                int(args.worldcover_year),
                WORLDCOVER_BUILT,
                WORLDCOVER_VEGETATION,
            )
        )
    if args.clcd:
        control_specs.append(
            (
                "CLCD_built_boundary",
                Path(args.clcd),
                int(args.clcd_year),
                CLCD_BUILT,
                CLCD_VEGETATION,
            )
        )
    for offset, (name, path, year, built_codes, vegetation_codes) in enumerate(
        control_specs
    ):
        categories, category_valid, metadata = _reproject_categories(
            path, transform, target_shape
        )
        rows, masks = _built_control_rows(
            source_name=name,
            source_year=year,
            categories=categories,
            category_valid=category_valid,
            probability=probability,
            analysis_valid=analysis_valid,
            transform=transform,
            resolution_m=float(args.resolution_m),
            built_codes=built_codes,
            vegetation_codes=vegetation_codes,
            boundary_widths=boundary_widths,
            background_inner_km=float(args.built_background_inner_km),
            background_outer_km=float(args.built_background_outer_km),
            top_fraction=float(args.main_top_fraction),
            block_sizes=block_sizes,
            replicates=int(args.bootstrap_replicates),
            seed=int(args.seed) + 30_000 + offset * 10_000,
        )
        control_rows.extend(rows)
        control_main[name] = _main_control_row(
            rows, float(args.main_built_boundary_km), float(args.main_block_km)
        )
        metadata.update(
            {
                "year": year,
                "role": "isolated built-up-boundary negative control only",
                "built_codes": list(built_codes),
                "vegetation_codes": list(vegetation_codes),
            }
        )
        control_metadata[name] = metadata
        boundary, background = masks[float(args.main_built_boundary_km)]
        raster_arrays.extend([boundary.astype("float32"), background.astype("float32")])
        raster_descriptions.extend([f"{name}_belt", f"{name}_background_ring"])

    continuous_table = tables_dir / "continuous_process_structure_concordance.csv"
    control_table = tables_dir / "built_boundary_negative_controls.csv"
    _write_csv(continuous_table, continuous_rows)
    _write_csv(control_table, control_rows)
    raster_path = rasters_dir / f"external_validation_{int(args.resolution_m)}m.tif"
    _write_raster(raster_path, raster_arrays, raster_descriptions, transform)

    temporal_offsets = {
        key: int(args.prediction_year) - int(value["source_year"])
        for key, value in {
            **{k: v for k, v in continuous_main.items() if v is not None},
            **{k: v for k, v in control_main.items() if v is not None},
        }.items()
    }
    summary = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "verification_status": "ANALYZED",
        "overall_confidence": "CAUTION",
        "validation_type": "independent process/structure concordance plus isolated LC negative controls",
        "prediction_year": int(args.prediction_year),
        "analysis_grid": {
            "crs": EQUAL_AREA_CRS,
            "resolution_m": float(args.resolution_m),
            "shape": [height, width],
            "minimum_valid_support": float(args.minimum_valid_support),
            "valid_cells": int(analysis_valid.sum()),
            "valid_area_km2": float(
                analysis_valid.sum() * float(args.resolution_m) ** 2 / 1.0e6
            ),
            "grid_source": grid_source,
        },
        "prediction": prediction_metadata,
        "declared_primary_settings": {
            "top_fraction": float(args.main_top_fraction),
            "spatial_block_km": float(args.main_block_km),
            "built_boundary_km": float(args.main_built_boundary_km),
            "continuous_support_rule": (
                "target enrichment is supported when its spatial-block bootstrap "
                "95% CI lies entirely above 1"
            ),
            "negative_control_rule": (
                "SHORTCUT_SIGNAL_DETECTED only when both probability-contrast and "
                "top-probability-enrichment 95% CIs lie above their nulls"
            ),
        },
        "clean_external_concordance": continuous_main,
        "clean_external_metadata": continuous_metadata,
        "isolated_landcover_negative_controls": control_main,
        "landcover_control_metadata": control_metadata,
        "temporal_offset_prediction_minus_source_year": temporal_offsets,
        "explicit_exclusions": [
            "The 1:1,000,000 vegetation map is not used because its circa-2001 acquisition is temporally mismatched and its cartographic classes are not process-independent ground truth.",
            "WorldCover and CLCD never enter a positive target, clean score, model selection, or model input.",
            "No MCD12Q2 or CATCD-derived layer enters training or threshold selection.",
        ],
        "interpretation_limits": [
            "MCD12Q2 checks phenology-process concordance, not pixel-level ecotone classification accuracy.",
            "CATCD checks the tree-cover structural subtype and can also respond to ordinary forest edges, plantations, and disturbance.",
            "Built-up boundaries can contain real urban-rural ecological gradients; a positive result is a shortcut warning, not proof of model causation.",
            "Temporal offsets are reported explicitly and must not be described as same-year validation.",
        ],
        "outputs": [
            str(continuous_table.resolve()),
            str(control_table.resolve()),
            str(raster_path.resolve()),
        ],
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )

    clean_lines = []
    for name, row in continuous_main.items():
        if row is None:
            continue
        supported = float(row["target_enrichment_ci95_lower"]) > 1.0
        clean_lines.append(
            "- {name}: enrichment={value:.3f}, 95% CI=[{lower:.3f}, {upper:.3f}], "
            "Spearman rho={rho:.3f}; {status}.".format(
                name=name,
                value=float(row["target_enrichment"]),
                lower=float(row["target_enrichment_ci95_lower"]),
                upper=float(row["target_enrichment_ci95_upper"]),
                rho=float(row["spearman_rho"]),
                status="SUPPORTED" if supported else "NOT SUPPORTED/INCONCLUSIVE",
            )
        )
    if not clean_lines:
        clean_lines.append("- Not run: supply `--mcd12q2` and/or `--catcd`.")
    control_lines = []
    for name, row in control_main.items():
        if row is None:
            control_lines.append(f"- {name}: insufficient support or not analyzed.")
            continue
        control_lines.append(
            "- {name}: probability contrast={contrast:.4f} "
            "(95% CI [{lower:.4f}, {upper:.4f}]); top-probability enrichment={enrichment:.3f}; "
            "{diagnostic}.".format(
                name=name,
                contrast=float(row["probability_contrast_boundary_minus_background"]),
                lower=float(row["probability_contrast_ci95_lower"]),
                upper=float(row["probability_contrast_ci95_upper"]),
                enrichment=float(row["top_probability_enrichment"]),
                diagnostic=row["diagnostic"],
            )
        )
    if not control_lines:
        control_lines.append("- Not run: no WorldCover/CLCD input supplied.")

    report = f"""## Material Passport

- Origin Skill: academic-research-suite
- Origin Mode: validate
- Origin Date: {summary['created_at']}
- Verification Status: ANALYZED
- Version Label: external_validation_v1
- Overall Confidence: CAUTION

## Independent validation report

### Clean continuous concordance (not combined into model selection)

{chr(10).join(clean_lines)}

### Isolated built-up-boundary negative controls

{chr(10).join(control_lines)}

CLCD/WorldCover results are shortcut diagnostics only. They do not enter `generalized_ecotone_clean_score`, a positive label, or the model ranking.

### Evidence boundary

- MCD12Q2 is a process-proxy validation based on phenology timing and seasonal EVI2 dynamics.
- CATCD is a structural-subtype validation based on continuous tree-cover gradients.
- Source-to-prediction year offsets are recorded in `summary.json`; none is silently treated as same-year evidence.
- The circa-2001 1:1,000,000 vegetation map is intentionally excluded.

### Fallacy scan

- Coverage: 11/11 checked.
- Simpson's paradox: NOTE — aggregate concordance can differ among ecological subregions.
- Ecological fallacy: CAUTION — grid-level enrichment does not identify every cell as a true ecotone.
- Berkson's paradox: CAUTION — CATCD restricts inference to tree-cover-relevant landscapes.
- Collider bias: N/A — no covariate-adjusted causal model is fitted.
- Base-rate neglect: addressed by continuous enrichment and explicit negative-control prevalences.
- Regression to the mean: N/A — no extreme-group pre/post design is used.
- Survivorship bias: CAUTION — QA and valid-support masks define the analyzed sample.
- Look-elsewhere effect: CAUTION — sensitivities are exported; top-{float(args.main_top_fraction):.0%}, {float(args.main_block_km):g} km is declared primary.
- Garden of forking paths: CAUTION — thresholds are encoded in the command and summary, but this is not a prospective preregistration.
- Correlation is not causation: CAUTION — concordance and shortcut signals are not causal effects.
- Reverse causality: N/A — no directional causal claim is made.

### Reproducibility

- Equal-area grid, QA rule, class codes, spatial buffers, thresholds, and seeds are serialized in `summary.json` and the CSV tables.
- The GeoTIFF stores the exact comparison scores and primary control masks used by the report.
"""
    report_path = output_dir / "REPORT.md"
    report_path.write_text(report, encoding="utf-8")
    summary["outputs"].extend([str(summary_path.resolve()), str(report_path.resolve())])
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=_json_default))


if __name__ == "__main__":
    main()
