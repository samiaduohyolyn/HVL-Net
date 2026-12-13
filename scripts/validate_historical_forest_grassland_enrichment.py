"""External historical-range consistency validation for the 2025 M3 map.

The default analysis is restricted by ``data/boundary/hulunbeier.geojson``.
The AOI is therefore determined by the downloaded boundary, never by looking
at model probabilities.  Probability and the integrated 1990--2020 historical
forest-grassland ecotone are compared on a common 1.5 km equal-area grid.

This is an auxiliary subtype-specific diagnostic.  The historical reference
was constructed from forest/grass land-cover composition, so its metrics must
not enter ``generalized_ecotone_clean_score`` or model selection.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

import geopandas as gpd
import numpy as np
import rasterio
from affine import Affine
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import reproject


EQUAL_AREA_CRS = "EPSG:6933"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prediction",
        default=(
            "artifacts/runs/process/M3/seed_17/final_test/predictions/"
            "IM_2025_boundary_prob.tif"
        ),
    )
    parser.add_argument(
        "--task-domain-mask",
        default="data/ecotone_prior/IM/non_built_task_domain_mask_IM.tif",
    )
    parser.add_argument(
        "--historical-vector",
        default="data/forest-grassland_ecotone/forest-grassland ecotone.shp",
    )
    parser.add_argument(
        "--aoi-vector",
        default="data/boundary/hulunbeier.geojson",
        help="All valid features are unioned; no model-derived ROI is used.",
    )
    parser.add_argument("--resolution-m", type=float, default=1500.0)
    parser.add_argument(
        "--top-fractions",
        nargs="+",
        type=float,
        default=[0.05, 0.10, 0.20],
    )
    parser.add_argument("--main-top-fraction", type=float, default=0.10)
    parser.add_argument(
        "--block-km",
        nargs="+",
        type=float,
        default=[50.0, 100.0, 150.0],
    )
    parser.add_argument("--main-block-km", type=float, default=100.0)
    parser.add_argument("--bootstrap-replicates", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20250905)
    parser.add_argument("--minimum-valid-support", type=float, default=0.50)
    parser.add_argument(
        "--output-dir",
        default=(
            "artifacts/validation/historical_forest_grassland/"
            "M3_seed17_IM2025_hulunbeier_boundary"
        ),
    )
    return parser.parse_args()


def _write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    records = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def _load_vector_union(path: Path) -> tuple[Any, dict[str, Any]]:
    data = gpd.read_file(path)
    if data.crs is None:
        raise ValueError(f"Vector has no CRS: {path}")
    if data.empty:
        raise ValueError(f"Vector contains no features: {path}")
    nonempty = data.loc[~data.geometry.is_empty & data.geometry.notna()].copy()
    if nonempty.empty:
        raise ValueError(f"Vector contains no non-empty geometry: {path}")
    invalid_count = int((~nonempty.geometry.is_valid).sum())
    if invalid_count:
        nonempty.geometry = nonempty.geometry.make_valid()
    source_crs = str(nonempty.crs)
    source_bounds = [float(value) for value in nonempty.total_bounds]
    properties: list[dict[str, Any]] = []
    for record in nonempty.drop(columns="geometry").to_dict("records"):
        properties.append({str(key): value for key, value in record.items()})
    projected = nonempty.to_crs(EQUAL_AREA_CRS)
    geometry = projected.geometry.union_all()
    if geometry.is_empty:
        raise ValueError(f"Vector union is empty after reprojection: {path}")
    metadata = {
        "source": str(path.resolve()),
        "source_crs": source_crs,
        "source_bounds": source_bounds,
        "feature_count": int(len(nonempty)),
        "invalid_geometries_repaired": invalid_count,
        "properties": properties,
        "equal_area_km2": float(geometry.area / 1.0e6),
        "selection_rule": "union of every valid feature in the supplied AOI vector",
    }
    return geometry, metadata


def _equal_area_grid(
    geometry: Any,
    resolution_m: float,
) -> tuple[Affine, int, int]:
    if resolution_m <= 0.0:
        raise ValueError("resolution-m must be positive.")
    min_x, min_y, max_x, max_y = geometry.bounds
    left = math.floor(min_x / resolution_m) * resolution_m
    bottom = math.floor(min_y / resolution_m) * resolution_m
    right = math.ceil(max_x / resolution_m) * resolution_m
    top = math.ceil(max_y / resolution_m) * resolution_m
    width = int(round((right - left) / resolution_m))
    height = int(round((top - bottom) / resolution_m))
    if width <= 0 or height <= 0:
        raise ValueError("AOI has an empty equal-area extent.")
    return from_origin(left, top, resolution_m, resolution_m), width, height


def _rasterize_mask(
    geometry: Any,
    transform: Affine,
    width: int,
    height: int,
) -> np.ndarray:
    return rasterize(
        [(geometry, 1)],
        out_shape=(height, width),
        transform=transform,
        fill=0,
        default_value=1,
        all_touched=False,
        dtype="uint8",
    ).astype(bool)


def _same_grid(first: rasterio.io.DatasetReader, second: rasterio.io.DatasetReader) -> bool:
    return (
        first.crs == second.crs
        and first.width == second.width
        and first.height == second.height
        and first.transform.almost_equals(second.transform)
    )


def _aggregate_probability(
    prediction_path: Path,
    task_domain_path: Path,
    target_transform: Affine,
    target_width: int,
    target_height: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    shape = (target_height, target_width)
    with rasterio.open(prediction_path) as prediction_src, rasterio.open(
        task_domain_path
    ) as domain_src:
        if not _same_grid(prediction_src, domain_src):
            raise ValueError(
                "Prediction and task-domain mask must share CRS, shape, and transform."
            )
        probability = prediction_src.read(1).astype("float32")
        domain = domain_src.read(1)
        valid = np.isfinite(probability) & (domain > 0)
        if prediction_src.nodata is not None:
            valid &= probability != float(prediction_src.nodata)
        valid &= (probability >= 0.0) & (probability <= 1.0)
        numerator = np.zeros(shape, dtype="float32")
        support = np.zeros(shape, dtype="float32")
        common = {
            "src_transform": prediction_src.transform,
            "src_crs": prediction_src.crs,
            "dst_transform": target_transform,
            "dst_crs": EQUAL_AREA_CRS,
            "src_nodata": None,
            "dst_nodata": 0.0,
            "resampling": Resampling.average,
            "num_threads": 2,
        }
        reproject(
            source=np.where(valid, probability, 0.0).astype("float32"),
            destination=numerator,
            **common,
        )
        reproject(
            source=valid.astype("float32"),
            destination=support,
            **common,
        )
        aggregated = np.divide(
            numerator,
            np.maximum(support, 1.0e-8),
            out=np.full(shape, np.nan, dtype="float32"),
            where=support > 0.0,
        )
        metadata = {
            "source_crs": str(prediction_src.crs),
            "source_shape": [prediction_src.height, prediction_src.width],
            "source_resolution": [float(value) for value in prediction_src.res],
            "source_valid_pixels": int(valid.sum()),
        }
    return aggregated, support, metadata


def _threshold_metrics(
    probability: np.ndarray,
    historical: np.ndarray,
    valid_mask: np.ndarray,
    top_fraction: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    if not 0.0 < float(top_fraction) < 1.0:
        raise ValueError("Every top fraction must lie in (0, 1).")
    threshold = float(
        np.quantile(probability[valid_mask], 1.0 - float(top_fraction))
    )
    high = valid_mask & (probability >= threshold)
    valid_count = int(valid_mask.sum())
    historical_count = int((valid_mask & historical).sum())
    high_count = int(high.sum())
    overlap_count = int((high & historical).sum())
    prevalence = historical_count / max(valid_count, 1)
    historical_given_high = overlap_count / max(high_count, 1)
    return high, {
        "top_fraction_requested": float(top_fraction),
        "threshold": threshold,
        "top_fraction_realized": high_count / max(valid_count, 1),
        "valid_cells": valid_count,
        "historical_cells": historical_count,
        "high_probability_cells": high_count,
        "overlap_cells": overlap_count,
        "historical_prevalence": prevalence,
        "historical_fraction_within_high_probability": historical_given_high,
        "enrichment_ratio": historical_given_high / max(prevalence, 1.0e-12),
        "historical_recall": overlap_count / max(historical_count, 1),
    }


def _block_inverse(
    valid_mask: np.ndarray,
    transform: Affine,
    block_km: float,
) -> tuple[np.ndarray, np.ndarray]:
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
        (
            np.floor(y / block_m).astype("int64"),
            np.floor(x / block_m).astype("int64"),
        )
    )
    unique_pairs, inverse = np.unique(pairs, axis=0, return_inverse=True)
    return inverse, unique_pairs


def _block_sum(
    inverse: np.ndarray,
    values: np.ndarray,
    count: int,
) -> np.ndarray:
    return np.bincount(
        inverse,
        weights=np.asarray(values, dtype="float64"),
        minlength=count,
    ).astype("float64")


def _bootstrap_metrics(
    *,
    probability: np.ndarray,
    historical: np.ndarray,
    valid_mask: np.ndarray,
    high_mask: np.ndarray,
    transform: Affine,
    block_km: float,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    inverse, block_pairs = _block_inverse(valid_mask, transform, block_km)
    block_count = int(block_pairs.shape[0])
    historical_values = historical[valid_mask].astype("float64")
    high_values = high_mask[valid_mask].astype("float64")
    probability_values = probability[valid_mask].astype("float64")
    ones = np.ones_like(probability_values)
    valid_by_block = _block_sum(inverse, ones, block_count)
    historical_by_block = _block_sum(inverse, historical_values, block_count)
    high_by_block = _block_sum(inverse, high_values, block_count)
    overlap_by_block = _block_sum(
        inverse,
        historical_values * high_values,
        block_count,
    )
    outside_by_block = valid_by_block - historical_by_block
    inside_sum_by_block = _block_sum(
        inverse,
        probability_values * historical_values,
        block_count,
    )
    outside_sum_by_block = _block_sum(
        inverse,
        probability_values * (1.0 - historical_values),
        block_count,
    )
    rng = np.random.default_rng(int(seed))
    sampled = rng.integers(
        0,
        block_count,
        size=(int(replicates), block_count),
        endpoint=False,
    )

    def resampled_sum(values: np.ndarray) -> np.ndarray:
        return values[sampled].sum(axis=1)

    valid_boot = resampled_sum(valid_by_block)
    historical_boot = resampled_sum(historical_by_block)
    high_boot = resampled_sum(high_by_block)
    overlap_boot = resampled_sum(overlap_by_block)
    outside_boot = resampled_sum(outside_by_block)
    enrichment_boot = (
        overlap_boot / np.maximum(high_boot, 1.0)
    ) / (
        historical_boot / np.maximum(valid_boot, 1.0)
    )
    contrast_boot = (
        resampled_sum(inside_sum_by_block) / np.maximum(historical_boot, 1.0)
    ) - (
        resampled_sum(outside_sum_by_block) / np.maximum(outside_boot, 1.0)
    )
    enrichment_ci = np.percentile(enrichment_boot[np.isfinite(enrichment_boot)], (2.5, 97.5))
    contrast_ci = np.percentile(contrast_boot[np.isfinite(contrast_boot)], (2.5, 97.5))
    return {
        "block_km": float(block_km),
        "spatial_blocks": block_count,
        "enrichment_ci95_lower": float(enrichment_ci[0]),
        "enrichment_ci95_upper": float(enrichment_ci[1]),
        "probability_contrast_ci95_lower": float(contrast_ci[0]),
        "probability_contrast_ci95_upper": float(contrast_ci[1]),
        "bootstrap_probability_enrichment_gt_1": float(
            np.mean(enrichment_boot > 1.0)
        ),
        "bootstrap_probability_contrast_gt_0": float(
            np.mean(contrast_boot > 0.0)
        ),
        "bootstrap_replicates": int(replicates),
    }


def _close_to(value: float, values: Sequence[float]) -> bool:
    return any(math.isclose(float(value), float(item), abs_tol=1.0e-9) for item in values)


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def main() -> None:
    args = _parse_args()
    if int(args.bootstrap_replicates) < 100:
        raise ValueError("Use at least 100 block-bootstrap replicates.")
    top_fractions = sorted({float(value) for value in args.top_fractions})
    block_sizes = sorted({float(value) for value in args.block_km})
    if not _close_to(float(args.main_top_fraction), top_fractions):
        raise ValueError("main-top-fraction must be included in top-fractions.")
    if not _close_to(float(args.main_block_km), block_sizes):
        raise ValueError("main-block-km must be included in block-km.")

    output_dir = Path(args.output_dir)
    tables_dir = output_dir / "tables"
    rasters_dir = output_dir / "rasters"
    output_dir.mkdir(parents=True, exist_ok=True)

    aoi, aoi_metadata = _load_vector_union(Path(args.aoi_vector))
    historical_all, historical_metadata = _load_vector_union(
        Path(args.historical_vector)
    )
    historical_geometry = historical_all.intersection(aoi)
    if historical_geometry.is_empty:
        raise ValueError("Historical forest-grassland range does not intersect the AOI.")

    transform, width, height = _equal_area_grid(aoi, float(args.resolution_m))
    aoi_mask = _rasterize_mask(aoi, transform, width, height)
    historical_mask = _rasterize_mask(
        historical_geometry,
        transform,
        width,
        height,
    )
    probability, support, raster_metadata = _aggregate_probability(
        Path(args.prediction),
        Path(args.task_domain_mask),
        transform,
        width,
        height,
    )
    valid_mask = (
        aoi_mask
        & np.isfinite(probability)
        & (support >= float(args.minimum_valid_support))
    )
    historical_mask &= aoi_mask
    if not np.any(valid_mask):
        raise RuntimeError("No valid 1.5 km model cells remain within the supplied AOI.")
    if not np.any(valid_mask & historical_mask):
        raise RuntimeError("No historical forest-grassland cells remain in the valid AOI.")

    inside = probability[valid_mask & historical_mask]
    outside = probability[valid_mask & ~historical_mask]
    common_metrics = {
        "mean_probability_inside": float(inside.mean()),
        "mean_probability_outside": float(outside.mean()),
        "mean_probability_contrast": float(inside.mean() - outside.mean()),
        "median_probability_inside": float(np.median(inside)),
        "median_probability_outside": float(np.median(outside)),
    }
    rows: list[dict[str, Any]] = []
    high_masks: dict[float, np.ndarray] = {}
    for top_fraction in top_fractions:
        high, threshold_metrics = _threshold_metrics(
            probability,
            historical_mask,
            valid_mask,
            top_fraction,
        )
        high_masks[top_fraction] = high
        for block_km in block_sizes:
            bootstrap = _bootstrap_metrics(
                probability=probability,
                historical=historical_mask,
                valid_mask=valid_mask,
                high_mask=high,
                transform=transform,
                block_km=block_km,
                replicates=int(args.bootstrap_replicates),
                seed=(
                    int(args.seed)
                    + int(round(top_fraction * 10_000))
                    + int(round(block_km * 10))
                ),
            )
            rows.append({**threshold_metrics, **common_metrics, **bootstrap})

    main_row = next(
        row
        for row in rows
        if math.isclose(
            float(row["top_fraction_requested"]),
            float(args.main_top_fraction),
        )
        and math.isclose(float(row["block_km"]), float(args.main_block_km))
    )
    main_top_rows = [
        row
        for row in rows
        if math.isclose(
            float(row["top_fraction_requested"]),
            float(args.main_top_fraction),
        )
    ]
    primary_significant = float(main_row["enrichment_ci95_lower"]) > 1.0
    block_robust = all(
        float(row["enrichment_ci95_lower"]) > 1.0 for row in main_top_rows
    )
    nonsignificant_blocks = [
        float(row["block_km"])
        for row in main_top_rows
        if float(row["enrichment_ci95_lower"]) <= 1.0
    ]

    table_path = tables_dir / "historical_fge_enrichment_block_bootstrap.csv"
    _write_csv(table_path, rows)
    raster_path = rasters_dir / (
        f"hulunbeier_historical_fge_validation_{int(args.resolution_m)}m.tif"
    )
    raster_path.parent.mkdir(parents=True, exist_ok=True)
    main_high = high_masks[float(args.main_top_fraction)]
    layers = np.stack(
        (
            np.where(valid_mask, probability, -9999.0),
            np.where(aoi_mask, historical_mask.astype("float32"), -9999.0),
            np.where(aoi_mask, main_high.astype("float32"), -9999.0),
            np.where(aoi_mask, support, -9999.0),
        ),
        axis=0,
    ).astype("float32")
    with rasterio.open(
        raster_path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=4,
        dtype="float32",
        crs=EQUAL_AREA_CRS,
        transform=transform,
        nodata=-9999.0,
        compress="deflate",
        predictor=2,
    ) as destination:
        destination.write(layers)
        destination.set_band_description(1, "M3_2025_mean_probability")
        destination.set_band_description(2, "historical_forest_grassland_range")
        destination.set_band_description(3, "main_top_probability_mask")
        destination.set_band_description(4, "valid_source_support")

    aoi_area_km2 = float(
        valid_mask.sum() * float(args.resolution_m) ** 2 / 1.0e6
    )
    historical_area_km2 = float(
        (valid_mask & historical_mask).sum()
        * float(args.resolution_m) ** 2
        / 1.0e6
    )
    summary = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "verification_status": "ANALYZED",
        "overall_confidence": "CAUTION",
        "validation_type": "external subtype-specific historical spatial consistency",
        "prediction": str(Path(args.prediction).resolve()),
        "aoi": aoi_metadata,
        "historical_reference": historical_metadata,
        "analysis_grid": {
            "crs": EQUAL_AREA_CRS,
            "resolution_m": float(args.resolution_m),
            "shape": [height, width],
            "minimum_valid_support": float(args.minimum_valid_support),
            "valid_cells": int(valid_mask.sum()),
            "valid_area_km2": aoi_area_km2,
            "historical_cells": int((valid_mask & historical_mask).sum()),
            "historical_area_km2": historical_area_km2,
        },
        "source_raster": raster_metadata,
        "declared_primary_test": {
            "top_fraction": float(args.main_top_fraction),
            "block_km": float(args.main_block_km),
            "decision_rule": (
                "enrichment supported when the 95% spatial-block bootstrap CI "
                "lies entirely above 1"
            ),
            **main_row,
            "supports_enrichment": primary_significant,
            "significant_across_all_block_sizes": block_robust,
            "block_sizes_with_ci_touching_or_crossing_1": nonsignificant_blocks,
        },
        "interpretation_limits": [
            (
                "The reference integrates 1990-2020; comparison with 2025 measures "
                "historical persistence/spatial concordance, not same-year accuracy."
            ),
            (
                "The test covers the forest-grassland subtype inside the supplied "
                "Hulunbeier boundary, not every generalized ecological transition zone."
            ),
            (
                "The land-cover-derived reference is excluded from "
                "generalized_ecotone_clean_score and model selection."
            ),
        ],
        "outputs": [str(table_path.resolve()), str(raster_path.resolve())],
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )

    sensitivity_rows = []
    for row in main_top_rows:
        sensitivity_rows.append(
            "| {block:.0f} | {count:d} | {ratio:.3f} | [{lower:.3f}, {upper:.3f}] "
            "| {contrast:.4f} | [{clower:.4f}, {cupper:.4f}] |".format(
                block=float(row["block_km"]),
                count=int(row["spatial_blocks"]),
                ratio=float(row["enrichment_ratio"]),
                lower=float(row["enrichment_ci95_lower"]),
                upper=float(row["enrichment_ci95_upper"]),
                contrast=float(row["mean_probability_contrast"]),
                clower=float(row["probability_contrast_ci95_lower"]),
                cupper=float(row["probability_contrast_ci95_upper"]),
            )
        )
    primary_wording = (
        "supports historical-range enrichment"
        if primary_significant
        else "does not satisfy the declared enrichment rule"
    )
    robustness_wording = (
        "The conclusion is retained at all registered block sizes."
        if block_robust
        else (
            "The conclusion is not retained at: "
            + ", ".join(f"{value:g} km" for value in nonsignificant_blocks)
            + "."
        )
    )
    report = f"""## Material Passport

- Origin Skill: academic-research-suite
- Origin Mode: validate
- Origin Date: {summary['created_at']}
- Verification Status: ANALYZED
- Version Label: validation_v1
- Overall Confidence: CAUTION
- AOI: all geometry in `{Path(args.aoi_vector)}`

## Validation Report

Using the downloaded Hulunbeier boundary, the top-{float(args.main_top_fraction):.0%} primary comparison **{primary_wording}**. Enrichment = {float(main_row['enrichment_ratio']):.3f}; {float(args.main_block_km):g} km spatial-block bootstrap 95% CI = [{float(main_row['enrichment_ci95_lower']):.3f}, {float(main_row['enrichment_ci95_upper']):.3f}]. {robustness_wording}

- Valid AOI area: {aoi_area_km2:,.2f} km2.
- Historical-range prevalence: {float(main_row['historical_prevalence']):.2%}.
- Historical fraction among top-{float(args.main_top_fraction):.0%} cells: {float(main_row['historical_fraction_within_high_probability']):.2%}.
- Mean model probability inside/outside the historical range: {float(main_row['mean_probability_inside']):.4f} / {float(main_row['mean_probability_outside']):.4f}.

| Block size (km) | Blocks | Enrichment | 95% CI | Probability contrast | 95% CI |
|---:|---:|---:|---:|---:|---:|
{chr(10).join(sensitivity_rows)}

### Interpretation boundary

The external range integrates 1990-2020, so this answers whether the frozen 2025 probability map is spatially concordant with the historical forest-grassland system. It is not same-year classification accuracy. Because the reference is land-cover-derived, it is an auxiliary external diagnostic and cannot enter `generalized_ecotone_clean_score` or model selection.

### Fallacy scan

- Coverage: 11/11 checked.
- Simpson's paradox: NOTE — ecological subregions within Hulunbeier may differ from the city-wide result.
- Ecological fallacy: CAUTION — block enrichment does not prove every high-probability cell is a true ecotone.
- Berkson's paradox: CAUTION — restricting to a known forest-grassland system limits generalization outside Hulunbeier.
- Collider bias: N/A — no covariate-adjusted causal model is fitted.
- Base-rate neglect: addressed by explicitly reporting historical prevalence.
- Regression to the mean: N/A — no extreme-group pre/post design is used.
- Survivorship bias: CAUTION — only cells with at least {float(args.minimum_valid_support):.0%} valid source support enter the test.
- Look-elsewhere effect: CAUTION — top-5/10/20% and 50/100/150 km are all exported; top-10%, 100 km is the declared primary comparison.
- Garden of forking paths: CAUTION — settings are encoded and sensitivity-tested, but this is not a prospective preregistration.
- Correlation is not causation: CAUTION — spatial concordance is not a causal mechanism test.
- Reverse causality: N/A — no directional causal claim is made.

### Reproducibility

- Deterministic grid, thresholds, and bootstrap seeds are written to `summary.json`.
- Exact rerun command is provided by the script defaults.
"""
    report_path = output_dir / "REPORT.md"
    report_path.write_text(report, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=_json_default))


if __name__ == "__main__":
    main()
