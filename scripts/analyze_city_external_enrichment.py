"""Descriptive city-level external diagnostics of an already frozen 2025 map.

References never enter labels, training, the clean score, or model selection.
The common 1.5 km equal-area grid and city AOIs are independent of predictions.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import reproject
from rasterio.windows import Window, from_bounds
from scipy.ndimage import distance_transform_edt

from plot.regional_validation_common import CATCD, CLCD, DOMAIN, HISTORICAL, PROBABILITY
from scripts.validate_external_process_structure_controls import _finite_difference_gradient, _robust_unit

CRS = "EPSG:6933"
RESOLUTION = 1500.0
MIN_SUPPORT = 0.50
VEGETATION_CODES = (1, 2, 3, 4, 9)
CITIES = (
    ("huhehaote", "Hohhot", "呼和浩特市"),
    ("baotou", "Baotou", "包头市"),
    ("hulunbeier", "Hulunbuer", "呼伦贝尔市"),
    ("chifeng", "Chifeng", "赤峰市"),
)


def _grid(geometry: Any) -> tuple[Affine, tuple[int, int]]:
    left, bottom, right, top = geometry.bounds
    left = math.floor(left / RESOLUTION) * RESOLUTION
    bottom = math.floor(bottom / RESOLUTION) * RESOLUTION
    right = math.ceil(right / RESOLUTION) * RESOLUTION
    top = math.ceil(top / RESOLUTION) * RESOLUTION
    return from_origin(left, top, RESOLUTION, RESOLUTION), (
        round((top - bottom) / RESOLUTION), round((right - left) / RESOLUTION)
    )


def _probability(geometry: Any, transform: Affine, shape: tuple[int, int],
                 prediction_path: Path = PROBABILITY) -> tuple[np.ndarray, np.ndarray]:
    with rasterio.open(prediction_path) as src, rasterio.open(DOMAIN) as domain:
        if src.crs != domain.crs or src.shape != domain.shape or not src.transform.almost_equals(domain.transform):
            raise ValueError("Probability and predeclared task domain are misaligned.")
        bounds = gpd.GeoSeries([geometry], crs=CRS).to_crs(src.crs).total_bounds
        request = from_bounds(*bounds, transform=src.transform)
        col0, row0 = math.floor(request.col_off) - 2, math.floor(request.row_off) - 2
        col1 = math.ceil(request.col_off + request.width) + 2
        row1 = math.ceil(request.row_off + request.height) + 2
        window = Window(col0, row0, col1 - col0, row1 - row0).intersection(Window(0, 0, src.width, src.height))
        raw = src.read(1, window=window, masked=True).astype("float32")
        task = domain.read(1, window=window, masked=True).filled(0)
        values = raw.filled(np.nan)
        valid = np.isfinite(values) & (values >= 0) & (values <= 1) & (task == 1)
        numerator, support = np.zeros(shape, "float32"), np.zeros(shape, "float32")
        kwargs = dict(src_transform=src.window_transform(window), src_crs=src.crs,
                      dst_transform=transform, dst_crs=CRS, resampling=Resampling.average,
                      src_nodata=None, dst_nodata=0, num_threads=2)
        reproject(np.where(valid, values, 0).astype("float32"), numerator, **kwargs)
        reproject(valid.astype("float32"), support, **kwargs)
    probability = np.divide(numerator, support, out=np.full(shape, np.nan, "float32"), where=support > 0)
    return probability, support


def _reference(path: Path, transform: Affine, shape: tuple[int, int], resampling: Resampling) -> np.ma.MaskedArray:
    # GDAL reads only intersecting source blocks and uses existing overviews.
    with rasterio.open(path) as src, WarpedVRT(
        src, crs=CRS, transform=transform, height=shape[0], width=shape[1],
        resampling=resampling, dtype="float32", nodata=-9999, warp_mem_limit=256,
    ) as warped:
        return warped.read(1, masked=True)


def _vegetation_interfaces(classes: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vegetation = valid & np.isin(classes, VEGETATION_CODES)
    edge = np.zeros(classes.shape, bool)
    horizontal = vegetation[:, :-1] & vegetation[:, 1:] & (classes[:, :-1] != classes[:, 1:])
    vertical = vegetation[:-1, :] & vegetation[1:, :] & (classes[:-1, :] != classes[1:, :])
    edge[:, :-1] |= horizontal
    edge[:, 1:] |= horizontal
    edge[:-1, :] |= vertical
    edge[1:, :] |= vertical
    # Four-neighbour class interfaces, plus one 1.5 km centre-distance buffer.
    band = (distance_transform_edt(~edge, sampling=RESOLUTION) <= RESOLUTION) & vegetation if edge.any() else edge.copy()
    return edge, band


def analyze_city(region: str, output_dir: Path, *, refresh: bool = False) -> dict[str, Any]:
    label = next(label for key, label, _ in CITIES if key == region)
    cache = output_dir / "source_data" / f"{label}_external_enrichment_1500m.npz"
    meta_path = output_dir / "source_data" / f"{label}_external_enrichment_1500m.json"
    if not refresh and cache.exists() and meta_path.exists():
        return json.loads(meta_path.read_text(encoding="utf-8"))
    boundary_path = PROJECT_ROOT / "data" / "boundary" / f"{region}.geojson"
    boundary = gpd.read_file(boundary_path)
    if boundary.crs is None:
        raise ValueError("City boundary lacks a CRS.")
    boundary = boundary.loc[boundary.geometry.notna() & ~boundary.geometry.is_empty].copy()
    boundary.geometry = boundary.geometry.make_valid()
    projected = boundary.to_crs(CRS)
    geometry = projected.geometry.union_all()
    transform, shape = _grid(geometry)
    inside = rasterize([(geometry, 1)], out_shape=shape, transform=transform, dtype="uint8").astype(bool)
    probability, support = _probability(geometry, transform, shape)
    print(f"{label}: probability aggregated; reading CATCD", flush=True)
    cover_masked = _reference(CATCD, transform, shape, Resampling.average)
    cover = cover_masked.filled(np.nan)
    cover_valid = ~np.ma.getmaskarray(cover_masked) & np.isfinite(cover) & (cover >= 0) & (cover <= 100)
    gradient = _finite_difference_gradient(cover, cover_valid)
    print(f"{label}: CATCD aggregated; reading CLCD", flush=True)
    classes_masked = _reference(CLCD, transform, shape, Resampling.mode)
    classes = classes_masked.filled(0).astype("uint8")
    class_valid = ~np.ma.getmaskarray(classes_masked) & np.isin(classes, np.arange(1, 10))
    interface, interface_band = _vegetation_interfaces(classes, class_valid)
    historical_data = gpd.read_file(HISTORICAL)
    if historical_data.crs is None:
        raise ValueError("Historical reference lacks a CRS.")
    historical_data = historical_data.loc[historical_data.geometry.notna() & ~historical_data.geometry.is_empty].copy()
    historical_data.geometry = historical_data.geometry.make_valid()
    historical_geometry = historical_data.to_crs(CRS).geometry.union_all().intersection(geometry)
    historical = rasterize([(historical_geometry, 1)], out_shape=shape, transform=transform, dtype="uint8").astype(bool) if not historical_geometry.is_empty else np.zeros(shape, bool)
    valid = inside & (support >= MIN_SUPPORT) & np.isfinite(probability) & cover_valid & np.isfinite(gradient) & class_valid
    if valid.sum() < 100:
        raise ValueError("Fewer than 100 common supported cells in city.")
    gradient_score, normalization = _robust_unit(gradient, valid)
    threshold = float(np.quantile(probability[valid], .9))
    top = valid & (probability >= threshold)
    targets = {"historical_range": historical.astype(float), "CATCD_treecover_gradient": gradient_score,
               "CLCD_vegetation_interface_1p5km": interface_band.astype(float)}
    rows = []
    for name, target in targets.items():
        background = float(target[valid].mean())
        selected = float(target[top].mean())
        rows.append(dict(region=region, city=label, reference=name, baseline_mean=background,
                         top10_mean=selected, enrichment=selected / background if background > 0 else None,
                         valid_cells=int(valid.sum()), top10_cells=int(top.sum()),
                         threshold=threshold, realized_top_fraction=float(top.sum() / valid.sum()),
                         resolution_m=RESOLUTION, statistics="descriptive; one frozen seed; no hypothesis test"))
    class_rows = []
    for code in range(1, 10):
        all_fraction = float(np.mean(classes[valid] == code))
        high_fraction = float(np.mean(classes[top] == code))
        class_rows.append(dict(city=label, class_code=code, baseline_fraction=all_fraction, top10_fraction=high_fraction,
                               enrichment=high_fraction / all_fraction if all_fraction > 0 else None))
    metadata = dict(region=region, city=label, grid_crs=CRS, transform=list(transform)[:6], shape=list(shape),
                    resolution_m=RESOLUTION, probability_threshold=threshold, top_fraction_requested=.1,
                    valid_cells=int(valid.sum()), top10_cells=int(top.sum()), common_area_km2=float(valid.sum() * 2.25),
                    common_valid_rule="city centre mask AND predeclared non-built model support >= 0.50 AND finite CATCD gradient AND valid CLCD class",
                    threshold_rule="90th percentile of area-averaged probability on the common city domain; >= includes ties",
                    probability_resampling="valid non-built weighted area mean; numerator / valid-source fraction",
                    catcd_resampling="area average of valid tree-cover percentages before finite-difference gradient",
                    catcd_gradient_definition="finite-difference gradient on 1.5 km grid, robust P05-P95 normalization within common city domain",
                    catcd_gradient_normalization=normalization,
                    clcd_resampling="categorical mode on the common 1.5 km grid",
                    clcd_interface_definition="4-neighbour unlike vegetation classes {1,2,3,4,9}, both cells marked; 1.5 km Euclidean centre-distance buffer restricted to vegetation",
                    historical_period="1990-2020 integrated reference range; rasterized by cell centre",
                    references_independent_of_model=True, model_registry="M3", model_seed=17, prediction_year=2025,
                    scope="isolated external descriptive diagnostics; excluded from clean score, labels, training and model selection",
                    limitations="historical subtype and temporal mismatch; CATCD structural proxy; CLCD class-interface diagnostic, not ecological ground truth; no formal significance inference",
                    sources={"boundary":str(boundary_path.relative_to(PROJECT_ROOT)), "probability":str(PROBABILITY.relative_to(PROJECT_ROOT)),
                             "task_domain":str(DOMAIN.relative_to(PROJECT_ROOT)), "historical":str(HISTORICAL.relative_to(PROJECT_ROOT)),
                             "CATCD":str(CATCD.relative_to(PROJECT_ROOT)), "CLCD":str(CLCD.relative_to(PROJECT_ROOT))},
                    metrics=rows, class_metrics=class_rows)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, probability=probability, valid=valid, support=support, top10=top,
                        historical=historical, catcd_cover=cover, catcd_gradient=gradient_score,
                        clcd=classes, clcd_interface=interface, clcd_interface_band=interface_band,
                        inside=inside, transform=np.asarray(list(transform)[:6]))
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(rows).to_csv(cache.with_suffix(".csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(class_rows).to_csv(cache.with_name(f"{label}_CLCD_class_enrichment.csv"), index=False, encoding="utf-8-sig")
    print(f"{label}: enrichment=" + ", ".join(f"{r['reference']} {r['enrichment']:.3f}" if r['enrichment'] is not None else f"{r['reference']} undefined" for r in rows), flush=True)
    return metadata


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "artifacts/reports/publication/experiment_figures_current")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    for city, _, _ in CITIES:
        analyze_city(city, args.output_dir.resolve(), refresh=args.refresh)
