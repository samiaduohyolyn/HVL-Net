"""Full Inner Mongolia historical-range diagnostics for frozen 2025 maps.

Three seeds share the administrative AOI, predeclared task domain and valid
source support. Historical land-cover-derived evidence remains an isolated
external diagnostic and never enters labels, clean scoring or model selection.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from plot.publication_figure_common import DEFAULT_OUTPUT_DIR, PROCESS_ROOT
from plot.regional_validation_common import HISTORICAL, DOMAIN
from scripts.analyze_city_external_enrichment import _probability
from scripts.validate_historical_forest_grassland_enrichment import (
    _bootstrap_metrics, _equal_area_grid, _load_vector_union,
    _rasterize_mask, _threshold_metrics,
)

SEEDS = (17, 29, 43)
FRACTIONS = (.05, .10, .20)
BLOCK_KM = (50., 100., 150.)
RESOLUTION = 1500.
REPLICATES = 5000
BOOTSTRAP_SEED = 20261004
STEM = "fig17_IM2025_historical_enrichment_curves"


def analyze(output_dir: Path, *, refresh: bool = False) -> pd.DataFrame:
    table_path = output_dir / "source_data" / f"{STEM}.csv"
    metadata_path = table_path.with_suffix(".json")
    if not refresh and table_path.exists() and metadata_path.exists():
        return pd.read_csv(table_path)
    aoi_path = PROJECT_ROOT / "data/boundary/IM_City.geojson"
    aoi, aoi_metadata = _load_vector_union(aoi_path)
    reference, reference_metadata = _load_vector_union(HISTORICAL)
    transform, width, height = _equal_area_grid(aoi, RESOLUTION)
    shape = height, width
    inside = _rasterize_mask(aoi, transform, width, height)
    historical = _rasterize_mask(reference.intersection(aoi), transform, width, height) & inside
    probabilities, supports, predictions = [], [], []
    for seed in SEEDS:
        path = PROCESS_ROOT / "M3" / f"seed_{seed}" / "final_test/predictions/IM_2025_boundary_prob.tif"
        probability, support = _probability(aoi, transform, shape, prediction_path=path)
        probabilities.append(probability)
        supports.append(support)
        predictions.append(str(path.relative_to(PROJECT_ROOT)))
        print(f"seed {seed}: 1.5 km probability aggregation complete", flush=True)
    common = inside.copy()
    for probability, support in zip(probabilities, supports, strict=True):
        common &= np.isfinite(probability) & (support >= .5) & (probability >= 0) & (probability <= 1)
    if common.sum() < 100 or not historical[common].any():
        raise ValueError("Insufficient common probability/historical support.")
    rows = []
    for seed, probability in zip(SEEDS, probabilities, strict=True):
        for fraction in FRACTIONS:
            high, metrics = _threshold_metrics(probability, historical, common, fraction)
            for block_km in BLOCK_KM:
                bootstrap = _bootstrap_metrics(
                    probability=probability, historical=historical, valid_mask=common,
                    high_mask=high, transform=transform, block_km=block_km,
                    replicates=REPLICATES,
                    seed=BOOTSTRAP_SEED + seed * 10000 + round(fraction * 10000) + round(block_km),
                )
                row = {"model_seed": seed, **metrics, **bootstrap,
                       "mean_probability_inside": float(probability[common & historical].mean()),
                       "mean_probability_outside": float(probability[common & ~historical].mean()),
                       "aoi": "all 12 Inner Mongolia prefecture-level administrative units",
                       "resolution_m": RESOLUTION, "prediction_year": 2025,
                       "reference_period": "1990-2020 integrated range"}
                rows.append(row)
                if block_km == 100:
                    print(f"seed {seed}, top {fraction:.0%}: E={row['enrichment_ratio']:.4f}; "
                          f"CI [{row['enrichment_ci95_lower']:.4f}, {row['enrichment_ci95_upper']:.4f}]", flush=True)
    table = pd.DataFrame(rows)
    metadata = {
        "scope": "isolated external historical-subtype diagnostic; excluded from clean score, training, labels and model selection",
        "aoi": aoi_metadata, "historical_reference": reference_metadata,
        "prediction_sources": predictions, "task_domain_source": str(DOMAIN.relative_to(PROJECT_ROOT)),
        "grid_crs": "EPSG:6933", "transform": list(transform)[:6], "shape": list(shape),
        "resolution_m": RESOLUTION, "model_seeds": list(SEEDS),
        "valid_rule": "union of all 12 administrative geometries; non-built task mask exactly 1; source support >=0.50; finite valid probabilities in all three frozen seeds",
        "common_valid_cells": int(common.sum()), "common_valid_area_km2": float(common.sum() * 2.25),
        "historical_cells": int((historical & common).sum()), "historical_prevalence": float(historical[common].mean()),
        "top_fractions": list(FRACTIONS), "primary_top_fraction": .10,
        "main_block_km": 100., "block_km_sensitivity": list(BLOCK_KM),
        "bootstrap_replicates": REPLICATES, "bootstrap_seed_base": BOOTSTRAP_SEED,
        "bootstrap_definition": "equal-area spatial blocks sampled with replacement; original whole-domain quantile thresholds/high masks held fixed; percentile 2.5/97.5 intervals",
        "enrichment_definition": "historical fraction in upper-tail set divided by historical fraction in common full-IM domain",
        "historical_rasterization": "cell-centre rule; full historical union intersected with declared IM AOI",
        "probability_aggregation": "area-weighted valid non-built source mean, numerator/support",
        "interpretation": "spatial correspondence with historical integrated range; confidence intervals conditional on each frozen map; no same-year ground-truth classification accuracy claim",
    }
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(table_path, index=False, encoding="utf-8-sig")
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(table_path.with_suffix(".npz"), probabilities=np.stack(probabilities),
                        valid=common, historical=historical, transform=np.asarray(list(transform)[:6]))
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    result = analyze(args.output_dir.resolve(), refresh=args.refresh)
    print(result.loc[result.block_km.eq(100), ["model_seed", "top_fraction_requested", "enrichment_ratio", "enrichment_ci95_lower", "enrichment_ci95_upper", "historical_prevalence", "historical_fraction_within_high_probability"]].to_string(index=False))
