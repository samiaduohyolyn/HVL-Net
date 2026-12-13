"""Fixed ecological evidence fusion. This module consumes no evaluation targets."""

from __future__ import annotations

from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window
from scipy.ndimage import binary_erosion

from datasets.ndvi_evi import (
    _aligned_grid_window_offset,
    _raster_grid,
    discover_monthly_vegetation_files,
    validate_monthly_grids,
)
from utils import ecotone_prior as l4
from utils.hydrothermal import hydrothermal_transition_target_np


def check_grid(dataset, profile):
    if (
        dataset.shape != (profile["height"], profile["width"])
        or dataset.crs != profile["crs"]
        or not dataset.transform.almost_equals(profile["transform"], precision=1e-9)
    ):
        raise ValueError(f"Grid mismatch for {dataset.name}")


def read_layer(path, profile, band=1):
    with rasterio.open(path) as source:
        check_grid(source, profile)
        return source.read(band, masked=True).astype("float32").filled(np.nan)


def check_unit(values):
    if np.isinf(values).any() or np.any((values < 0) | (values > 1)):
        raise ValueError("Expected [0,1] values or missing (NaN).")


def write_response(path, values, profile):
    check_unit(values)
    temporary = path.with_suffix(".partial.tif")
    with rasterio.open(
        temporary, "w", driver="GTiff", count=1, dtype="float32", nodata=l4.NODATA,
        height=profile["height"], width=profile["width"], crs=profile["crs"],
        transform=profile["transform"], tiled=True, compress="deflate", predictor=3,
        blockxsize=256, blockysize=256,
    ) as output:
        for _, window in output.block_windows():
            rows, cols = window.toslices()
            block = values[rows, cols]
            output.write(np.where(np.isfinite(block), block, l4.NODATA), 1, window=window)
    temporary.replace(path)


def fuse_evidence(evidence, quality, weights):
    """L4's normalized weighted mean and observation-validity rule."""
    if len(evidence) != len(quality) or len(evidence) != len(weights) or not evidence:
        raise ValueError("Every source requires one quality field and weight.")
    weights = np.asarray(weights, dtype="float32")
    if not np.isfinite(weights).all() or (weights < 0).any() or not (weights > 0).any():
        raise ValueError("Expected finite nonnegative weights with positive total.")
    shape = evidence[0].shape
    numerator = np.zeros(shape, dtype="float32")
    denominator = np.zeros_like(numerator)
    for values, support, weight in zip(evidence, quality, weights, strict=True):
        if values.shape != shape or support.shape != shape:
            raise ValueError("Evidence and quality grids must match.")
        check_unit(values)
        check_unit(support)
        effective = np.where(np.isfinite(values) & np.isfinite(support), weight * support, 0)
        denominator += effective
        numerator += effective * np.nan_to_num(values, nan=0.0)
    valid = denominator > 1e-6
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=valid)


def coupling_quality(qv, qc, qlag):
    return np.sqrt(qv * qc) * qlag


def recover_lag_quality(reliability, conflict, qv, qc, weights, strength):
    """Invert canonical R = coverage * exp(-strength * conflict)."""
    wv, wc, wvc = weights
    coupling_mass = reliability * np.exp(strength * conflict) * sum(weights) - wv * qv - wc * qc
    scale = wvc * np.sqrt(qv * qc)
    qlag = np.divide(coupling_mass, scale, out=np.zeros_like(reliability), where=scale > 0)
    if np.any((qlag < -2e-5) | (qlag > 1 + 2e-5)):
        raise ValueError("Recovered lag quality is incompatible with the canonical L4 cache.")
    return np.clip(qlag, 0, 1)


def _annual_vegetation(city, year, profile, percentiles):
    files = discover_monthly_vegetation_files(city, years=[year])
    if [item.period for item in files] != [f"{year}_{month:02}" for month in range(1, 13)]:
        raise ValueError("Annual DEF requires exactly January to December vegetation.")
    grid = validate_monthly_grids(files)
    shape = profile["height"], profile["width"]
    state = np.full((4, *shape), np.nan, dtype="float32")
    quality = np.zeros(shape, dtype="float32")
    with ExitStack() as stack:
        sources = []
        for item in files:
            filled = stack.enter_context(rasterio.open(item.filled_path))
            stats = stack.enter_context(rasterio.open(item.stats_path))
            qa = stack.enter_context(rasterio.open(item.qa_path))
            check_grid(filled, profile)
            check_grid(qa, profile)
            col, row = _aligned_grid_window_offset(_raster_grid(item.stats_path), grid)
            sources.append((filled, stats, qa, col, row))

        for _, window in sources[0][0].block_windows(3):
            rows, cols = window.toslices()
            tile_shape = int(window.height), int(window.width)
            total = np.zeros((4, *tile_shape), dtype="float64")
            counts = np.zeros_like(total, dtype="uint8")
            original_count = np.zeros(tile_shape, dtype="uint8")
            for filled, stats, qa, col, row in sources:
                index = filled.read((3, 4), window=window, masked=True).filled(np.nan)
                stats_window = Window(window.col_off + col, window.row_off + row,
                                      window.width, window.height)
                spread = stats.read((4, 8), window=stats_window, masked=True).astype("float32").filled(np.nan)
                reason, n_obs, fill_method = qa.read((1, 2, 4), window=window)
                original = (reason == 0) & (n_obs > 0) & (n_obs != 255) & (fill_method == 0)
                original &= np.isfinite(index).all(axis=0)
                values = np.concatenate((index, spread))
                usable = original & np.isfinite(values)
                total += np.where(usable, values, 0)
                counts += usable
                original_count += original
            means = np.divide(total, counts, out=np.full_like(total, np.nan), where=counts > 0)
            state[:, rows, cols] = means
            quality[rows, cols] = original_count / 12

    # Missing neighbours must not become artificial gradients. This mask is
    # applied to the source's quality only; climate can still supply evidence.
    valid = binary_erosion(np.isfinite(state).all(axis=0), structure=np.ones((3, 3)))
    gradient = np.zeros(shape, dtype="float32")
    for values, weight in zip(state, (0.35, 0.35, 0.15, 0.15), strict=True):
        component = l4.spatial_gradient_magnitude_np(values)
        gradient += weight * l4.normalize_map(component, valid)
    del state
    quality[~valid] = 0
    low, high = np.percentile(gradient[valid], percentiles)
    evidence = _affine_clip(gradient, valid, low, high)
    return evidence, quality, [float(low), float(high)]


def _affine_clip(values, valid, low, high):
    result = np.full(values.shape, np.nan, dtype="float32")
    result[valid] = np.clip((values[valid] - low) / (high - low), 0, 1) if high - low > 1e-6 else 0
    return result


def _climate_quality(stack, native_valid, source, reference):
    fraction = np.isfinite(stack).mean(axis=(0, 1), dtype="float32")
    quality, _, _ = l4._resample_to_reference_mask_aware(
        fraction, source, reference, source_mask=native_valid,
    )
    return quality


def _annual_climate(city, year, reference, training, percentiles):
    stack, periods, _, native_valid, source = l4._native_climate_stack(city, (year,))
    if periods != [f"{year}_{month:02}" for month in range(1, 13)]:
        raise ValueError("Annual DEF requires exactly January to December climate.")
    training_stack, training_periods, training_stats, _, training_profile = training
    if (
        source["crs"] != training_profile["crs"] or source["transform"] != training_profile["transform"]
        or stack.shape[1:] != training_stack.shape[1:] or len(training_periods) != 72
    ):
        raise ValueError("Training and annual TerraClimate inputs are incompatible.")
    target, _ = hydrothermal_transition_target_np(
        stack, training_stats, native_valid, local_kernel_size=5,
        lower_percentile=percentiles[0], upper_percentile=percentiles[1],
    )
    graduated, _, valid = l4._resample_to_reference_mask_aware(
        target, source, reference, source_mask=native_valid,
    )
    low, high = np.percentile(graduated[valid], percentiles)
    return (
        _affine_clip(graduated, valid, low, high),
        _climate_quality(stack, native_valid, source, reference),
        [float(low), float(high)],
    )


def build_historical_lag(prior, city, profile, training, mask, soft, weights, strength):
    """Reuse Evc plus reconstruct its unsaved quality from verified L4 artifacts."""
    def layer(stem):
        return read_layer(prior / f"{stem}_{city}.tif", profile)

    stack, _, _, native_valid, source = training
    qv, qa = l4.build_vegetation_observation_fraction(city, profile)
    if qa["training_month_count"] != 72:
        raise ValueError("Historical vegetation quality requires 72 training months.")
    qc = _climate_quality(stack, native_valid, source, profile)
    historical = layer("veg_climate_coupling_prior")
    reliability = layer("ecotone_reliability")
    conflict = layer("ecotone_evidence_conflict")
    qlag = np.zeros(mask.shape, dtype="float32")
    qlag[mask] = recover_lag_quality(
        reliability[mask], conflict[mask], qv[mask], qc[mask], weights, strength,
    )
    del reliability, conflict
    reconstructed = fuse_evidence(
        (layer("vegetation_gradient_prior"), layer("climate_gradient_prior"), historical),
        (qv, qc, coupling_quality(qv, qc, qlag)), weights,
    )
    maximum_error = float(np.max(np.abs(reconstructed[mask] - soft[mask])))
    if not np.isfinite(maximum_error) or maximum_error > 3e-6:
        raise ValueError(f"L4 quality reconstruction failed: max error {maximum_error:.8g}.")
    return historical, qlag, maximum_error


def rebuild_historical(city, profile, training, mask, domain, provenance, weights):
    """Rebuild only the unavailable historical fields using canonical L4."""
    stack, periods, stats, native_valid, climate_profile = training
    print("Rebuilding historical climate evidence and observation support", flush=True)
    ec, climate_valid, _ = l4.build_climate_gradient_prior(city, profile)
    qc = _climate_quality(stack, native_valid, climate_profile, profile)
    qv, qa = l4.build_vegetation_observation_fraction(city, profile)
    if qa["training_month_count"] != 72 or len(l4._discover_filled_files(city)) != 72:
        raise ValueError("Canonical reconstruction requires the 72 historical inputs.")
    print("Rebuilding historical vegetation gradients", flush=True)
    ev, _ = l4.build_vegetation_gradient_prior(city, profile)
    l4._VEGETATION_STATE_CACHE.clear()
    l4._VEGETATION_PRIOR_CACHE.clear()
    print("Rebuilding historical lagged response at the canonical 24-pair minimum", flush=True)
    evc, qlag, _ = l4.build_veg_climate_coupling_prior(
        city, profile, stack, periods, stats, native_valid, climate_profile,
        lag_gradient_weight=provenance["lag_gradient_weight"],
    )
    l4._COUPLING_PRIOR_CACHE.clear()
    initial = l4._aoi_mask_from_reference(city, profile) & domain & climate_valid & (qv > 0)
    initial &= np.isfinite(ev) & np.isfinite(ec)
    evc[~initial] = 0
    ev, ec, evc, valid, calibration = l4.calibrate_process_evidence(ev, ec, evc, initial)
    for quality in (qv, qc, qlag):
        quality[~valid] = 0
    soft = fuse_evidence((ev, ec, evc), (qv, qc, coupling_quality(qv, qc, qlag)), weights)
    if not np.array_equal(np.isfinite(soft), mask):
        raise ValueError("Reconstructed historical support disagrees with the canonical mask.")
    archive = provenance["evidence_calibration"]["sources"]
    calibration_error = max(
        abs(calibration["sources"][name]["before"][quantile] - value["before"][quantile])
        for name, value in archive.items() for quantile in ("p02", "p50", "p95", "p98")
    )
    archive_mean = provenance["combined"]["ecotone_soft_label_mean"]
    mean_error = abs(float(soft[mask].mean()) - archive_mean)
    if calibration_error > 2e-5 or mean_error > 2e-5:
        raise ValueError(f"Historical reconstruction audit: quantile error={calibration_error:g}, mean error={mean_error:g}")
    return soft, evc, qlag, {
        "historical_cache": "rebuilt unreadable canonical fields",
        "historical_archive_quantile_max_error": calibration_error,
        "historical_archive_mean_error": mean_error,
    }


def build_responses(config, profile, test_valid, paths):
    city, year = config["city"], config["test_year"]
    train_years = tuple(config["train_years"])
    weights = tuple(config["source_weights"])
    if train_years != l4.PRIOR_TRAIN_YEARS or year != 2025 or weights != (0.35, 0.35, 0.30):
        raise ValueError("DEF config must use the frozen years and source weights.")
    prior = Path(config["prior_dir"])
    provenance = json.loads((prior / f"ecotone_prior_diagnostics_{city}.json").read_text(encoding="utf-8"))
    if provenance["prior_variant"] != "L4" or tuple(
        provenance["vegetation_climate_coupling_prior"]["training_years"]
    ) != train_years:
        raise ValueError("Historical Evc must come from canonical 2018–2023 L4.")
    historic_mask = read_layer(prior / f"ecotone_supervision_mask_{city}.tif", profile) == 1
    training = l4._native_climate_stack(city, train_years)
    try:
        soft = read_layer(prior / f"ecotone_soft_label_{city}.tif", profile)
        historical, qlag, error = build_historical_lag(
            prior, city, profile, training, historic_mask, soft, weights, provenance["conflict_strength"],
        )
        historical_audit = {"historical_cache": "reused canonical fields",
                            "historical_max_reconstruction_error": error}
    except (rasterio.errors.RasterioIOError, FileNotFoundError) as exc:
        print(f"Canonical continuous cache unavailable: {exc}", flush=True)
        domain = read_layer(prior / f"non_built_task_domain_mask_{city}.tif", profile) == 1
        soft, historical, qlag, historical_audit = rebuild_historical(
            city, profile, training, historic_mask, domain, provenance, weights,
        )
    soft[~historic_mask] = np.nan
    if not np.isfinite(soft[historic_mask]).all():
        raise ValueError("Canonical L4 is missing inside its supervision mask.")
    write_response(paths["DEF-Historical"], soft, profile)

    del soft
    percentiles = tuple(config["raw_evidence_percentiles"])
    print("Computing annual climate and vegetation gradients", flush=True)
    ec, qc, climate_bounds = _annual_climate(city, year, profile, training, percentiles)
    ev, qv, vegetation_bounds = _annual_vegetation(city, year, profile, percentiles)
    annual = fuse_evidence((ev, ec), (qv, qc), weights[:2])
    annual[~test_valid] = np.nan
    write_response(paths["DEF-Annual-VC"], annual, profile)
    del annual
    mixed = fuse_evidence((ev, ec, historical), (qv, qc, coupling_quality(qv, qc, qlag)), weights)
    mixed[~test_valid] = np.nan
    write_response(paths["DEF-Annual-VC+Prior"], mixed, profile)
    return {
        "train_years": train_years, "test_year": year,
        "annual_calibration_percentiles": percentiles,
        "annual_vegetation_final_bounds": vegetation_bounds,
        "annual_climate_final_bounds": climate_bounds,
        "climate_training_standardization": training[2],
        **historical_audit,
        "historical_lag_quality_positive_pixels": int(np.count_nonzero(qlag > 0)),
        "historical_pixels": int(historic_mask.sum()),
        "positive_prior_quality_in_test_pixels": int(np.count_nonzero((qlag > 0) & (qv > 0) & (qc > 0) & test_valid)),
    }
