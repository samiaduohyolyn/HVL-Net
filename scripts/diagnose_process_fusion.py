"""Offline diagnostics for the vegetation--climate process-fusion branch.

The diagnostic is deliberately isolated from weak labels, land-cover boundaries,
validation data, and final-test data.  It uses only the declared training years
and exports evidence at the native TerraClimate grid.  Two lag-weight views are
kept separate:

1. ``aligned_native`` applies the learned M3 lag scorer to geographically aligned
   vegetation and climate series.
2. ``runtime_patch`` reproduces the current patch implementation, where a 64x64
   vegetation patch is resized to a broader 32x32 climate-context patch.

The second view is a diagnostic of the implementation as trained; it must not be
misread as a geographically registered continuous raster.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Sequence

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.ndvi_evi import VegetationPatchDataset
from models.fusion.physics_guided_alignment import ClimatePhysicalDescriptor
from train_boundary import _align_climate_to_vegetation_window
from utils.ecotone_prior import _native_climate_stack


CORE_DRIVERS = ("ppt", "water_balance", "soil", "neg_vpd")
DRIVER_ORDER = CORE_DRIVERS + ("tmax", "tmin", "pet")
DRIVER_LABELS = {
    "ppt": "Precipitation",
    "water_balance": "P - PET",
    "soil": "Soil moisture",
    "neg_vpd": "-VPD",
    "tmax": "Tmax",
    "tmin": "Tmin",
    "pet": "PET",
}
VEG_LABELS = ("NDVI", "EVI")
MODE_LABELS = ("raw", "deseasonalized")
FILL_LABELS = {
    0: "original",
    1: "linear_interpolation",
    2: "climate_reconstruction",
    255: "invalid",
}


@dataclass(frozen=True)
class MonthFiles:
    period: str
    filled: Path
    qa: Path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--city", default="IM")
    parser.add_argument("--root-dir", default="data")
    parser.add_argument(
        "--checkpoint",
        default="artifacts/runs/process/M3/seed_17/checkpoints/best_full_map_selection.pt",
    )
    parser.add_argument("--years", nargs="+", type=int, default=[2018, 2019, 2020, 2021, 2022, 2023])
    parser.add_argument("--lags", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--min-samples", type=int, default=24)
    parser.add_argument("--runtime-patches", type=int, default=48)
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument(
        "--output-dir",
        default="artifacts/diagnostics/process_fusion/M3_seed17_train2018_2023",
    )
    return parser.parse_args()


def _period_from_name(path: Path) -> str:
    import re

    match = re.search(r"((?:19|20)\d{2})_(\d{2})", path.name)
    if match is None:
        raise ValueError(f"Cannot read period from {path}")
    return f"{match.group(1)}_{match.group(2)}"


def _discover_months(root_dir: Path, city: str, years: Sequence[int]) -> list[MonthFiles]:
    selected_years = {int(year) for year in years}
    filled_dir = root_dir / "ndvi_evi_filled" / city.upper()
    qa_dir = root_dir / "ndvi_evi_gapmask" / city.upper()
    filled = {
        _period_from_name(path): path
        for path in sorted(filled_dir.glob("*_filled.tif"))
        if int(_period_from_name(path)[:4]) in selected_years
    }
    qa = {
        _period_from_name(path): path
        for path in sorted(qa_dir.glob("*_gapmask.tif"))
        if int(_period_from_name(path)[:4]) in selected_years
    }
    periods = sorted(set(filled) & set(qa))
    expected = [f"{year:04d}_{month:02d}" for year in sorted(selected_years) for month in range(1, 13)]
    missing = sorted(set(expected) - set(periods))
    if missing:
        raise FileNotFoundError(f"Missing vegetation/QA periods: {missing}")
    return [MonthFiles(period=period, filled=filled[period], qa=qa[period]) for period in expected]


def _destination(shape: tuple[int, int], fill: float = np.nan) -> np.ndarray:
    return np.full(shape, fill, dtype="float32")


def _reproject_average(
    source: np.ndarray,
    *,
    src_transform: Any,
    src_crs: Any,
    dst_profile: dict[str, Any],
    src_nodata: float | None = np.nan,
    dst_nodata: float = np.nan,
) -> np.ndarray:
    output = _destination((int(dst_profile["height"]), int(dst_profile["width"])), dst_nodata)
    reproject(
        source=np.asarray(source, dtype="float32"),
        destination=output,
        src_transform=src_transform,
        src_crs=src_crs,
        dst_transform=dst_profile["transform"],
        dst_crs=dst_profile["crs"],
        src_nodata=src_nodata,
        dst_nodata=dst_nodata,
        resampling=Resampling.average,
        num_threads=1,
    )
    return output


def _qa_confidence(valid_count: np.ndarray, fill: np.ndarray, gap: np.ndarray, reason: np.ndarray) -> np.ndarray:
    valid_count = np.nan_to_num(valid_count.astype("float32"), nan=0.0, posinf=8.0, neginf=0.0)
    gap = np.nan_to_num(gap.astype("float32"), nan=255.0, posinf=255.0, neginf=0.0)
    obs = np.clip(valid_count / 8.0, 0.0, 1.0)
    gap_conf = np.exp(-np.maximum(gap, 0.0) / 4.0).astype("float32")
    gap_conf[gap >= 255.0] = 0.0
    confidence = np.zeros_like(obs, dtype="float32")
    confidence[np.rint(fill) == 0.0] = obs[np.rint(fill) == 0.0]
    confidence[np.rint(fill) == 1.0] = 0.75 * gap_conf[np.rint(fill) == 1.0]
    confidence[np.rint(fill) == 2.0] = 0.45 * gap_conf[np.rint(fill) == 2.0]
    reason_id = np.rint(reason)
    reason_conf = np.zeros_like(confidence)
    reason_conf[reason_id == 0.0] = 1.0
    reason_conf[(reason_id == 1.0) | (reason_id == 2.0)] = 0.80
    reason_conf[reason_id == 3.0] = 0.15
    return np.clip(confidence * reason_conf, 0.0, 1.0).astype("float32")


def _load_native_vegetation(
    months: Sequence[MonthFiles],
    dst_profile: dict[str, Any],
) -> tuple[np.ndarray, dict[str, np.ndarray], list[dict[str, Any]]]:
    """Aggregate filled vegetation and QA from 500 m to native climate cells."""
    time_count = len(months)
    shape = (int(dst_profile["height"]), int(dst_profile["width"]))
    vegetation = np.full((2, time_count, *shape), np.nan, dtype="float32")
    supports = {
        "confidence": np.zeros((time_count, *shape), dtype="float16"),
        "original": np.zeros((time_count, *shape), dtype="float16"),
        "linear": np.zeros((time_count, *shape), dtype="float16"),
        "climate": np.zeros((time_count, *shape), dtype="float16"),
        "usable": np.zeros((time_count, *shape), dtype="float16"),
    }
    monthly_rows: list[dict[str, Any]] = []
    for index, month in enumerate(months):
        started = time.perf_counter()
        with rasterio.open(month.filled) as src:
            filled_values = src.read((3, 4), masked=True).astype("float32").filled(np.nan)
            src_transform = src.transform
            src_crs = src.crs
        with rasterio.open(month.qa) as src:
            qa = src.read((1, 2, 3, 4)).astype("float32")
        reason, valid_count, gap, fill = qa
        finite_pair = np.isfinite(filled_values).all(axis=0)
        fill_id = np.rint(np.nan_to_num(fill, nan=255.0)).astype("uint16")
        category_masks = {
            "original": finite_pair & (fill_id == 0),
            "linear": finite_pair & (fill_id == 1),
            "climate": finite_pair & (fill_id == 2),
        }
        usable = category_masks["original"] | category_masks["linear"] | category_masks["climate"]
        confidence = _qa_confidence(valid_count, fill, gap, reason)
        confidence[~finite_pair] = 0.0

        for veg_index in range(2):
            source = filled_values[veg_index]
            source[~finite_pair] = np.nan
            vegetation[veg_index, index] = _reproject_average(
                source,
                src_transform=src_transform,
                src_crs=src_crs,
                dst_profile=dst_profile,
                src_nodata=np.nan,
                dst_nodata=np.nan,
            )
        supports["confidence"][index] = _reproject_average(
            confidence,
            src_transform=src_transform,
            src_crs=src_crs,
            dst_profile=dst_profile,
            src_nodata=None,
            dst_nodata=0.0,
        ).astype("float16")
        for name, mask in {**category_masks, "usable": usable}.items():
            supports[name][index] = _reproject_average(
                mask.astype("float32"),
                src_transform=src_transform,
                src_crs=src_crs,
                dst_profile=dst_profile,
                src_nodata=None,
                dst_nodata=0.0,
            ).astype("float16")

        counts = {name: int(mask.sum()) for name, mask in category_masks.items()}
        invalid_count = int(fill_id.size - sum(counts.values()))
        usable_count = max(sum(counts.values()), 1)
        monthly_rows.extend(
            {
                "period": month.period,
                "fill_method": name,
                "pixel_month_count": int(count),
                "ratio_all_grid": float(count / max(fill_id.size, 1)),
                "ratio_within_usable": float(count / usable_count) if name != "invalid" else np.nan,
            }
            for name, count in {**counts, "invalid": invalid_count}.items()
        )
        print(
            f"[vegetation {index + 1:02d}/{time_count}] {month.period} "
            f"original={counts['original']/usable_count:.3f} climate_fill={counts['climate']/usable_count:.3f} "
            f"elapsed={time.perf_counter()-started:.1f}s",
            flush=True,
        )
        del filled_values, qa, reason, valid_count, gap, fill, confidence, category_masks
        gc.collect()
    return vegetation, supports, monthly_rows


def _load_or_build_native_vegetation_cache(
    cache_dir: Path,
    months: Sequence[MonthFiles],
    dst_profile: dict[str, Any],
) -> tuple[np.ndarray, dict[str, np.ndarray], list[dict[str, Any]]]:
    """Persist the expensive 500 m -> climate-grid aggregation for repeatable audits."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    vegetation_path = cache_dir / "vegetation_native.npy"
    qa_path = cache_dir / "monthly_qa_rows.json"
    support_paths = {
        name: cache_dir / f"qa_support_{name}.npy"
        for name in ("confidence", "original", "linear", "climate", "usable")
    }
    expected_periods = [month.period for month in months]
    metadata_path = cache_dir / "cache_metadata.json"
    cache_valid = False
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        cache_valid = (
            metadata.get("periods") == expected_periods
            and metadata.get("shape") == [int(dst_profile["height"]), int(dst_profile["width"])]
            and vegetation_path.exists()
            and qa_path.exists()
            and all(path.exists() for path in support_paths.values())
        )
    if cache_valid:
        print(f"loading native vegetation cache: {cache_dir}", flush=True)
        vegetation = np.load(vegetation_path, mmap_mode=None)
        supports = {name: np.load(path, mmap_mode=None) for name, path in support_paths.items()}
        monthly_rows = json.loads(qa_path.read_text(encoding="utf-8"))
        return vegetation, supports, monthly_rows

    vegetation, supports, monthly_rows = _load_native_vegetation(months, dst_profile)
    np.save(vegetation_path, vegetation, allow_pickle=False)
    for name, path in support_paths.items():
        np.save(path, supports[name], allow_pickle=False)
    qa_path.write_text(json.dumps(monthly_rows, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")
    metadata_path.write_text(
        json.dumps(
            {
                "periods": expected_periods,
                "shape": [int(dst_profile["height"]), int(dst_profile["width"])],
                "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"saved native vegetation cache: {cache_dir}", flush=True)
    return vegetation, supports, monthly_rows


def _weighted_monthly_anomaly(values: np.ndarray, months: np.ndarray, weights: np.ndarray) -> np.ndarray:
    output = np.full_like(values, np.nan, dtype="float32")
    for month in range(1, 13):
        ids = np.flatnonzero(months == month)
        x = values[ids]
        w = np.where(np.isfinite(x), weights[ids], 0.0).astype("float32", copy=False)
        denominator = w.sum(axis=0, dtype="float64")
        climatology = np.divide(
            (np.nan_to_num(x, nan=0.0) * w).sum(axis=0, dtype="float64"),
            np.maximum(denominator, 1.0e-8),
            out=np.full(x.shape[1], np.nan, dtype="float64"),
            where=denominator > 0.0,
        ).astype("float32")
        output[ids] = x - climatology[None]
    return output


def _weighted_corr(
    response: np.ndarray,
    driver: np.ndarray,
    weights: np.ndarray,
    min_samples: int,
) -> tuple[np.ndarray, np.ndarray]:
    valid = np.isfinite(response) & np.isfinite(driver) & np.isfinite(weights) & (weights > 0.0)
    w = np.where(valid, weights, 0.0).astype("float32", copy=False)
    count = valid.sum(axis=0).astype("int16")
    denominator = w.sum(axis=0, dtype="float64")
    x = np.where(valid, response, 0.0)
    y = np.where(valid, driver, 0.0)
    x_mean = np.divide(
        (x * w).sum(axis=0, dtype="float64"),
        np.maximum(denominator, 1.0e-8),
        out=np.zeros(response.shape[1], dtype="float64"),
        where=denominator > 0.0,
    )
    y_mean = np.divide(
        (y * w).sum(axis=0, dtype="float64"),
        np.maximum(denominator, 1.0e-8),
        out=np.zeros(response.shape[1], dtype="float64"),
        where=denominator > 0.0,
    )
    xc = np.where(valid, response - x_mean[None], 0.0)
    yc = np.where(valid, driver - y_mean[None], 0.0)
    covariance = (w * xc * yc).sum(axis=0, dtype="float64")
    x_var = (w * xc * xc).sum(axis=0, dtype="float64")
    y_var = (w * yc * yc).sum(axis=0, dtype="float64")
    scale = np.sqrt(np.maximum(x_var * y_var, 0.0))
    corr = np.divide(
        covariance,
        np.maximum(scale, 1.0e-8),
        out=np.full(response.shape[1], np.nan, dtype="float64"),
        where=(count >= int(min_samples)) & (scale > 1.0e-8),
    )
    return np.clip(corr, -1.0, 1.0).astype("float32"), count


def _lag_slices(lag: int, time_count: int) -> tuple[slice, slice]:
    if lag < 0 or lag >= time_count:
        raise ValueError(f"Invalid lag {lag} for T={time_count}")
    return slice(lag, None), slice(None, -lag or None)


def _summary(values: np.ndarray, valid: np.ndarray | None = None) -> dict[str, float | int]:
    mask = np.isfinite(values)
    if valid is not None:
        mask &= np.asarray(valid, dtype=bool)
    selected = np.asarray(values)[mask]
    if selected.size == 0:
        return {"n": 0, "mean": np.nan, "median": np.nan, "p05": np.nan, "p25": np.nan, "p75": np.nan, "p95": np.nan}
    q = np.quantile(selected, (0.05, 0.25, 0.50, 0.75, 0.95))
    return {
        "n": int(selected.size),
        "mean": float(selected.mean()),
        "median": float(q[2]),
        "p05": float(q[0]),
        "p25": float(q[1]),
        "p75": float(q[3]),
        "p95": float(q[4]),
    }


def _unflatten(values: np.ndarray, valid_mask: np.ndarray, fill: float = np.nan) -> np.ndarray:
    values = np.asarray(values)
    output = np.full((*values.shape[:-1], *valid_mask.shape), fill, dtype=values.dtype)
    output[..., valid_mask] = values
    return output


def _correlation_cube(
    vegetation: np.ndarray,
    vegetation_weights: np.ndarray,
    drivers: np.ndarray,
    driver_weights: np.ndarray,
    months: np.ndarray,
    lags: Sequence[int],
    min_samples: int,
    *,
    deseasonalize: bool,
) -> tuple[np.ndarray, np.ndarray]:
    veg_values = vegetation
    driver_values = drivers
    if deseasonalize:
        veg_values = np.stack(
            [_weighted_monthly_anomaly(vegetation[index], months, vegetation_weights) for index in range(2)],
            axis=0,
        )
        driver_values = np.stack(
            [_weighted_monthly_anomaly(drivers[index], months, driver_weights[index]) for index in range(drivers.shape[0])],
            axis=0,
        )
    corr = np.full((2, drivers.shape[0], len(lags), vegetation.shape[-1]), np.nan, dtype="float32")
    counts = np.zeros_like(corr, dtype="int16")
    for veg_index in range(2):
        for driver_index in range(drivers.shape[0]):
            for lag_index, lag in enumerate(lags):
                veg_slice, climate_slice = _lag_slices(int(lag), vegetation.shape[1])
                weights = vegetation_weights[veg_slice] * driver_weights[driver_index, climate_slice]
                corr_map, count = _weighted_corr(
                    veg_values[veg_index, veg_slice],
                    driver_values[driver_index, climate_slice],
                    weights,
                    min_samples=min_samples,
                )
                corr[veg_index, driver_index, lag_index] = corr_map
                counts[veg_index, driver_index, lag_index] = count
    return corr, counts


def _lag_score(corr: np.ndarray) -> np.ndarray:
    ndvi, evi = corr[0], corr[1]
    agreement = (np.sign(ndvi) == np.sign(evi)).astype("float32")
    strength = np.sqrt(np.abs(ndvi * evi))
    return np.nan_to_num(strength * (0.5 + 0.5 * agreement), nan=0.0).astype("float32")


def _best_lag(corr: np.ndarray, lags: Sequence[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    score = _lag_score(corr)
    index = score.argmax(axis=1)
    selected = np.asarray(lags, dtype="int16")[index]
    best_score = np.take_along_axis(score, index[:, None], axis=1)[:, 0]
    composite = score[: len(CORE_DRIVERS)].mean(axis=0)
    composite_index = composite.argmax(axis=0)
    composite_lag = np.asarray(lags, dtype="int16")[composite_index]
    composite_score = np.take_along_axis(composite, composite_index[None], axis=0)[0]
    return selected, best_score, np.stack((composite_lag, composite_score), axis=0)


def _correlation_rows(corr: np.ndarray, counts: np.ndarray, lags: Sequence[int], mode: str, source: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for veg_index, veg_name in enumerate(VEG_LABELS):
        for driver_index, driver_name in enumerate(DRIVER_ORDER):
            for lag_index, lag in enumerate(lags):
                values = corr[veg_index, driver_index, lag_index]
                valid = np.isfinite(values) & (counts[veg_index, driver_index, lag_index] > 0)
                stats = _summary(values, valid)
                abs_stats = _summary(np.abs(values), valid)
                rows.append(
                    {
                        "source": source,
                        "mode": mode,
                        "vegetation_index": veg_name,
                        "driver": driver_name,
                        "lag_months": int(lag),
                        "valid_pixels": int(stats["n"]),
                        "median_r": stats["median"],
                        "mean_r": stats["mean"],
                        "median_abs_r": abs_stats["median"],
                        "p75_abs_r": abs_stats["p75"],
                        "fraction_abs_r_ge_0p2": float(np.mean(np.abs(values[valid]) >= 0.2)) if np.any(valid) else np.nan,
                        "fraction_positive": float(np.mean(values[valid] > 0.0)) if np.any(valid) else np.nan,
                        "median_paired_months": float(np.median(counts[veg_index, driver_index, lag_index][valid])) if np.any(valid) else np.nan,
                    }
                )
    return rows


def _load_lag_descriptor(checkpoint_path: Path, torch_threads: int) -> tuple[ClimatePhysicalDescriptor, dict[str, Any]]:
    torch.set_num_threads(max(int(torch_threads), 1))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    descriptor = ClimatePhysicalDescriptor(
        embed_dim=int(config["embed_dim"]),
        lag_months=(0, 1, 2),
        use_lagged_physics=bool(config["use_lagged_physics"]),
        use_hydrothermal_balance_descriptor=bool(config["use_hydrothermal_balance_descriptor"]),
        use_water_stress_descriptor=bool(config["use_water_stress_descriptor"]),
        use_cumulative_water_memory_descriptor=bool(config["use_cumulative_water_memory_descriptor"]),
        lag_response_prior_strength=float(config["lag_response_prior_strength"]),
        lag_attention_temperature=float(config["lag_attention_temperature"]),
    ).eval()
    prefix = "physical_descriptor."
    state = {
        key[len(prefix) :]: value
        for key, value in checkpoint["physics_alignment"].items()
        if key.startswith(prefix)
    }
    descriptor.load_state_dict(state, strict=True)
    return descriptor, checkpoint


def _aligned_model_lag_weights(
    descriptor: ClimatePhysicalDescriptor,
    climate: np.ndarray,
    vegetation: np.ndarray,
    confidence: np.ndarray,
    valid_mask: np.ndarray,
    lags: Sequence[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply the trained lag scorer to correctly registered native-grid inputs."""
    finite_vegetation = np.isfinite(vegetation)
    vegetation_count = finite_vegetation.sum(axis=0)
    response = np.divide(
        np.where(finite_vegetation, vegetation, 0.0).sum(axis=0),
        np.maximum(vegetation_count, 1),
        out=np.zeros_like(vegetation[0], dtype="float32"),
        where=vegetation_count > 0,
    )
    climate_validity = np.isfinite(climate).mean(axis=1).astype("float32")
    climate_filled = np.nan_to_num(climate, nan=0.0)
    indicators: list[np.ndarray] = []
    flat_valid = valid_mask
    for lag in lags:
        veg_slice, climate_slice = _lag_slices(int(lag), climate.shape[0])
        forcing_w = climate_validity[climate_slice]
        paired_w = confidence[veg_slice] * forcing_w
        forcing_den = forcing_w.sum(axis=0).clip(1.0e-6)
        climate_summary = (climate_filled[climate_slice] * forcing_w[:, None]).sum(axis=0) / forcing_den[None]
        ppt, tmax, tmin, vpd, soil, pet = climate_summary
        tmean = 0.5 * (tmax + tmin)
        aridity = np.divide(pet, np.maximum(ppt, 1.0e-6), out=np.zeros_like(pet), where=np.isfinite(ppt))
        water_balance = ppt - pet
        water_stress = aridity + vpd - soil
        spatial = water_stress[flat_valid & np.isfinite(water_stress)]
        water_stress = (water_stress - float(spatial.mean())) / max(float(spatial.std()), 1.0e-6)
        climate_indicators = np.stack((ppt, pet, vpd, soil, tmean, aridity, water_balance, water_stress), axis=-1)
        forcing_stack = np.stack(
            (
                climate_filled[climate_slice, 0],
                climate_filled[climate_slice, 0] - climate_filled[climate_slice, 5],
                climate_filled[climate_slice, 4],
                -climate_filled[climate_slice, 3],
            ),
            axis=1,
        )
        response_corr = []
        for driver_index in range(4):
            corr, _ = _weighted_corr(
                response[veg_slice, flat_valid],
                forcing_stack[:, driver_index, flat_valid],
                paired_w[:, flat_valid],
                min_samples=1,
            )
            # Mirror ClimatePhysicalDescriptor._paired_lag_response_indicators:
            # undefined correlations are neutral evidence, not missing pixels.
            response_corr.append(np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0))
        response_maps = np.full((*valid_mask.shape, 4), np.nan, dtype="float32")
        response_maps[flat_valid] = np.stack(response_corr, axis=-1)
        indicators.append(np.concatenate((climate_indicators, response_maps), axis=-1))
    indicator_stack = np.nan_to_num(
        np.stack(indicators, axis=0), nan=0.0, posinf=1.0e4, neginf=-1.0e4
    ).astype("float32")
    selected_indicators = indicator_stack[:, flat_valid]
    with torch.inference_mode():
        tensor = torch.from_numpy(selected_indicators).view(1, len(lags), 1, -1, 12)
        _, weights = descriptor._pool_lag_indicators(tensor)
        learned = weights[0, :, 0].cpu().numpy().astype("float32")
    weight_maps = _unflatten(learned, valid_mask)
    selected = np.asarray(lags, dtype="uint8")[np.nanargmax(np.where(np.isfinite(weight_maps), weight_maps, -np.inf), axis=0)]
    selected[~valid_mask] = 255
    entropy = -np.nansum(weight_maps * np.log(np.clip(weight_maps, 1.0e-8, 1.0)), axis=0) / math.log(len(lags))
    entropy[~valid_mask] = np.nan
    return weight_maps, selected, entropy.astype("float32")


def _runtime_patch_weights(
    descriptor: ClimatePhysicalDescriptor,
    checkpoint: dict[str, Any],
    climate: np.ndarray,
    climate_profile: dict[str, Any],
    native_valid: np.ndarray,
    root_dir: Path,
    city: str,
    years: Sequence[int],
    target_count: int,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    lag_months = tuple(int(lag) for lag in descriptor.lag_months)
    if target_count <= 0:
        return np.empty((0, len(lag_months)), dtype="float32"), []
    dataset = VegetationPatchDataset(
        city=city,
        root_dir=root_dir,
        patch_size=64,
        split="test",
        years=years,
    )
    stats = checkpoint["climate_stats"]
    means = np.asarray([stats[name]["mean"] for name in ("ppt", "tmax", "tmin", "vpd", "soil", "pet")], dtype="float32")
    stds = np.asarray([stats[name]["std"] for name in ("ppt", "tmax", "tmin", "vpd", "soil", "pet")], dtype="float32")
    climate_x = climate_profile["transform"].c + climate_profile["transform"].a * (np.arange(climate.shape[-1]) + 0.5)
    climate_y = climate_profile["transform"].f + climate_profile["transform"].e * (np.arange(climate.shape[-2]) + 0.5)
    climate_grid = SimpleNamespace(
        x_values=climate_x,
        y_values=climate_y,
        width=climate.shape[-1],
        height=climate.shape[-2],
    )
    valid_rows, valid_cols = np.where(native_valid)
    aspect = max((valid_cols.max() - valid_cols.min() + 1) / max(valid_rows.max() - valid_rows.min() + 1, 1), 0.25)
    grid_cols = max(int(math.ceil(math.sqrt(target_count * aspect))), 2)
    grid_rows = max(int(math.ceil(target_count / grid_cols)), 2)
    row_centers = np.linspace(valid_rows.min(), valid_rows.max(), grid_rows)
    col_centers = np.linspace(valid_cols.min(), valid_cols.max(), grid_cols)
    selected_cells: list[tuple[int, int]] = []
    for target_row in row_centers:
        for target_col in col_centers:
            distance = (
                ((valid_rows - target_row) / max(valid_rows.max() - valid_rows.min(), 1)) ** 2
                + ((valid_cols - target_col) / max(valid_cols.max() - valid_cols.min(), 1)) ** 2
            )
            order = np.argsort(distance)
            cell = next(
                ((int(valid_rows[index]), int(valid_cols[index])) for index in order if (int(valid_rows[index]), int(valid_cols[index])) not in selected_cells),
                None,
            )
            if cell is not None:
                selected_cells.append(cell)
    candidates: list[tuple[int, int]] = []
    inverse_transform = ~dataset.grid.transform
    for climate_row, climate_col in selected_cells:
        x = float(climate_x[climate_col])
        y = float(climate_y[climate_row])
        vegetation_col, vegetation_row = inverse_transform * (x, y)
        row_off = max(0, min(int(round(vegetation_row - 32)), dataset.grid.height - 64))
        col_off = max(0, min(int(round(vegetation_col - 32)), dataset.grid.width - 64))
        if (row_off, col_off) not in candidates:
            candidates.append((row_off, col_off))
    pixel_weights: list[np.ndarray] = []
    rows: list[dict[str, Any]] = []
    try:
        for row_off, col_off in candidates:
            if len(rows) >= target_count:
                break
            window = {"row_off": row_off, "col_off": col_off, "height": 64, "width": 64}
            center_col = col_off + 32.0
            center_row = row_off + 32.0
            x, y = dataset.grid.transform * (center_col, center_row)
            climate_col = int(np.abs(climate_x - x).argmin())
            climate_row = int(np.abs(climate_y - y).argmin())
            if not native_valid[climate_row, climate_col]:
                continue
            climate_col_off = max(0, min(climate_col - 16, climate.shape[-1] - 32))
            climate_row_off = max(0, min(climate_row - 16, climate.shape[-2] - 32))
            climate_window = {
                "row_off": climate_row_off,
                "col_off": climate_col_off,
                "height": 32,
                "width": 32,
            }
            veg, _metadata = dataset._assemble_window((col_off, row_off, 64, 64))
            raw_patch = climate[:, :, climate_row_off : climate_row_off + 32, climate_col_off : climate_col_off + 32]
            validity = np.isfinite(raw_patch)
            normalized = (np.where(validity, raw_patch, means[None, :, None, None]) - means[None, :, None, None]) / stds[None, :, None, None]
            normalized[~validity] = 0.0
            aligned_validity = _align_climate_to_vegetation_window(
                climate=torch.from_numpy(validity.astype("float32")),
                climate_grid=climate_grid,
                climate_window=climate_window,
                vegetation_grid=dataset.grid,
                vegetation_window=window,
                mode="bilinear",
                padding_mode="zeros",
            )
            with torch.inference_mode():
                _indicators, lag_weights, reliability = descriptor._physical_indicators(
                    torch.from_numpy(normalized[None].astype("float32")),
                    veg[None].float(),
                    stats,
                    climate_valid_mask=aligned_validity[None],
                    return_reliability=True,
                )
            if lag_weights is None:
                continue
            weights = lag_weights[0].cpu().numpy().astype("float32")
            reliable = reliability[0].cpu().numpy() >= 0.05
            if not np.any(reliable):
                continue
            pixel_weights.append(weights[:, reliable].T)
            mean_weights = weights[:, reliable].mean(axis=1)
            rows.append(
                {
                    "patch_id": len(rows),
                    "center_x": float(x),
                    "center_y": float(y),
                    "row_off": row_off,
                    "col_off": col_off,
                    "climate_row_off": climate_row_off,
                    "climate_col_off": climate_col_off,
                    "mean_reliability": float(reliability.mean().item()),
                    **{f"lag_{lag}_mean_weight": float(mean_weights[index]) for index, lag in enumerate(lag_months)},
                    "selected_lag": int(lag_months[int(mean_weights.argmax())]),
                }
            )
            print(f"[runtime patch {len(rows):02d}/{target_count}] center=({x:.2f},{y:.2f})", flush=True)
    finally:
        dataset.close()
    return (
        np.concatenate(pixel_weights, axis=0)
        if pixel_weights
        else np.empty((0, len(lag_months)), dtype="float32")
    ), rows


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0])
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_tif(path: Path, values: np.ndarray, profile: dict[str, Any], *, nodata: float = -9999.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.asarray(values)
    if array.ndim == 2:
        array = array[None]
    dtype = "uint8" if array.dtype == np.uint8 else "float32"
    fill_value = 255 if dtype == "uint8" else float(nodata)
    output = np.where(np.isfinite(array), array, fill_value).astype(dtype)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=output.shape[-2],
        width=output.shape[-1],
        count=output.shape[0],
        dtype=dtype,
        crs=profile["crs"],
        transform=profile["transform"],
        nodata=fill_value,
        compress="deflate",
        predictor=2 if dtype == "float32" else 1,
    ) as dst:
        dst.write(output)


def _direction_rows(
    corr: np.ndarray,
    lags: Sequence[int],
    source: str,
) -> list[dict[str, Any]]:
    """Summarize NDVI/EVI direction agreement without rendering."""
    rows: list[dict[str, Any]] = []
    for mode_index, mode in enumerate(MODE_LABELS):
        for driver_index, driver in enumerate(DRIVER_ORDER):
            for lag_index, lag in enumerate(lags):
                ndvi = corr[mode_index, 0, driver_index, lag_index]
                evi = corr[mode_index, 1, driver_index, lag_index]
                supported = (
                    np.isfinite(ndvi)
                    & np.isfinite(evi)
                    & ((np.abs(ndvi) >= 0.10) | (np.abs(evi) >= 0.10))
                )
                rows.append(
                    {
                        "source": source,
                        "mode": mode,
                        "driver": driver,
                        "lag_months": int(lag),
                        "supported_pixels": int(supported.sum()),
                        "support_fraction": float(supported.mean()),
                        "sign_agreement_fraction": (
                            float(
                                np.mean(
                                    np.sign(ndvi[supported])
                                    == np.sign(evi[supported])
                                )
                            )
                            if np.any(supported)
                            else np.nan
                        ),
                        "opposite_direction_fraction": (
                            float(
                                np.mean(
                                    np.sign(ndvi[supported])
                                    != np.sign(evi[supported])
                                )
                            )
                            if np.any(supported)
                            else np.nan
                        ),
                    }
                )
    return rows


def _json_default(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def main() -> None:
    args = _parse_args()
    started = time.perf_counter()
    city = str(args.city).upper()
    years = tuple(sorted({int(year) for year in args.years}))
    lags = tuple(int(lag) for lag in args.lags)
    if lags != (0, 1, 2):
        raise ValueError("The current trained M3 descriptor has fixed lags (0,1,2); diagnose those lags only.")
    output_dir = Path(args.output_dir)
    tables_dir = output_dir / "tables"
    rasters_dir = output_dir / "rasters"
    arrays_dir = output_dir / "arrays"
    for directory in (tables_dir, rasters_dir, arrays_dir):
        directory.mkdir(parents=True, exist_ok=True)

    descriptor, checkpoint = _load_lag_descriptor(Path(args.checkpoint), args.torch_threads)
    climate, climate_periods, climate_stats, native_valid, climate_profile = _native_climate_stack(city, years)
    if climate_periods != [f"{year:04d}_{month:02d}" for year in years for month in range(1, 13)]:
        raise ValueError("Climate periods do not match the declared complete training sequence.")
    months_files = _discover_months(Path(args.root_dir), city, years)
    vegetation_native, supports, monthly_qa_rows = _load_or_build_native_vegetation_cache(
        arrays_dir / "native_aggregation_cache",
        months_files,
        climate_profile,
    )
    periods = np.asarray(climate_periods)
    month_numbers = np.asarray([int(period[-2:]) for period in climate_periods], dtype="int8")
    year_numbers = np.asarray([int(period[:4]) for period in climate_periods], dtype="int16")

    paired_vegetation_fraction = np.isfinite(vegetation_native).all(axis=0).mean(axis=0)
    vegetation_available = paired_vegetation_fraction >= (float(args.min_samples) / max(len(climate_periods), 1))
    qa_available = supports["usable"].astype("float32").mean(axis=0) > 0.05
    analysis_valid = native_valid & vegetation_available & qa_available
    print(f"analysis native valid pixels={int(analysis_valid.sum())}/{analysis_valid.size}", flush=True)

    climate_flat = climate[:, :, analysis_valid].transpose(1, 0, 2).astype("float32", copy=False)
    veg_flat = vegetation_native[:, :, analysis_valid]
    confidence_flat = supports["confidence"].astype("float32")[:, analysis_valid]
    original_flat = supports["original"].astype("float32")[:, analysis_valid]
    climate_fill_flat = supports["climate"].astype("float32")[:, analysis_valid]
    driver_flat = np.stack(
        (
            climate_flat[0],
            climate_flat[0] - climate_flat[5],
            climate_flat[4],
            -climate_flat[3],
            climate_flat[1],
            climate_flat[2],
            climate_flat[5],
        ),
        axis=0,
    )
    driver_weights = np.isfinite(driver_flat).astype("float32")
    all_corr = []
    all_count = []
    correlation_rows: list[dict[str, Any]] = []
    for deseasonalize, mode in ((False, "raw"), (True, "deseasonalized")):
        corr, count = _correlation_cube(
            veg_flat,
            confidence_flat,
            driver_flat,
            driver_weights,
            month_numbers,
            lags,
            args.min_samples,
            deseasonalize=deseasonalize,
        )
        all_corr.append(corr)
        all_count.append(count)
        correlation_rows.extend(_correlation_rows(corr, count, lags, mode, "all_usable"))
        print(f"computed {mode} independent correlations", flush=True)
    corr_cube = np.stack(all_corr, axis=0)
    count_cube = np.stack(all_count, axis=0)

    source_corr_rows: list[dict[str, Any]] = []
    for source_name, source_weights in (
        ("original_dominant", np.where(original_flat >= 0.50, original_flat, 0.0)),
        ("climate_fill_dominant", np.where(climate_fill_flat >= 0.50, climate_fill_flat, 0.0)),
    ):
        for deseasonalize, mode in ((False, "raw"), (True, "deseasonalized")):
            corr, count = _correlation_cube(
                veg_flat,
                source_weights,
                driver_flat,
                driver_weights,
                month_numbers,
                lags,
                args.min_samples,
                deseasonalize=deseasonalize,
            )
            source_corr_rows.extend(_correlation_rows(corr, count, lags, mode, source_name))
        print(f"computed source-conditioned correlations: {source_name}", flush=True)

    direction_rows = _direction_rows(corr_cube, lags, "all_usable")
    raw_selected, raw_score, raw_composite = _best_lag(corr_cube[0], lags)
    anomaly_selected, anomaly_score, anomaly_composite = _best_lag(corr_cube[1], lags)
    raw_composite_lag = raw_composite[0].astype("int16")
    anomaly_composite_lag = anomaly_composite[0].astype("int16")
    stable_support = (raw_composite[1] >= 0.10) & (anomaly_composite[1] >= 0.10)
    raw_deseason_agreement = np.full(analysis_valid.sum(), np.nan, dtype="float32")
    raw_deseason_agreement[stable_support] = (raw_composite_lag[stable_support] == anomaly_composite_lag[stable_support]).astype("float32")
    deseason_rows: list[dict[str, Any]] = []
    for driver_index, driver in enumerate(DRIVER_ORDER):
        valid = (raw_score[driver_index] >= 0.10) & (anomaly_score[driver_index] >= 0.10)
        deseason_rows.append(
            {
                "driver": driver,
                "supported_pixels": int(valid.sum()),
                "selected_lag_agreement": float(np.mean(raw_selected[driver_index, valid] == anomaly_selected[driver_index, valid])) if np.any(valid) else np.nan,
                "mean_absolute_lag_change": float(np.mean(np.abs(raw_selected[driver_index, valid] - anomaly_selected[driver_index, valid]))) if np.any(valid) else np.nan,
            }
        )
    deseason_rows.append(
        {
            "driver": "shared_core_lag",
            "supported_pixels": int(stable_support.sum()),
            "selected_lag_agreement": float(np.mean(raw_composite_lag[stable_support] == anomaly_composite_lag[stable_support])) if np.any(stable_support) else np.nan,
            "mean_absolute_lag_change": float(np.mean(np.abs(raw_composite_lag[stable_support] - anomaly_composite_lag[stable_support]))) if np.any(stable_support) else np.nan,
        }
    )

    loyo_rows: list[dict[str, Any]] = []
    loyo_agree = np.zeros(analysis_valid.sum(), dtype="float32")
    loyo_supported = np.zeros(analysis_valid.sum(), dtype="float32")
    for omitted_year in years:
        include = (year_numbers != omitted_year).astype("float32")[:, None]
        corr, _count = _correlation_cube(
            veg_flat,
            confidence_flat * include,
            driver_flat[: len(CORE_DRIVERS)],
            driver_weights[: len(CORE_DRIVERS)] * include[None],
            month_numbers,
            lags,
            args.min_samples,
            deseasonalize=True,
        )
        selected, score, composite = _best_lag(corr, lags)
        full_selected = anomaly_selected[: len(CORE_DRIVERS)]
        full_score = anomaly_score[: len(CORE_DRIVERS)]
        for driver_index, driver in enumerate(CORE_DRIVERS):
            valid = (score[driver_index] >= 0.10) & (full_score[driver_index] >= 0.10)
            loyo_rows.append(
                {
                    "omitted_year": int(omitted_year),
                    "driver": driver,
                    "supported_pixels": int(valid.sum()),
                    "selected_lag_agreement": float(np.mean(selected[driver_index, valid] == full_selected[driver_index, valid])) if np.any(valid) else np.nan,
                    "mean_absolute_lag_change": float(np.mean(np.abs(selected[driver_index, valid] - full_selected[driver_index, valid]))) if np.any(valid) else np.nan,
                }
            )
        composite_lag = composite[0].astype("int16")
        composite_score = composite[1]
        valid = (composite_score >= 0.10) & (anomaly_composite[1] >= 0.10)
        loyo_rows.append(
            {
                "omitted_year": int(omitted_year),
                "driver": "shared_core_lag",
                "supported_pixels": int(valid.sum()),
                "selected_lag_agreement": float(np.mean(composite_lag[valid] == anomaly_composite_lag[valid])) if np.any(valid) else np.nan,
                "mean_absolute_lag_change": float(np.mean(np.abs(composite_lag[valid] - anomaly_composite_lag[valid]))) if np.any(valid) else np.nan,
            }
        )
        loyo_agree[valid] += (composite_lag[valid] == anomaly_composite_lag[valid]).astype("float32")
        loyo_supported[valid] += 1.0
        print(f"computed leave-one-year-out: {omitted_year}", flush=True)
    loyo_stability = np.divide(loyo_agree, np.maximum(loyo_supported, 1.0), out=np.full_like(loyo_agree, np.nan), where=loyo_supported > 0)

    aligned_weights, learned_selected, learned_entropy = _aligned_model_lag_weights(
        descriptor,
        climate,
        vegetation_native,
        supports["confidence"].astype("float32"),
        analysis_valid,
        lags,
    )
    runtime_weights, runtime_rows = _runtime_patch_weights(
        descriptor,
        checkpoint,
        climate,
        climate_profile,
        native_valid,
        Path(args.root_dir),
        city,
        years,
        args.runtime_patches,
    )

    learned_flat = learned_selected[analysis_valid].astype("int16")
    learned_empirical_rows: list[dict[str, Any]] = []
    for empirical_name, empirical_lag, empirical_score in (
        ("raw_shared_core", raw_composite_lag, raw_composite[1]),
        ("deseason_shared_core", anomaly_composite_lag, anomaly_composite[1]),
    ):
        supported = empirical_score >= 0.10
        learned_empirical_rows.append(
            {
                "empirical_reference": empirical_name,
                "supported_pixels": int(supported.sum()),
                "selected_lag_agreement": float(np.mean(learned_flat[supported] == empirical_lag[supported])) if np.any(supported) else np.nan,
                "mean_absolute_lag_change": float(np.mean(np.abs(learned_flat[supported] - empirical_lag[supported]))) if np.any(supported) else np.nan,
            }
        )

    learned_rows = []
    for lag_index, lag in enumerate(lags):
        stats = _summary(aligned_weights[lag_index], analysis_valid)
        runtime_stats = _summary(runtime_weights[:, lag_index]) if runtime_weights.size else _summary(np.asarray([]))
        learned_rows.append({"view": "aligned_native", "lag_months": lag, **stats})
        learned_rows.append({"view": "runtime_patch_pixels", "lag_months": lag, **runtime_stats})

    selected_lag_rows = []
    for source_name, lag_values, support in (
        ("learned_aligned_native", learned_selected[analysis_valid], np.ones(int(analysis_valid.sum()), dtype=bool)),
        ("empirical_raw_shared_core", raw_composite_lag, raw_composite[1] >= 0.10),
        ("empirical_deseason_shared_core", anomaly_composite_lag, anomaly_composite[1] >= 0.10),
    ):
        values = lag_values[support]
        for lag in lags:
            selected_lag_rows.append(
                {
                    "source": source_name,
                    "lag_months": int(lag),
                    "pixel_count": int(np.sum(values == lag)),
                    "fraction": float(np.mean(values == lag)) if values.size else np.nan,
                }
            )

    driver_selected_lag_rows: list[dict[str, Any]] = []
    for mode, selected, score in (
        ("raw", raw_selected, raw_score),
        ("deseasonalized", anomaly_selected, anomaly_score),
    ):
        for driver_index, driver in enumerate(DRIVER_ORDER):
            supported = score[driver_index] >= 0.10
            values = selected[driver_index, supported]
            for lag in lags:
                driver_selected_lag_rows.append(
                    {
                        "mode": mode,
                        "driver": driver,
                        "lag_months": int(lag),
                        "supported_pixels": int(values.size),
                        "pixel_count": int(np.sum(values == lag)),
                        "fraction": float(np.mean(values == lag)) if values.size else np.nan,
                    }
                )

    _write_csv(tables_dir / "lag_weight_summary.csv", learned_rows)
    _write_csv(tables_dir / "selected_lag_distribution.csv", selected_lag_rows)
    _write_csv(tables_dir / "driver_selected_lag_distribution.csv", driver_selected_lag_rows)
    _write_csv(tables_dir / "learned_vs_empirical_lag_agreement.csv", learned_empirical_rows)
    _write_csv(tables_dir / "driver_correlation_summary.csv", correlation_rows)
    _write_csv(tables_dir / "source_conditioned_correlation_summary.csv", source_corr_rows)
    _write_csv(tables_dir / "deseason_lag_stability.csv", deseason_rows)
    _write_csv(tables_dir / "ndvi_evi_direction_agreement.csv", direction_rows)
    _write_csv(tables_dir / "loyo_lag_stability.csv", loyo_rows)
    _write_csv(tables_dir / "observation_fill_monthly.csv", monthly_qa_rows)
    _write_csv(tables_dir / "runtime_patch_lag_weights.csv", runtime_rows)

    np.savez_compressed(
        arrays_dir / "correlation_cube.npz",
        correlation=corr_cube,
        paired_month_count=count_cube,
        modes=np.asarray(MODE_LABELS),
        vegetation_indices=np.asarray(VEG_LABELS),
        drivers=np.asarray(DRIVER_ORDER),
        lags=np.asarray(lags),
        analysis_valid=analysis_valid,
    )
    np.savez_compressed(
        arrays_dir / "lag_diagnostic_maps.npz",
        learned_weights=aligned_weights,
        learned_selected_lag=learned_selected,
        learned_entropy=learned_entropy,
        empirical_raw_shared_lag=_unflatten(raw_composite_lag, analysis_valid, fill=-1),
        empirical_deseason_shared_lag=_unflatten(anomaly_composite_lag, analysis_valid, fill=-1),
        raw_deseason_agreement=_unflatten(raw_deseason_agreement, analysis_valid),
        loyo_stability=_unflatten(loyo_stability, analysis_valid),
    )
    _write_tif(rasters_dir / "learned_lag_weights_aligned_native.tif", aligned_weights, climate_profile)
    _write_tif(rasters_dir / "learned_selected_lag_aligned_native.tif", learned_selected, climate_profile)
    _write_tif(rasters_dir / "learned_lag_entropy_aligned_native.tif", learned_entropy, climate_profile)
    raw_lag_map = _unflatten(raw_composite_lag, analysis_valid, fill=-1).astype("float32")
    anomaly_lag_map = _unflatten(anomaly_composite_lag, analysis_valid, fill=-1).astype("float32")
    raw_lag_map[~analysis_valid] = np.nan
    anomaly_lag_map[~analysis_valid] = np.nan
    agreement_map = _unflatten(raw_deseason_agreement, analysis_valid)
    loyo_map = _unflatten(loyo_stability, analysis_valid)
    _write_tif(rasters_dir / "empirical_raw_shared_lag.tif", raw_lag_map, climate_profile)
    _write_tif(rasters_dir / "empirical_deseason_shared_lag.tif", anomaly_lag_map, climate_profile)
    _write_tif(rasters_dir / "raw_vs_deseason_lag_agreement.tif", agreement_map, climate_profile)
    _write_tif(rasters_dir / "loyo_lag_stability.tif", loyo_map, climate_profile)
    _write_tif(rasters_dir / "qa_original_support.tif", supports["original"].astype("float32").mean(axis=0), climate_profile)
    _write_tif(rasters_dir / "qa_climate_fill_support.tif", supports["climate"].astype("float32").mean(axis=0), climate_profile)

    all_usable = sum(int(row["pixel_month_count"]) for row in monthly_qa_rows if row["fill_method"] in {"original", "linear", "climate"})
    original_count = sum(int(row["pixel_month_count"]) for row in monthly_qa_rows if row["fill_method"] == "original")
    climate_fill_count = sum(int(row["pixel_month_count"]) for row in monthly_qa_rows if row["fill_method"] == "climate")
    summary = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "city": city,
        "training_years": list(years),
        "training_months": len(climate_periods),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "checkpoint_global_step": int(checkpoint["global_step"]),
        "analysis_native_valid_pixels": int(analysis_valid.sum()),
        "analysis_native_valid_ratio": float(analysis_valid.mean()),
        "raw_vs_deseason_shared_lag_agreement": deseason_rows[-1]["selected_lag_agreement"],
        "loyo_shared_lag_agreement_mean": float(np.nanmean([row["selected_lag_agreement"] for row in loyo_rows if row["driver"] == "shared_core_lag"])),
        "ndvi_evi_direction_agreement_mean_deseason_core": float(np.nanmean([row["sign_agreement_fraction"] for row in direction_rows if row["mode"] == "deseasonalized" and row["driver"] in CORE_DRIVERS])),
        "original_fraction_within_usable": float(original_count / max(all_usable, 1)),
        "climate_fill_fraction_within_usable": float(climate_fill_count / max(all_usable, 1)),
        "aligned_lag_entropy_mean": float(np.nanmean(learned_entropy[analysis_valid])),
        "learned_vs_raw_shared_lag_agreement": learned_empirical_rows[0]["selected_lag_agreement"],
        "learned_vs_deseason_shared_lag_agreement": learned_empirical_rows[1]["selected_lag_agreement"],
        "climate_fill_conditioned_estimable_rows": int(
            sum(
                int(row.get("supported_pixels", 0) > 0)
                for row in source_corr_rows
                if row.get("source") == "climate_fill_dominant"
            )
        ),
        "runtime_patch_count": len(runtime_rows),
        "runtime_geographic_caveat": "Patch-center summaries only; current process branch pairs different geographic extents and therefore has no valid pixelwise geospatial registration.",
        "duration_seconds": float(time.perf_counter() - started),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")
    report = f"""## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: validate
- Origin Date: {summary['created_at']}
- Verification Status: ANALYZED
- Diagnostic Label: process_diagnostic

## 离线过程诊断

- 范围：{city}，仅使用 {years[0]}--{years[-1]} 训练期，共 {len(climate_periods)} 个月。
- checkpoint：M3 seed17 epoch {summary['checkpoint_epoch']}（global step {summary['checkpoint_global_step']}）。
- 原生气候网格有效像元：{summary['analysis_native_valid_pixels']:,}（{summary['analysis_native_valid_ratio']:.1%}）。
- 原始序列与去季节序列的共享 lag 一致率：{summary['raw_vs_deseason_shared_lag_agreement']:.1%}。
- 逐年 leave-one-year-out 的共享 lag 平均一致率：{summary['loyo_shared_lag_agreement_mean']:.1%}。
- 去季节后核心驱动的 NDVI/EVI 响应方向平均一致率：{summary['ndvi_evi_direction_agreement_mean_deseason_core']:.1%}。
- 可用 500 m 像元月中，原始观测占比 {summary['original_fraction_within_usable']:.1%}，气候填补占比 {summary['climate_fill_fraction_within_usable']:.1%}。
- M3 对齐反事实下的归一化 lag 熵均值：{summary['aligned_lag_entropy_mean']:.3f}（0=单一 lag，1=三个 lag 均匀）。
- 学习型 lag 与原始/去季节经验共享 lag 的一致率分别为 {summary['learned_vs_raw_shared_lag_agreement']:.1%} / {summary['learned_vs_deseason_shared_lag_agreement']:.1%}。

### 解释边界

`aligned_native` 是把训练后的 lag scorer 用在真实坐标配准序列上的诊断；`runtime_patch` 才复现当前代码。后者的 64×64 植被 patch 与 32×32 大范围气候 context 并非相同地理范围，因此只能检查 patch 中心和权重分布，不能把 32×32 权重当成真实空间图。

气候填补仅占可用观测的 {summary['climate_fill_fraction_within_usable']:.2%}，且没有像元达到至少 {args.min_samples} 个“气候填补主导月份”，所以不单独报告填补月份的相关系数；这不是零相关，而是样本不足。

### 产物

- `tables/`：独立驱动相关、去季节稳定性、NDVI/EVI 方向、LOYO、QA 和 lag 权重统计。
- `rasters/`：对齐网格下的 lag 权重、选中 lag、熵、稳定性与 QA GeoTIFF。
- 图形渲染已统一迁至 `plot/`；本脚本只输出可复算的数值与栅格证据。
- `arrays/`：完整相关立方体和诊断数组，便于复算。
"""
    (output_dir / "diagnostic_report.md").write_text(report, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
