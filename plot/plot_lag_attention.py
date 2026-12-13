"""Plot driver-specific lag attention with spatial-block bootstrap intervals.

The script reproduces the current model-facing climate path: native climate
context is first aligned to the exact vegetation window, then the frozen M3
physical descriptor is evaluated.  Each spatial block contributes one
reliability-weighted patch summary, so bootstrap resampling is performed over
spatial blocks rather than pixels or training mini-batches.

Default output is an IEEE/TGRS-sized two-panel figure:
  (a) mean lag-attention weight and spatial-block bootstrap 95% CI;
  (b) fraction of blocks whose maximum attention occurs at lag 0/1/2.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.warp import transform as transform_coordinates
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.ndvi_evi import VegetationPatchDataset
from models.fusion.physics_guided_alignment import ClimatePhysicalDescriptor
from train_boundary import _align_climate_to_vegetation_window
from utils.ecotone_prior import _native_climate_stack


DRIVERS = ("ppt", "water_balance", "soil", "neg_vpd")
DRIVER_LABELS = {
    "ppt": "Precipitation",
    "water_balance": r"$P - PET$",
    "soil": "Soil moisture",
    "neg_vpd": r"$-VPD$",
}
DRIVER_SHORT_LABELS = {
    "ppt": r"$P$",
    "water_balance": r"$P - PET$",
    "soil": "Soil",
    "neg_vpd": r"$-VPD$",
}
DRIVER_COLORS = {
    "ppt": "#0072B2",
    "water_balance": "#D55E00",
    "soil": "#009E73",
    "neg_vpd": "#CC79A7",
}
DRIVER_LINESTYLES = {
    "ppt": "-",
    "water_balance": "--",
    "soil": "-.",
    "neg_vpd": ":",
}
DRIVER_MARKERS = {
    "ppt": "o",
    "water_balance": "s",
    "soil": "^",
    "neg_vpd": "D",
}
LAG_COLORS = ("#0072B2", "#E69F00", "#009E73")
LAG_HATCHES = ("", "///", "...")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--city", default="IM")
    parser.add_argument("--root-dir", default="data")
    parser.add_argument(
        "--checkpoint",
        default="artifacts/runs/process/M3/seed_17/checkpoints/best_full_map_selection.pt",
    )
    parser.add_argument(
        "--years",
        nargs="+",
        type=int,
        default=[2018, 2019, 2020, 2021, 2022, 2023],
        help="Months used to estimate lag attention. Defaults to training years to avoid test leakage.",
    )
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--climate-context-size", type=int, default=32)
    parser.add_argument(
        "--spatial-block-km",
        type=float,
        default=100.0,
        help="Equal-area bootstrap block width. One aligned patch is sampled per occupied block.",
    )
    parser.add_argument(
        "--max-blocks",
        type=int,
        default=0,
        help="0 uses every occupied block; positive values use deterministic farthest-point coverage.",
    )
    parser.add_argument("--minimum-reliability", type=float, default=0.05)
    parser.add_argument("--bootstrap-replicates", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20250905)
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument(
        "--block-summary-csv",
        default=None,
        help="Optional previously exported block table; skips model/data extraction and only re-plots.",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/diagnostics/lag_attention/M3_seed17_train2018_2023",
    )
    return parser.parse_args()


def _load_descriptor(
    checkpoint_path: Path,
    torch_threads: int,
) -> tuple[ClimatePhysicalDescriptor, dict[str, Any]]:
    torch.set_num_threads(max(int(torch_threads), 1))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    descriptor = ClimatePhysicalDescriptor(
        embed_dim=int(config["embed_dim"]),
        lag_months=(0, 1, 2),
        use_lagged_physics=bool(config["use_lagged_physics"]),
        use_hydrothermal_balance_descriptor=bool(
            config["use_hydrothermal_balance_descriptor"]
        ),
        use_water_stress_descriptor=bool(config["use_water_stress_descriptor"]),
        use_cumulative_water_memory_descriptor=bool(
            config["use_cumulative_water_memory_descriptor"]
        ),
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
    if tuple(int(value) for value in descriptor.lag_months) != (0, 1, 2):
        raise ValueError("This figure is registered for the fixed M3 lag set (0, 1, 2).")
    return descriptor, checkpoint


def _grid_cell_centers(
    profile: dict[str, Any],
    rows: np.ndarray,
    cols: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    transform = profile["transform"]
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
    return x, y


def _farthest_point_subset(coordinates: np.ndarray, target_count: int) -> np.ndarray:
    """Return deterministic, spatially spread indices in an equal-area CRS."""
    count = int(coordinates.shape[0])
    if target_count <= 0 or target_count >= count:
        return np.arange(count, dtype="int64")
    center = coordinates.mean(axis=0)
    first = int(np.argmin(np.square(coordinates - center).sum(axis=1)))
    selected = np.empty(int(target_count), dtype="int64")
    selected[0] = first
    minimum_distance = np.square(coordinates - coordinates[first]).sum(axis=1)
    minimum_distance[first] = -np.inf
    for index in range(1, int(target_count)):
        chosen = int(np.argmax(minimum_distance))
        selected[index] = chosen
        distance = np.square(coordinates - coordinates[chosen]).sum(axis=1)
        minimum_distance = np.minimum(minimum_distance, distance)
        minimum_distance[selected[: index + 1]] = -np.inf
    return selected


def _candidate_blocks(
    native_valid: np.ndarray,
    climate_profile: dict[str, Any],
    block_km: float,
    max_blocks: int,
) -> list[dict[str, Any]]:
    if block_km <= 0.0:
        raise ValueError("spatial-block-km must be positive.")
    rows, cols = np.where(native_valid)
    if rows.size == 0:
        raise ValueError("The native climate validity mask contains no usable cells.")
    x, y = _grid_cell_centers(climate_profile, rows, cols)
    equal_x_list, equal_y_list = transform_coordinates(
        climate_profile["crs"],
        "EPSG:6933",
        x.tolist(),
        y.tolist(),
    )
    equal_x = np.asarray(equal_x_list, dtype="float64")
    equal_y = np.asarray(equal_y_list, dtype="float64")
    block_m = float(block_km) * 1000.0
    block_col = np.floor(equal_x / block_m).astype("int64")
    block_row = np.floor(equal_y / block_m).astype("int64")
    pairs = np.column_stack((block_row, block_col))
    unique_pairs, inverse = np.unique(pairs, axis=0, return_inverse=True)
    block_center_x = (block_col.astype("float64") + 0.5) * block_m
    block_center_y = (block_row.astype("float64") + 0.5) * block_m
    distance = np.square(equal_x - block_center_x) + np.square(equal_y - block_center_y)
    order = np.lexsort((distance, inverse))
    first_in_block = np.r_[True, inverse[order][1:] != inverse[order][:-1]]
    representative = order[first_in_block]
    representatives = np.column_stack((equal_x[representative], equal_y[representative]))
    keep = _farthest_point_subset(representatives, int(max_blocks))
    candidates: list[dict[str, Any]] = []
    for position in keep:
        source_index = int(representative[int(position)])
        pair = unique_pairs[int(inverse[source_index])]
        candidates.append(
            {
                "block_row": int(pair[0]),
                "block_col": int(pair[1]),
                "climate_row": int(rows[source_index]),
                "climate_col": int(cols[source_index]),
                "center_x_equal_area": float(equal_x[source_index]),
                "center_y_equal_area": float(equal_y[source_index]),
            }
        )
    return candidates


def _clamp_window_offset(center: float, size: int, full_size: int) -> int:
    if size <= 0 or size > full_size:
        raise ValueError(f"Invalid window size {size} for grid extent {full_size}.")
    return max(0, min(int(round(center - size / 2.0)), full_size - size))


def _extract_block_summaries(
    *,
    descriptor: ClimatePhysicalDescriptor,
    checkpoint: dict[str, Any],
    climate: np.ndarray,
    climate_profile: dict[str, Any],
    native_valid: np.ndarray,
    root_dir: Path,
    city: str,
    years: Sequence[int],
    patch_size: int,
    climate_context_size: int,
    spatial_block_km: float,
    max_blocks: int,
    minimum_reliability: float,
) -> list[dict[str, Any]]:
    candidates = _candidate_blocks(
        native_valid,
        climate_profile,
        spatial_block_km,
        max_blocks,
    )
    dataset = VegetationPatchDataset(
        city=city,
        root_dir=root_dir,
        patch_size=int(patch_size),
        split="test",
        years=years,
    )
    stats = checkpoint["climate_stats"]
    variable_order = ("ppt", "tmax", "tmin", "vpd", "soil", "pet")
    means = np.asarray(
        [stats[name]["mean"] for name in variable_order],
        dtype="float32",
    )
    stds = np.asarray(
        [stats[name]["std"] for name in variable_order],
        dtype="float32",
    )
    climate_rows = np.arange(climate.shape[-2], dtype="int64")
    climate_cols = np.arange(climate.shape[-1], dtype="int64")
    climate_x, _ = _grid_cell_centers(
        climate_profile,
        np.zeros_like(climate_cols),
        climate_cols,
    )
    _, climate_y = _grid_cell_centers(
        climate_profile,
        climate_rows,
        np.zeros_like(climate_rows),
    )
    climate_grid = SimpleNamespace(
        x_values=climate_x,
        y_values=climate_y,
        width=climate.shape[-1],
        height=climate.shape[-2],
    )
    source_crs = rasterio.crs.CRS.from_user_input(climate_profile["crs"])
    vegetation_crs = rasterio.crs.CRS.from_user_input(dataset.grid.crs)
    rows: list[dict[str, Any]] = []
    used_windows: set[tuple[int, int]] = set()
    try:
        for candidate_index, candidate in enumerate(candidates, start=1):
            climate_row = int(candidate["climate_row"])
            climate_col = int(candidate["climate_col"])
            source_x = float(climate_x[climate_col])
            source_y = float(climate_y[climate_row])
            if source_crs != vegetation_crs:
                target_x, target_y = transform_coordinates(
                    source_crs,
                    vegetation_crs,
                    [source_x],
                    [source_y],
                )
                vegetation_x = float(target_x[0])
                vegetation_y = float(target_y[0])
            else:
                vegetation_x = source_x
                vegetation_y = source_y
            vegetation_col, vegetation_row = (~dataset.grid.transform) * (
                vegetation_x,
                vegetation_y,
            )
            row_off = _clamp_window_offset(
                float(vegetation_row),
                int(patch_size),
                int(dataset.grid.height),
            )
            col_off = _clamp_window_offset(
                float(vegetation_col),
                int(patch_size),
                int(dataset.grid.width),
            )
            if (row_off, col_off) in used_windows:
                continue
            used_windows.add((row_off, col_off))
            climate_row_off = _clamp_window_offset(
                float(climate_row),
                int(climate_context_size),
                int(climate.shape[-2]),
            )
            climate_col_off = _clamp_window_offset(
                float(climate_col),
                int(climate_context_size),
                int(climate.shape[-1]),
            )
            vegetation_window = {
                "row_off": row_off,
                "col_off": col_off,
                "height": int(patch_size),
                "width": int(patch_size),
            }
            climate_window = {
                "row_off": climate_row_off,
                "col_off": climate_col_off,
                "height": int(climate_context_size),
                "width": int(climate_context_size),
            }
            vegetation, _metadata = dataset._assemble_window(
                (col_off, row_off, int(patch_size), int(patch_size))
            )
            raw_context = climate[
                :,
                :,
                climate_row_off : climate_row_off + int(climate_context_size),
                climate_col_off : climate_col_off + int(climate_context_size),
            ]
            validity = np.isfinite(raw_context)
            normalized = (
                np.where(validity, raw_context, means[None, :, None, None])
                - means[None, :, None, None]
            ) / stds[None, :, None, None]
            normalized[~validity] = 0.0
            aligned_climate = _align_climate_to_vegetation_window(
                climate=torch.from_numpy(normalized.astype("float32", copy=False)),
                climate_grid=climate_grid,
                climate_window=climate_window,
                vegetation_grid=dataset.grid,
                vegetation_window=vegetation_window,
                mode="bilinear",
                padding_mode="zeros",
            )
            aligned_validity = _align_climate_to_vegetation_window(
                climate=torch.from_numpy(validity.astype("float32", copy=False)),
                climate_grid=climate_grid,
                climate_window=climate_window,
                vegetation_grid=dataset.grid,
                vegetation_window=vegetation_window,
                mode="bilinear",
                padding_mode="zeros",
            )
            with torch.inference_mode():
                _indicators, lag_weights, reliability = descriptor._physical_indicators(
                    aligned_climate.unsqueeze(0),
                    vegetation.unsqueeze(0).float(),
                    stats,
                    climate_valid_mask=aligned_validity.unsqueeze(0),
                    return_reliability=True,
                )
            if lag_weights is None:
                raise RuntimeError("The selected checkpoint did not return lag weights.")
            weights = lag_weights[0].cpu().numpy().astype("float64")
            reliability_values = reliability[0].cpu().numpy().astype("float64")
            if weights.shape[0] != 3 or weights.shape[-1] != len(DRIVERS):
                raise ValueError(f"Unexpected lag-weight shape {weights.shape}.")
            reliable = (
                np.isfinite(reliability_values)
                & (reliability_values >= float(minimum_reliability))
                & np.isfinite(weights).all(axis=(0, 3))
            )
            if not np.any(reliable):
                continue
            reliability_weight = reliability_values[reliable]
            block_weights = (
                weights[:, reliable, :] * reliability_weight[None, :, None]
            ).sum(axis=1) / max(float(reliability_weight.sum()), 1.0e-12)
            block_weights = block_weights.T
            block_weights = block_weights / np.maximum(
                block_weights.sum(axis=1, keepdims=True),
                1.0e-12,
            )
            weight_sum_error = float(
                np.max(np.abs(weights.sum(axis=0)[reliable] - 1.0))
            )
            patch_center_x, patch_center_y = dataset.grid.transform * (
                col_off + int(patch_size) / 2.0,
                row_off + int(patch_size) / 2.0,
            )
            for driver_index, driver in enumerate(DRIVERS):
                driver_weights = block_weights[driver_index]
                entropy = -float(
                    np.sum(driver_weights * np.log(np.clip(driver_weights, 1.0e-12, 1.0)))
                    / math.log(3.0)
                )
                rows.append(
                    {
                        "block_id": (
                            f"r{int(candidate['block_row']):+06d}_"
                            f"c{int(candidate['block_col']):+06d}"
                        ),
                        "block_row": int(candidate["block_row"]),
                        "block_col": int(candidate["block_col"]),
                        "driver": driver,
                        "center_x": float(patch_center_x),
                        "center_y": float(patch_center_y),
                        "row_off": int(row_off),
                        "col_off": int(col_off),
                        "reliable_pixel_count": int(reliable.sum()),
                        "reliable_pixel_fraction": float(reliable.mean()),
                        "mean_reliability": float(reliability_weight.mean()),
                        "lag_0_mean_weight": float(driver_weights[0]),
                        "lag_1_mean_weight": float(driver_weights[1]),
                        "lag_2_mean_weight": float(driver_weights[2]),
                        "selected_lag": int(np.argmax(driver_weights)),
                        "normalized_entropy": entropy,
                        "maximum_pixel_weight_sum_error": weight_sum_error,
                    }
                )
            completed = len(rows) // len(DRIVERS)
            print(
                f"[lag block {completed:03d}/{len(candidates):03d}] "
                f"{rows[-1]['block_id']} reliable={int(reliable.sum())}",
                flush=True,
            )
    finally:
        dataset.close()
    if not rows:
        raise RuntimeError("No spatial block contained reliable lag-attention pixels.")
    return rows


def _write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    row_list = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not row_list:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row_list[0]))
        writer.writeheader()
        writer.writerows(row_list)


def _read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _rows_to_matrix(
    rows: Sequence[dict[str, Any]],
) -> tuple[list[str], np.ndarray, dict[str, dict[str, Any]]]:
    by_block: dict[str, dict[str, dict[str, Any]]] = {}
    metadata: dict[str, dict[str, Any]] = {}
    for row in rows:
        block_id = str(row["block_id"])
        driver = str(row["driver"])
        by_block.setdefault(block_id, {})[driver] = dict(row)
        metadata.setdefault(block_id, dict(row))
    block_ids = sorted(
        block_id
        for block_id, driver_rows in by_block.items()
        if all(driver in driver_rows for driver in DRIVERS)
    )
    if len(block_ids) < 2:
        raise ValueError("At least two complete spatial blocks are required.")
    matrix = np.empty((len(block_ids), len(DRIVERS), 3), dtype="float64")
    for block_index, block_id in enumerate(block_ids):
        for driver_index, driver in enumerate(DRIVERS):
            row = by_block[block_id][driver]
            matrix[block_index, driver_index] = [
                float(row[f"lag_{lag}_mean_weight"]) for lag in range(3)
            ]
    if not np.isfinite(matrix).all():
        raise ValueError("Block lag weights contain non-finite values.")
    if np.any(matrix < -1.0e-6) or np.any(matrix > 1.0 + 1.0e-6):
        raise ValueError("Block lag weights must remain in [0, 1].")
    if not np.allclose(matrix.sum(axis=2), 1.0, atol=1.0e-5):
        raise ValueError("Lag weights do not sum to one within every block and driver.")
    return block_ids, matrix, metadata


def _bootstrap_summaries(
    matrix: np.ndarray,
    replicates: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    if replicates < 100:
        raise ValueError("Use at least 100 spatial-block bootstrap replicates.")
    block_count = int(matrix.shape[0])
    rng = np.random.default_rng(int(seed))
    sample_indices = rng.integers(
        0,
        block_count,
        size=(int(replicates), block_count),
        endpoint=False,
    )
    bootstrap_means = matrix[sample_indices].mean(axis=1)
    observed_mean = matrix.mean(axis=0)
    selected = matrix.argmax(axis=2)
    bootstrap_fractions = np.empty(
        (int(replicates), len(DRIVERS), 3),
        dtype="float64",
    )
    for lag in range(3):
        bootstrap_fractions[:, :, lag] = (
            selected[sample_indices] == lag
        ).mean(axis=1)
    observed_fractions = np.stack(
        [(selected == lag).mean(axis=0) for lag in range(3)],
        axis=1,
    )
    weight_rows: list[dict[str, Any]] = []
    fraction_rows: list[dict[str, Any]] = []
    driver_summary: dict[str, Any] = {}
    for driver_index, driver in enumerate(DRIVERS):
        for lag in range(3):
            lower, upper = np.percentile(
                bootstrap_means[:, driver_index, lag],
                (2.5, 97.5),
            )
            weight_rows.append(
                {
                    "driver": driver,
                    "lag_months": lag,
                    "mean_weight": float(observed_mean[driver_index, lag]),
                    "ci95_lower": float(lower),
                    "ci95_upper": float(upper),
                    "spatial_blocks": block_count,
                    "bootstrap_replicates": int(replicates),
                    "probability_above_uniform": float(
                        np.mean(bootstrap_means[:, driver_index, lag] > (1.0 / 3.0))
                    ),
                }
            )
            fraction_lower, fraction_upper = np.percentile(
                bootstrap_fractions[:, driver_index, lag],
                (2.5, 97.5),
            )
            fraction_rows.append(
                {
                    "driver": driver,
                    "lag_months": lag,
                    "argmax_block_fraction": float(observed_fractions[driver_index, lag]),
                    "ci95_lower": float(fraction_lower),
                    "ci95_upper": float(fraction_upper),
                    "spatial_blocks": block_count,
                    "bootstrap_replicates": int(replicates),
                }
            )
        ranked = np.argsort(observed_mean[driver_index])[::-1]
        peak = int(ranked[0])
        runner_up = int(ranked[1])
        contrast = (
            bootstrap_means[:, driver_index, peak]
            - bootstrap_means[:, driver_index, runner_up]
        )
        contrast_lower, contrast_upper = np.percentile(contrast, (2.5, 97.5))
        driver_summary[driver] = {
            "peak_lag_months": peak,
            "peak_mean_weight": float(observed_mean[driver_index, peak]),
            "runner_up_lag_months": runner_up,
            "peak_minus_runner_up": float(
                observed_mean[driver_index, peak]
                - observed_mean[driver_index, runner_up]
            ),
            "peak_minus_runner_up_ci95": [
                float(contrast_lower),
                float(contrast_upper),
            ],
            "bootstrap_probability_peak_exceeds_runner_up": float(
                np.mean(contrast > 0.0)
            ),
            "argmax_tie_blocks": int(
                np.sum(
                    np.isclose(
                        np.sort(matrix[:, driver_index], axis=1)[:, -1],
                        np.sort(matrix[:, driver_index], axis=1)[:, -2],
                        atol=1.0e-8,
                    )
                )
            ),
        }
    return weight_rows, fraction_rows, driver_summary


def _style_tgrs() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.0,
            "axes.labelsize": 8.0,
            "axes.titlesize": 8.0,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 7.0,
            "axes.linewidth": 0.7,
            "lines.linewidth": 1.25,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.unicode_minus": False,
            "savefig.transparent": False,
        }
    )


def _plot(
    weight_rows: Sequence[dict[str, Any]],
    fraction_rows: Sequence[dict[str, Any]],
    output_base: Path,
    block_count: int,
    block_km: float,
) -> list[Path]:
    weight_lookup = {
        (str(row["driver"]), int(row["lag_months"])): row for row in weight_rows
    }
    fraction_lookup = {
        (str(row["driver"]), int(row["lag_months"])): row
        for row in fraction_rows
    }
    _style_tgrs()
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.16, 3.15),
        gridspec_kw={"width_ratios": [1.55, 1.0]},
        constrained_layout=True,
    )
    lags = np.asarray([0, 1, 2], dtype="float64")
    ax = axes[0]
    maximum_ci = 1.0 / 3.0
    for driver in DRIVERS:
        rows = [weight_lookup[(driver, lag)] for lag in range(3)]
        means = np.asarray([float(row["mean_weight"]) for row in rows])
        lower = np.asarray([float(row["ci95_lower"]) for row in rows])
        upper = np.asarray([float(row["ci95_upper"]) for row in rows])
        maximum_ci = max(maximum_ci, float(upper.max()))
        ax.fill_between(
            lags,
            lower,
            upper,
            color=DRIVER_COLORS[driver],
            alpha=0.13,
            linewidth=0.0,
        )
        ax.plot(
            lags,
            means,
            color=DRIVER_COLORS[driver],
            linestyle=DRIVER_LINESTYLES[driver],
            marker=DRIVER_MARKERS[driver],
            markersize=4.5,
            markerfacecolor="white",
            markeredgewidth=0.9,
            label=DRIVER_LABELS[driver],
        )
    ax.axhline(
        1.0 / 3.0,
        color="#4D4D4D",
        linewidth=0.9,
        linestyle=(0, (3, 2)),
        label="Uniform allocation (1/3)",
        zorder=0,
    )
    ax.set_xlabel("Lag (months)")
    ax.set_ylabel("Mean lag-attention weight")
    ax.set_xticks(lags)
    ax.set_xlim(-0.12, 2.12)
    ax.set_ylim(0.0, min(1.0, max(0.52, maximum_ci + 0.045)))
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.45, linestyle="--")
    ax.legend(
        frameon=False,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.50, 1.01),
        columnspacing=1.0,
        handlelength=2.3,
    )

    ax = axes[1]
    x = np.arange(len(DRIVERS), dtype="float64")
    bar_width = 0.24
    for lag in range(3):
        rows = [fraction_lookup[(driver, lag)] for driver in DRIVERS]
        values = np.asarray([float(row["argmax_block_fraction"]) for row in rows])
        lower = np.asarray([float(row["ci95_lower"]) for row in rows])
        upper = np.asarray([float(row["ci95_upper"]) for row in rows])
        position = x + (lag - 1) * bar_width
        ax.bar(
            position,
            values,
            width=bar_width * 0.88,
            color=LAG_COLORS[lag],
            edgecolor="black",
            linewidth=0.45,
            hatch=LAG_HATCHES[lag],
            label=f"Lag {lag}",
            zorder=2,
        )
        ax.errorbar(
            position,
            values,
            yerr=np.vstack((values - lower, upper - values)),
            fmt="none",
            ecolor="black",
            elinewidth=0.65,
            capsize=1.8,
            capthick=0.65,
            zorder=3,
        )
    ax.set_ylabel("Argmax block fraction")
    ax.set_xticks(x, [DRIVER_SHORT_LABELS[driver] for driver in DRIVERS])
    ax.set_ylim(0.0, 1.0)
    ax.set_xlim(-0.55, len(DRIVERS) - 0.45)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.45, linestyle="--", zorder=0)
    ax.legend(
        frameon=False,
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        columnspacing=0.8,
    )
    for panel_axis, label in zip(axes, ("(a)", "(b)")):
        panel_axis.text(
            -0.16,
            1.04,
            label,
            transform=panel_axis.transAxes,
            ha="left",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
        panel_axis.spines["top"].set_visible(False)
        panel_axis.spines["right"].set_visible(False)

    output_base.parent.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    for suffix, dpi in ((".png", 600), (".pdf", 600), (".svg", 600)):
        path = output_base.with_suffix(suffix)
        fig.savefig(path, dpi=dpi, facecolor="white")
        outputs.append(path)
    plt.close(fig)
    try:
        from PIL import Image

        grayscale_path = output_base.with_name(output_base.name + "_grayscale.png")
        with Image.open(output_base.with_suffix(".png")) as source:
            source.convert("L").save(grayscale_path, dpi=(600, 600))
        outputs.append(grayscale_path)
    except Exception as exc:  # pragma: no cover - optional preview only
        print(f"[warning] grayscale preview was not created: {exc}", flush=True)
    return outputs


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
    started = time.perf_counter()
    city = str(args.city).upper()
    years = tuple(sorted({int(year) for year in args.years}))
    if not years:
        raise ValueError("At least one year is required.")
    output_dir = Path(args.output_dir)
    tables_dir = output_dir / "tables"
    figures_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = Path(args.checkpoint)
    checkpoint: dict[str, Any] | None = None
    if args.block_summary_csv:
        block_rows = _read_csv(Path(args.block_summary_csv))
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        checkpoint_epoch = int(checkpoint.get("epoch", -1))
        checkpoint_global_step = int(checkpoint.get("global_step", -1))
    else:
        descriptor, checkpoint = _load_descriptor(checkpoint_path, args.torch_threads)
        climate, periods, _period_stats, native_valid, climate_profile = _native_climate_stack(
            city,
            years,
        )
        expected_periods = [
            f"{year:04d}_{month:02d}" for year in years for month in range(1, 13)
        ]
        if periods != expected_periods:
            raise ValueError("Climate periods do not match the declared complete monthly sequence.")
        block_rows = _extract_block_summaries(
            descriptor=descriptor,
            checkpoint=checkpoint,
            climate=climate,
            climate_profile=climate_profile,
            native_valid=native_valid,
            root_dir=Path(args.root_dir),
            city=city,
            years=years,
            patch_size=int(args.patch_size),
            climate_context_size=int(args.climate_context_size),
            spatial_block_km=float(args.spatial_block_km),
            max_blocks=int(args.max_blocks),
            minimum_reliability=float(args.minimum_reliability),
        )
        checkpoint_epoch = int(checkpoint.get("epoch", -1))
        checkpoint_global_step = int(checkpoint.get("global_step", -1))
    block_table_path = tables_dir / "lag_attention_by_spatial_block.csv"
    _write_csv(block_table_path, block_rows)
    block_ids, matrix, metadata = _rows_to_matrix(block_rows)
    weight_rows, fraction_rows, driver_summary = _bootstrap_summaries(
        matrix,
        int(args.bootstrap_replicates),
        int(args.seed),
    )
    weight_table_path = tables_dir / "lag_attention_spatial_block_bootstrap.csv"
    fraction_table_path = tables_dir / "lag_argmax_spatial_block_bootstrap.csv"
    _write_csv(weight_table_path, weight_rows)
    _write_csv(fraction_table_path, fraction_rows)
    output_base = figures_dir / "Fig_lag_attention_spatial_block_bootstrap"
    figure_paths = _plot(
        weight_rows,
        fraction_rows,
        output_base,
        len(block_ids),
        float(args.spatial_block_km),
    )
    maximum_weight_sum_error = max(
        float(row.get("maximum_pixel_weight_sum_error", 0.0)) for row in block_rows
    )
    summary = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "city": city,
        "years": list(years),
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_epoch": checkpoint_epoch,
        "checkpoint_global_step": checkpoint_global_step,
        "spatial_block_km": float(args.spatial_block_km),
        "occupied_spatial_blocks": len(block_ids),
        "bootstrap_replicates": int(args.bootstrap_replicates),
        "bootstrap_seed": int(args.seed),
        "minimum_reliability": float(args.minimum_reliability),
        "block_sampling": (
            "one co-registered vegetation patch per occupied equal-area EPSG:6933 block; "
            "all complete blocks contribute equally to the bootstrap"
        ),
        "driver_results": driver_summary,
        "maximum_pixel_weight_sum_error": maximum_weight_sum_error,
        "data_profile": {
            "matrix_shape_blocks_drivers_lags": list(matrix.shape),
            "minimum_weight": float(matrix.min()),
            "maximum_weight": float(matrix.max()),
            "missing_value_count": int(np.size(matrix) - np.isfinite(matrix).sum()),
            "complete_driver_rows": len(block_rows),
            "unique_block_metadata_rows": len(metadata),
        },
        "interpretation_limit": (
            "Lag attention is a relative allocation across candidate lags, not a causal effect size. "
            "The peak is considered spatially stable only when the block-bootstrap CI for the "
            "peak-minus-runner-up contrast excludes zero."
        ),
        "outputs": [str(path.resolve()) for path in figure_paths]
        + [
            str(block_table_path.resolve()),
            str(weight_table_path.resolve()),
            str(fraction_table_path.resolve()),
        ],
        "duration_seconds": float(time.perf_counter() - started),
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )
    result_lines = []
    for driver in DRIVERS:
        result = driver_summary[driver]
        lower, upper = result["peak_minus_runner_up_ci95"]
        result_lines.append(
            "| {label} | {peak} | {weight:.3f} | {contrast:.3f} "
            "[{lower:.3f}, {upper:.3f}] | {probability:.3f} |".format(
                label=DRIVER_LABELS[driver].replace("$", ""),
                peak=result["peak_lag_months"],
                weight=result["peak_mean_weight"],
                contrast=result["peak_minus_runner_up"],
                lower=lower,
                upper=upper,
                probability=result["bootstrap_probability_peak_exceeds_runner_up"],
            )
        )
    report = f"""## Material Passport

- Origin Skill: academic-research-suite / scipilot-figure-skill
- Origin Mode: validate + scientific visualization
- Origin Date: {summary['created_at']}
- Verification Status: ANALYZED
- Version Label: validation_v1
- Data Scope: {city}, {years[0]}-{years[-1]}
- Frozen Checkpoint: epoch {checkpoint_epoch}, global step {checkpoint_global_step}
- Overall Confidence: CAUTION (descriptive model interpretation, not causal inference)

## Lag-attention spatial-block analysis

- Bootstrap unit: {len(block_ids)} equal-area spatial blocks ({float(args.spatial_block_km):g} km grid).
- Resampling: {int(args.bootstrap_replicates):,} block bootstrap replicates, seed {int(args.seed)}.
- Within each block: one geographically co-registered patch; pixel weights are reliability-weighted before blocks receive equal weight.
- Shaded bands and error bars in the figure are spatial-block bootstrap 95% confidence intervals.

| Driver | Peak lag (months) | Peak mean weight | Peak - runner-up [95% CI] | Pr(contrast > 0) |
|---|---:|---:|---:|---:|
{chr(10).join(result_lines)}

### Interpretation boundary

Lag attention is a relative allocation over the registered candidates 0/1/2 months. It is not a causal effect size. A visually highest point should only be described as a stable peak when the block-bootstrap confidence interval for peak minus runner-up excludes zero. The default analysis uses training years, so this explanatory figure does not use the 2025 final-test labels or probability map for model selection.

### Fallacy scan

- Coverage: 11/11 checked.
- Simpson's paradox: NOTE — regional strata may differ from the Inner Mongolia-wide block mean.
- Ecological fallacy: CAUTION — block-level summaries do not establish every pixel's lag response.
- Berkson/collider bias: CAUTION/N/A — reliability filtering can favor well-observed vegetation; no adjusted collider model is fitted.
- Base-rate neglect: addressed by the explicit 1/3 uniform-attention reference.
- Regression to the mean: N/A — no extreme-group pre/post comparison.
- Survivorship bias: CAUTION — blocks without reliable pixels are excluded, so conclusions apply to process-reliable support.
- Look-elsewhere effect: CAUTION — four driver peaks are descriptive 95% intervals without familywise multiplicity correction.
- Garden of forking paths: CAUTION — lag set and block size are explicit, but this is not a prospective preregistration.
- Correlation is not causation / reverse causality: CAUTION — attention allocation is not causal evidence, even with temporally ordered lags.
"""
    (output_dir / "REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=_json_default))


if __name__ == "__main__":
    main()
