"""Diagnostic rendering for the canonical L4 ecological prior.

Prior construction stays in :mod:`utils.ecotone_prior`; this module owns the
optional Matplotlib rendering so numerical analysis does not import a plotting
backend.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot.plot_colormaps import probability_colormap
from utils.ecotone_prior import (
    EVIDENCE_CALIBRATION_PERCENTILES,
    _calibration_statistics,
    _discover_filled_files,
    _log,
    _output_paths,
    _read_prior_array,
    _temporal_mean_band_stream,
    get_reference_profile,
)
from utils.hydrothermal import robust_normalize_np


def _robust_visualization_array(
    array: np.ndarray,
    valid_mask: np.ndarray,
    *,
    binary: bool,
) -> np.ndarray:
    values = np.asarray(array, dtype="float32")
    if binary:
        output = np.clip(np.nan_to_num(values, nan=0.0), 0.0, 1.0)
        output[~np.asarray(valid_mask, dtype=bool)] = 0.0
        return output.astype("float32")
    return robust_normalize_np(
        values,
        valid_mask,
        lower_percentile=EVIDENCE_CALIBRATION_PERCENTILES[0],
        upper_percentile=EVIDENCE_CALIBRATION_PERCENTILES[1],
    ).astype("float32")


def _visualization_stats(
    array: np.ndarray,
    valid_mask: np.ndarray,
    *,
    value_space: str,
) -> str:
    stats = _calibration_statistics(array, valid_mask)
    return (
        f"{value_space}: P50={stats['p50']:.3f}  P95={stats['p95']:.3f}\n"
        f">=0.5={100.0 * stats['ge_0p5_ratio']:.1f}%"
    )


def _save_prior_panel(
    arrays: list[tuple[str, np.ndarray, bool]],
    valid_mask: np.ndarray,
    output: Path,
    *,
    robust_view: bool,
    city: str,
) -> None:
    cols = 6
    rows = int(math.ceil(len(arrays) / cols))
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(26, max(11, rows * 3.9)),
        constrained_layout=True,
    )
    axes_flat = np.asarray(axes).reshape(-1)
    cmap = probability_colormap(masked_color="#eeeeee")
    for axis, (title, raw_array, binary) in zip(axes_flat, arrays, strict=False):
        if robust_view:
            display_array = _robust_visualization_array(
                raw_array,
                valid_mask,
                binary=binary,
            )
        else:
            display_array = np.clip(
                np.nan_to_num(np.asarray(raw_array, dtype="float32"), nan=0.0),
                0.0,
                1.0,
            )
        masked = np.ma.array(display_array, mask=~np.asarray(valid_mask, dtype=bool))
        image = axis.imshow(masked, cmap=cmap, vmin=0.0, vmax=1.0)
        scale_name = "binary" if binary else ("P2-P98 view" if robust_view else "fixed 0-1")
        stats_array = display_array if robust_view and not binary else raw_array
        value_space = "display" if robust_view and not binary else "raw"
        axis.set_title(
            f"{title} [{scale_name}]\n"
            f"{_visualization_stats(stats_array, valid_mask, value_space=value_space)}",
            fontsize=9,
        )
        axis.set_xticks([])
        axis.set_yticks([])
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    for axis in axes_flat[len(arrays) :]:
        axis.axis("off")
    view_name = (
        "per-layer P2-P98 diagnostic scaling"
        if robust_view
        else "shared fixed [0, 1] scale"
    )
    fig.suptitle(f"{city} gradient ecotone prior - {view_name}", fontsize=14)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def visualize_ecotone_prior_for_city(
    city: str,
    output_path: str | Path | None = None,
) -> Path:
    """Save fixed-scale and P2--P98 diagnostic panels for prior layers."""
    city = city.upper()
    reference_profile, _ = get_reference_profile(city)
    expected = (int(reference_profile["height"]), int(reference_profile["width"]))
    paths = _output_paths(city)
    required = (
        "vegetation",
        "climate",
        "coupling",
        "dynamic",
        "gradient_transition",
        "coupling_gate",
        "vegetation_gate",
        "climate_gate",
        "ecotone_strict_core",
        "ecotone_core_belt",
        "soft",
        "mask",
        "reliability",
        "conflict",
    )
    missing = [str(paths[name]) for name in required if not paths[name].exists()]
    if missing:
        raise FileNotFoundError(
            "Ecotone prior outputs are missing. Run "
            f"python run.py --stage build-ecotone-prior --city {city} --overwrite first. "
            f"Missing: {missing}"
        )

    filled_files = _discover_filled_files(city)
    ndvi_mean = _temporal_mean_band_stream(filled_files, 3, expected)
    evi_mean = _temporal_mean_band_stream(filled_files, 4, expected)
    reliability = _read_prior_array(paths["reliability"])
    supervision_mask = _read_prior_array(paths["mask"])
    process_valid = np.isfinite(supervision_mask) & (supervision_mask > 0.5)
    if not np.any(process_valid):
        raise ValueError("Cannot visualize priors because the process-valid domain is empty.")
    arrays: list[tuple[str, np.ndarray, bool]] = [
        ("NDVI mean", ndvi_mean, False),
        ("EVI mean", evi_mean, False),
        ("vegetation gradient", _read_prior_array(paths["vegetation"]), False),
        ("climate gradient", _read_prior_array(paths["climate"]), False),
        ("veg-climate coupling", _read_prior_array(paths["coupling"]), False),
        ("vegetation-climate mean (no coupling)", _read_prior_array(paths["dynamic"]), False),
        ("coupling gate", _read_prior_array(paths["coupling_gate"]), True),
        ("vegetation gate", _read_prior_array(paths["vegetation_gate"]), True),
        ("climate gate", _read_prior_array(paths["climate_gate"]), True),
        ("ecotone strict core", _read_prior_array(paths["ecotone_strict_core"]), True),
        ("supervision mask", supervision_mask, True),
        ("weak-label reliability", reliability, False),
        ("evidence conflict", _read_prior_array(paths["conflict"]), False),
        ("ecotone soft label", _read_prior_array(paths["soft"]), False),
    ]

    output = (
        Path(output_path)
        if output_path is not None
        else paths["soft"].parent / f"ecotone_prior_{city}.png"
    )
    robust_output = output.with_name(f"{output.stem}_p2_p98{output.suffix}")
    output.parent.mkdir(parents=True, exist_ok=True)
    _save_prior_panel(arrays, process_valid, output, robust_view=False, city=city)
    _save_prior_panel(arrays, process_valid, robust_output, robust_view=True, city=city)
    _log(f"Saved fixed-scale ecotone prior visualization: {output}")
    _log(f"Saved P2-P98 ecotone prior visualization: {robust_output}")
    return output
