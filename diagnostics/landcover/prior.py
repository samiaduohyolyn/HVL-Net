"""WorldCover-only L0 diagnostic construction, isolated from canonical L4."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from experiments.artifacts import created_at, timestamped, write_artifact_manifest

try:
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import reproject
except ImportError:  # pragma: no cover - exercised only without geospatial dependencies.
    rasterio = None
    Resampling = None
    reproject = None

try:
    from scipy import ndimage
except ImportError:  # pragma: no cover
    ndimage = None


RAW_TO_COMPACT_WORLDCOVER = {
    10: 1,
    20: 2,
    30: 3,
    40: 4,
    50: 5,
    60: 6,
    70: 7,
    80: 8,
    90: 9,
    95: 10,
    100: 11,
}


def _require_rasterio() -> None:
    if rasterio is None or reproject is None or Resampling is None:
        raise ImportError("rasterio is required to construct the LC-only diagnostic prior.")


def _find_worldcover_path(city: str, data_dir: str | Path) -> Path:
    directory = Path(data_dir) / "worldcover" / city.upper()
    if not directory.exists():
        raise FileNotFoundError(f"WorldCover directory not found: {directory}")
    candidates = sorted(directory.glob(f"*{city.upper()}*.tif")) or sorted(directory.glob("*.tif"))
    if not candidates:
        raise FileNotFoundError(f"No WorldCover GeoTIFF found in {directory}.")
    return candidates[0]


def _read_worldcover_compact(path: Path, reference_profile: dict[str, Any]) -> np.ndarray:
    _require_rasterio()
    output = np.full((int(reference_profile["height"]), int(reference_profile["width"])), 12, dtype="uint8")
    with rasterio.open(path) as dataset:
        source = dataset.read(1)
        nodata = dataset.nodata
        if source.shape != output.shape or dataset.transform != reference_profile["transform"] or dataset.crs != reference_profile["crs"]:
            temporary = np.zeros_like(output, dtype="float32")
            reproject(
                source=source.astype("float32"),
                destination=temporary,
                src_transform=dataset.transform,
                src_crs=dataset.crs,
                dst_transform=reference_profile["transform"],
                dst_crs=reference_profile["crs"],
                resampling=Resampling.nearest,
                src_nodata=nodata,
                dst_nodata=255,
            )
            source = temporary.astype("int32")
        else:
            source = source[: output.shape[0], : output.shape[1]].astype("int32")
    max_value = int(np.nanmax(source)) if source.size else 0
    if max_value <= 12:
        compact = source.astype("int32")
        compact[(compact < 0) | (compact > 12)] = 12
        return compact.astype("uint8")
    compact = np.full(source.shape, 12, dtype="uint8")
    for raw, value in RAW_TO_COMPACT_WORLDCOVER.items():
        compact[source == raw] = value
    return compact


def _task_vegetation_groups(compact: np.ndarray) -> np.ndarray:
    """Map WorldCover to broad vegetated systems in the generalized task."""
    groups = np.zeros_like(compact, dtype="uint8")
    groups[(compact == 1) | (compact == 2) | (compact == 10)] = 1
    groups[compact == 3] = 2
    groups[compact == 4] = 3
    groups[compact == 9] = 4
    groups[compact == 11] = 2
    return groups


def build_non_built_task_domain_mask(
    city: str,
    reference_profile: dict[str, Any],
    data_dir: str | Path = "data",
) -> np.ndarray:
    """Return the predefined analysis domain, excluding only built-up class 5."""
    compact = _read_worldcover_compact(
        _find_worldcover_path(city, data_dir),
        reference_profile,
    )
    return (compact != 5).astype("uint8")


def _remove_small_components(binary: np.ndarray, min_pixels: int = 9) -> np.ndarray:
    mask = np.asarray(binary, dtype=bool)
    if not np.any(mask) or ndimage is None:
        return mask
    labels, _count = ndimage.label(mask, structure=ndimage.generate_binary_structure(2, 2))
    sizes = np.bincount(labels.ravel())
    keep = sizes >= int(min_pixels)
    keep[0] = False
    return keep[labels]


def build_landcover_transition_diagnostic(
    city: str,
    reference_profile: dict[str, Any],
    data_dir: str | Path = "data",
) -> tuple[np.ndarray, dict[str, float]]:
    """Build the explicit L0 land-cover transition shortcut diagnostic."""
    compact = _read_worldcover_compact(_find_worldcover_path(city, data_dir), reference_profile)
    groups = _task_vegetation_groups(compact)
    valid = groups > 0
    transitions = np.zeros_like(valid, dtype=bool)
    for row_offset, col_offset in ((1, 0), (0, 1)):
        center = groups[:-row_offset or None, :-col_offset or None]
        neighbor = groups[row_offset:, col_offset:]
        pair_valid = (center > 0) & (neighbor > 0)
        pair_transition = pair_valid & (center != neighbor)
        if row_offset:
            transitions[:-row_offset, :] |= pair_transition
            transitions[row_offset:, :] |= pair_transition
        else:
            transitions[:, :-col_offset] |= pair_transition
            transitions[:, col_offset:] |= pair_transition
    transitions = _remove_small_components(transitions, 9)
    if ndimage is not None:
        transitions = ndimage.binary_closing(transitions, structure=np.ones((3, 3), dtype=bool))
    prior = transitions.astype("float32")
    return prior, {
        "diagnostic_role": "lc_only_l0_not_training_target",
        "transition_ratio": float(prior.mean()),
        "valid_task_vegetation_ratio": float(valid.mean()),
        "ignored_ratio": float((~valid).mean()),
    }


def _reference_profile(city: str, data_dir: str | Path) -> tuple[dict[str, Any], Path]:
    """Read the process-grid profile without importing the weak-label builder."""
    _require_rasterio()
    directory = Path(data_dir) / "ndvi_evi_filled" / city.upper()
    candidates = sorted(directory.glob("*_filled.tif"))
    if not candidates:
        raise FileNotFoundError(
            f"No processed vegetation reference raster found in {directory}."
        )
    path = candidates[0]
    with rasterio.open(path) as dataset:
        profile = dataset.profile.copy()
        profile.update(
            crs=dataset.crs,
            transform=dataset.transform,
            width=dataset.width,
            height=dataset.height,
        )
    return profile, path


def _diagnostic_output_paths(city: str, data_dir: str | Path) -> dict[str, Path]:
    root = (
        Path(data_dir)
        / "ecotone_prior"
        / city.upper()
        / "diagnostics"
        / "landcover"
    )
    return {
        "prior": root / f"landcover_transition_diagnostic_{city.upper()}_L0.tif",
        "diagnostics": root / f"landcover_prior_diagnostics_{city.upper()}_L0.json",
        "manifest": root / f"landcover_prior_artifact_manifest_{city.upper()}_L0.json",
    }


def landcover_diagnostic_prior_path(
    city: str,
    *,
    data_dir: str | Path = "data",
) -> Path:
    """Return the isolated LC-only L0 diagnostic raster path."""
    return _diagnostic_output_paths(city.upper(), data_dir)["prior"]


def build_landcover_diagnostic_prior_for_city(
    city: str,
    overwrite: bool = False,
    *,
    data_dir: str | Path = "data",
) -> dict[str, Any]:
    """Build and save only the LC-only L0 diagnostic raster.

    This deliberately does not create a soft weak label, supervision mask, or
    reliability map, so it cannot be consumed as the L4 training prior by
    accident.
    """
    city = city.upper()
    paths = _diagnostic_output_paths(city, data_dir)
    if (
        not overwrite
        and paths["prior"].exists()
        and paths["diagnostics"].exists()
    ):
        print(timestamped(f"Skipped LC-only L0 diagnostic for {city}: outputs already exist."))
        return json.loads(paths["diagnostics"].read_text(encoding="utf-8"))

    reference_profile, reference_path = _reference_profile(city, data_dir)
    prior, metrics = build_landcover_transition_diagnostic(
        city,
        reference_profile,
        data_dir=data_dir,
    )
    paths["prior"].parent.mkdir(parents=True, exist_ok=True)
    profile = reference_profile.copy()
    profile.update(
        driver="GTiff",
        count=1,
        dtype="float32",
        nodata=-9999.0,
        compress="deflate",
    )
    artifact_created_at = created_at()
    with rasterio.open(paths["prior"], "w", **profile) as dataset:
        dataset.write(np.asarray(prior, dtype="float32"), 1)
        dataset.set_band_description(1, "lc_only_l0_diagnostic_prior")
        dataset.update_tags(
            created_at=artifact_created_at,
            artifact_role="lc_only_l0_diagnostic_not_training_target",
        )

    payload: dict[str, Any] = {
        "created_at": artifact_created_at,
        "city": city,
        "diagnostic_variant": "L0",
        "diagnostic_role": "landcover_only_not_training_target",
        "reference_path": str(reference_path),
        "prior_path": str(paths["prior"]),
        **metrics,
    }
    paths["diagnostics"].write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    write_artifact_manifest(
        paths["manifest"],
        artifact_type="landcover_l0_diagnostic",
        files={"prior": paths["prior"], "diagnostics": paths["diagnostics"]},
        metadata={
            "city": city,
            "diagnostic_variant": "L0",
            "training_target": False,
        },
    )
    print(timestamped(f"LC-only L0 diagnostic written to {paths['prior'].parent}."))
    return payload


__all__ = [
    "RAW_TO_COMPACT_WORLDCOVER",
    "build_landcover_diagnostic_prior_for_city",
    "build_landcover_transition_diagnostic",
    "build_non_built_task_domain_mask",
    "landcover_diagnostic_prior_path",
]
