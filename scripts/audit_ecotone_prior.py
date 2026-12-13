"""Audit a rebuilt generalized ecological-transition prior before training."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from scipy import ndimage


def _read(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    with rasterio.open(path) as dataset:
        array = dataset.read(1).astype("float32")
        metadata = {
            "shape": [dataset.height, dataset.width],
            "crs": str(dataset.crs),
            "transform": list(dataset.transform)[:6],
            "nodata": dataset.nodata,
        }
    return array, metadata


def _pearson(left: np.ndarray, right: np.ndarray, domain: np.ndarray) -> float:
    ok = domain & np.isfinite(left) & np.isfinite(right)
    if not np.any(ok):
        return 0.0
    x = left[ok].astype("float64", copy=False)
    y = right[ok].astype("float64", copy=False)
    if float(x.std()) < 1.0e-12 or float(y.std()) < 1.0e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _ratio(condition: np.ndarray, domain: np.ndarray) -> float:
    return float(condition[domain].mean()) if np.any(domain) else 0.0


def _neighbor_difference(array: np.ndarray, valid: np.ndarray) -> float:
    horizontal = valid[:, 1:] & valid[:, :-1]
    vertical = valid[1:, :] & valid[:-1, :]
    differences = []
    if np.any(horizontal):
        differences.append(np.abs(array[:, 1:] - array[:, :-1])[horizontal])
    if np.any(vertical):
        differences.append(np.abs(array[1:, :] - array[:-1, :])[vertical])
    if not differences:
        return 0.0
    return float(np.concatenate(differences).mean())


def audit_prior(city: str, root_dir: Path) -> dict[str, Any]:
    city = city.upper()
    prior_dir = root_dir / "ecotone_prior" / city
    paths = {
        "soft": prior_dir / f"ecotone_soft_label_{city}.tif",
        "mask": prior_dir / f"ecotone_supervision_mask_{city}.tif",
        "reliability": prior_dir / f"ecotone_reliability_{city}.tif",
        "conflict": prior_dir / f"ecotone_evidence_conflict_{city}.tif",
        "vegetation": prior_dir / f"vegetation_gradient_prior_{city}.tif",
        "climate": prior_dir / f"climate_gradient_prior_{city}.tif",
        "coupling": prior_dir / f"veg_climate_coupling_prior_{city}.tif",
        "landcover_placeholder": prior_dir / f"landcover_transition_diagnostic_{city}.tif",
        "diagnostics": prior_dir / f"ecotone_prior_diagnostics_{city}.json",
    }
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Prior audit inputs are missing: {missing}")

    soft, raster_metadata = _read(paths["soft"])
    mask, _ = _read(paths["mask"])
    reliability, _ = _read(paths["reliability"])
    conflict, _ = _read(paths["conflict"])
    vegetation, _ = _read(paths["vegetation"])
    climate, _ = _read(paths["climate"])
    coupling, _ = _read(paths["coupling"])
    landcover_placeholder, _ = _read(paths["landcover_placeholder"])
    diagnostics = json.loads(paths["diagnostics"].read_text(encoding="utf-8"))

    valid = np.isfinite(mask) & (mask > 0.5)
    valid_soft = soft[valid]
    valid_reliability = reliability[valid]
    high = valid & (soft >= (2.0 / 3.0))
    positive = valid & (soft >= 0.3)

    labels, component_count = ndimage.label(
        positive,
        structure=ndimage.generate_binary_structure(2, 2),
    )
    component_sizes = np.bincount(labels.ravel())[1:]
    positive_pixels = int(positive.sum())

    structure = ndimage.generate_binary_structure(2, 2)
    edge_1 = valid & ~ndimage.binary_erosion(valid, structure=structure, iterations=1)
    eroded_4 = ndimage.binary_erosion(valid, structure=structure, iterations=4)
    eroded_8 = ndimage.binary_erosion(valid, structure=structure, iterations=8)
    ring_5_to_8 = eroded_4 & ~eroded_8
    interior = eroded_8

    positive_mass_retention = float(
        np.sum(valid_soft * valid_reliability)
        / max(float(valid_soft.sum()), 1.0e-12)
    )
    negative_mass_retention = float(
        np.sum((1.0 - valid_soft) * valid_reliability)
        / max(float((1.0 - valid_soft).sum()), 1.0e-12)
    )
    high_probability_reliable_ratio = _ratio(reliability >= 0.35, high)
    retention_balance = positive_mass_retention / max(negative_mass_retention, 1.0e-12)
    # Recover the observation-support component from the canonical
    # reliability = coverage * exp(-2 * conflict) for sensitivity diagnostics.
    canonical_conflict_strength = float(diagnostics.get("conflict_strength", 2.0))
    base_coverage = np.clip(
        reliability
        * np.exp(canonical_conflict_strength * np.clip(conflict, 0.0, 1.0)),
        0.0,
        1.0,
    ).astype("float32")
    conflict_strength_sensitivity: dict[str, dict[str, float]] = {}
    for strength in (1.0, 2.0, 3.0):
        candidate_reliability = np.clip(
            base_coverage * np.exp(-strength * conflict),
            0.0,
            1.0,
        ).astype("float32")
        candidate_valid = candidate_reliability[valid]
        candidate_positive_retention = float(
            np.sum(valid_soft * candidate_valid)
            / max(float(valid_soft.sum()), 1.0e-12)
        )
        candidate_negative_retention = float(
            np.sum((1.0 - valid_soft) * candidate_valid)
            / max(float((1.0 - valid_soft).sum()), 1.0e-12)
        )
        conflict_strength_sensitivity[f"lambda_{strength:g}"] = {
            "reliability_mean": float(candidate_valid.mean()),
            "high_probability_reliable_ratio": _ratio(
                candidate_reliability >= 0.35,
                high,
            ),
            "positive_mass_retention": candidate_positive_retention,
            "negative_mass_retention": candidate_negative_retention,
            "positive_negative_retention_balance": (
                candidate_positive_retention
                / max(candidate_negative_retention, 1.0e-12)
            ),
            "soft_with_reliability_pearson": _pearson(
                soft,
                candidate_reliability,
                valid,
            ),
        }

    source_pixel_width = float(
        diagnostics["climate_gradient_prior"]["source_pixel_width"]
    )
    reference_pixel_width = abs(float(raster_metadata["transform"][0]))
    source_to_reference_ratio = source_pixel_width / max(reference_pixel_width, 1.0e-12)
    resolution_buffer = max(int(np.ceil(source_to_reference_ratio)), 1)
    edge_buffer_sensitivity: dict[str, dict[str, float]] = {}
    for buffer_pixels in sorted({1, 4, 8, resolution_buffer}):
        buffered = ndimage.binary_erosion(
            valid,
            structure=structure,
            iterations=int(buffer_pixels),
        )
        buffered_edge = buffered & ~ndimage.binary_erosion(
            buffered,
            structure=structure,
            iterations=1,
        )
        edge_buffer_sensitivity[f"buffer_{buffer_pixels}_pixels"] = {
            "retained_valid_ratio": float(
                buffered.sum() / max(int(valid.sum()), 1)
            ),
            "soft_ge_0_5_overall": _ratio(soft >= 0.5, buffered),
            "coupling_ge_0_5_overall": _ratio(coupling >= 0.5, buffered),
            "soft_ge_0_5_new_edge": _ratio(soft >= 0.5, buffered_edge),
        }

    checks = {
        "nonempty_supervision_domain": bool(np.any(valid)),
        "finite_probability_and_reliability": bool(
            np.isfinite(valid_soft).all() and np.isfinite(valid_reliability).all()
        ),
        "probability_and_reliability_in_unit_interval": bool(
            np.all((valid_soft >= 0.0) & (valid_soft <= 1.0))
            and np.all((valid_reliability >= 0.0) & (valid_reliability <= 1.0))
        ),
        "high_probability_reliable_ratio_ge_0_80": bool(
            high_probability_reliable_ratio >= 0.80
        ),
        "positive_negative_retention_balance_ge_0_80": bool(retention_balance >= 0.80),
        "landcover_placeholder_is_zero": bool(
            np.nanmax(np.abs(landcover_placeholder)) == 0.0
        ),
        "mask_aware_reprojection_recorded": bool(
            diagnostics["climate_gradient_prior"].get("reprojection_method")
            == "mask_aware_normalized_bilinear"
            and diagnostics["vegetation_climate_coupling_prior"].get(
                "reprojection_method"
            )
            == "mask_aware_normalized_bilinear"
        ),
        "discrete_lag_gradient_disabled": bool(
            not diagnostics["vegetation_climate_coupling_prior"].get(
                "discrete_selected_lag_gradient_enabled",
                True,
            )
        ),
        "no_prevalence_or_morphology_rewriting": bool(
            not diagnostics["combined"].get("regional_prevalence_forcing", True)
            and not diagnostics["combined"].get("morphological_label_rewriting", True)
            and not diagnostics["combined"].get("belt_expansion", True)
        ),
    }

    report: dict[str, Any] = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "city": city,
        "prior_variant": "L4",
        "raster_metadata": raster_metadata,
        "valid_pixel_count": int(valid.sum()),
        "valid_grid_ratio": float(valid.mean()),
        "probability": {
            "mean": float(valid_soft.mean()),
            "ratio_ge_0_3": _ratio(soft >= 0.3, valid),
            "ratio_ge_0_5": _ratio(soft >= 0.5, valid),
            "ratio_ge_2_over_3": _ratio(soft >= (2.0 / 3.0), valid),
        },
        "reliability": {
            "mean_l4": float(valid_reliability.mean()),
            "high_probability_reliable_ratio": high_probability_reliable_ratio,
            "positive_mass_retention": positive_mass_retention,
            "negative_mass_retention": negative_mass_retention,
            "positive_negative_retention_balance": retention_balance,
        },
        "conflict_strength_sensitivity": conflict_strength_sensitivity,
        "correlations": {
            "soft_with_reliability_pearson": _pearson(soft, reliability, valid),
            "soft_with_conflict_pearson": _pearson(soft, conflict, valid),
        },
        "connectivity_at_0_3": {
            "component_count_8_neighbor": int(component_count),
            "median_component_pixels": float(np.median(component_sizes))
            if component_sizes.size
            else 0.0,
            "small_component_area_ratio_le_64": float(
                component_sizes[component_sizes <= 64].sum()
                / max(positive_pixels, 1)
            ),
            "largest_component_area_ratio": float(
                component_sizes.max() / max(positive_pixels, 1)
            )
            if component_sizes.size
            else 0.0,
        },
        "edge_strata": {
            "climate_source_to_reference_pixel_ratio": source_to_reference_ratio,
            "resolution_matched_buffer_pixels": resolution_buffer,
            "soft_ge_0_5_edge_1": _ratio(soft >= 0.5, edge_1),
            "soft_ge_0_5_interior_gt_8": _ratio(soft >= 0.5, interior),
            "coupling_ge_0_5_ring_5_to_8": _ratio(
                coupling >= 0.5,
                ring_5_to_8,
            ),
            "coupling_ge_0_5_interior_gt_8": _ratio(coupling >= 0.5, interior),
            "buffer_sensitivity": edge_buffer_sensitivity,
        },
        "mean_neighbor_absolute_difference": {
            "vegetation": _neighbor_difference(vegetation, valid),
            "climate": _neighbor_difference(climate, valid),
            "coupling": _neighbor_difference(coupling, valid),
            "soft": _neighbor_difference(soft, valid),
        },
        "checks": checks,
        "ready_for_training": bool(all(checks.values())),
        "interpretation": (
            "Training readiness checks canonical L4 numerical validity, "
            "high-probability supervision retention, LC-boundary-independent targets, and recorded "
            "implementation safeguards. It is not an independent ecological validation."
        ),
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--city", type=str.upper, default="IM")
    parser.add_argument("--root-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    report = audit_prior(args.city, args.root_dir)
    output = (
        args.output
        if args.output is not None
        else args.root_dir
        / "ecotone_prior"
        / args.city
        / f"ecotone_prior_training_readiness_{args.city}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"Saved training-readiness report: {output}")
    if not report["ready_for_training"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
