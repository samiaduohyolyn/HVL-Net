"""Explicitly named LC shortcut diagnostics and output partition helpers."""

from __future__ import annotations

from typing import Any

from torch import Tensor

from metrics.boundary_metrics import boundary_fscore_with_tolerance, boundary_precision_recall_f1_iou


LEGACY_LC_KEYS = {
    "precision",
    "recall",
    "f1",
    "iou",
    "tolerant_precision",
    "tolerant_recall",
    "tolerant_f1",
}

# These metrics compare predictions back to the training weak prior. They are
# useful for internal supervision diagnostics but are not independent paper
# evaluation targets, so publication rows exclude them alongside LC metrics.
WEAK_PRIOR_DIAGNOSTIC_KEYS = {
    "ecotone_soft_iou",
    "ecotone_center_recall",
    "stable_region_false_positive_rate",
    "predicted_belt_ratio",
}


def evaluate_landcover_boundary_diagnostics(
    boundary_prob: Tensor,
    target: Tensor,
    valid_mask: Tensor,
    *,
    threshold: float,
    tolerance: int,
) -> dict[str, float]:
    """Evaluate LC agreement without exposing generic F1 names."""
    values = boundary_precision_recall_f1_iou(
        boundary_prob=boundary_prob,
        weak_boundary=target,
        valid_mask=valid_mask,
        threshold=threshold,
    )
    values.update(
        boundary_fscore_with_tolerance(
            boundary_prob=boundary_prob,
            weak_boundary=target,
            valid_mask=valid_mask,
            threshold=threshold,
            tolerance=tolerance,
        )
    )
    return {f"lc_diagnostic_{key}": float(value) for key, value in values.items()}


def publication_metric_row(row: dict[str, Any]) -> dict[str, Any]:
    """Remove LC-only values from a main/publication result row."""
    return {
        key: value
        for key, value in row.items()
        if key not in LEGACY_LC_KEYS
        and key not in WEAK_PRIOR_DIAGNOSTIC_KEYS
        and not key.startswith("lc_diagnostic_")
        and key != "landcover_transition_diagnostic_overlap"
    }


def landcover_diagnostic_row(row: dict[str, Any]) -> dict[str, Any]:
    """Return one plot-friendly LC-only row with explicit diagnostic names."""
    output: dict[str, Any] = {"threshold": row.get("threshold")}
    for key, value in row.items():
        if key.startswith("lc_diagnostic_"):
            output[key] = value
    for key in LEGACY_LC_KEYS:
        if f"lc_diagnostic_{key}" not in output and key in row:
            output[f"lc_diagnostic_{key}"] = row[key]
    if "landcover_transition_diagnostic_overlap" in row:
        output["lc_diagnostic_transition_overlap"] = row[
            "landcover_transition_diagnostic_overlap"
        ]
    return output


__all__ = [
    "LEGACY_LC_KEYS",
    "WEAK_PRIOR_DIAGNOSTIC_KEYS",
    "evaluate_landcover_boundary_diagnostics",
    "landcover_diagnostic_row",
    "publication_metric_row",
]
