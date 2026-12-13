"""Timestamped, plot-friendly experiment artifact helpers."""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable


ARTIFACT_SCHEMA_VERSION = "1.0"
_FORBIDDEN_PRIMARY_METRICS = {
    "precision",
    "recall",
    "f1",
    "iou",
    "tolerant_precision",
    "tolerant_recall",
    "tolerant_f1",
    "landcover_transition_diagnostic_overlap",
    "ecotone_soft_iou",
    "ecotone_center_recall",
    "stable_region_false_positive_rate",
    "predicted_belt_ratio",
}


def created_at() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def run_id() -> str:
    return datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%z")


def timestamped(message: str) -> str:
    return f"[{created_at()}] {message}"


def write_table_bundle(
    *,
    output_dir: str | Path,
    stem: str,
    rows: Iterable[dict[str, Any]],
    artifact_type: str,
    metadata: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write one stable CSV plus a metadata-rich JSON table object."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    materialized = [dict(row) for row in rows]
    generated = created_at()
    common = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "artifact_type": str(artifact_type),
        "created_at": generated,
        **dict(metadata or {}),
    }
    enriched = [{**common, **row} for row in materialized]
    json_path = destination / f"{stem}.json"
    csv_path = destination / f"{stem}.csv"
    json_path.write_text(
        json.dumps({**common, "rows": materialized}, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    fieldnames: list[str] = []
    for row in enriched:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        if fieldnames:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(enriched)
    return json_path, csv_path


def write_artifact_manifest(
    path: str | Path,
    *,
    artifact_type: str,
    files: dict[str, str | Path],
    metadata: dict[str, Any] | None = None,
) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "artifact_type": str(artifact_type),
        "created_at": created_at(),
        "files": {key: str(Path(value).resolve()) for key, value in files.items()},
        "metadata": dict(metadata or {}),
    }
    output.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return output


def export_jsonl_table(
    *,
    source: str | Path,
    output_dir: str | Path,
    stem: str,
    artifact_type: str,
    metadata: dict[str, Any] | None = None,
) -> tuple[Path, Path] | None:
    """Convert an append-friendly JSONL log to stable plotting CSV/JSON files."""
    source_path = Path(source)
    if not source_path.is_file():
        return None
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(source_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"Expected a JSON object at {source_path}:{line_number}.")
        rows.append(value)
    return write_table_bundle(
        output_dir=output_dir,
        stem=stem,
        rows=rows,
        artifact_type=artifact_type,
        metadata={"source": str(source_path.resolve()), **dict(metadata or {})},
    )


def _metric_scope(name: str) -> tuple[str, bool]:
    if name.startswith("crop_overlap_"):
        return "patch_overlap_diagnostic", False
    if name.startswith("clean_proxy_"):
        return "probability_quality", False
    if name.startswith(("top03_", "top06_", "top10_", "multiscale_")):
        return "display_morphology", True
    weak_supervision_names = {
        "ecotone_soft_iou",
        "ecotone_center_recall",
        "stable_region_false_positive_rate",
        "predicted_belt_ratio",
    }
    if name in weak_supervision_names:
        return "weak_supervision_diagnostic", True
    threshold_dependent_names = {
        "threshold",
        "predicted_boundary_ratio",
        "connected_components",
        "small_component_ratio",
        "mean_boundary_width",
        "main_component_ratio",
        "fragmentation_index",
        "mean_belt_width",
        "spatial_penalty",
        "display_threshold_score",
        "boundary_contrast",
        "boundary_contrast_norm",
    }
    if name in threshold_dependent_names or (
        name.endswith("_boundary_contrast")
        and not name.endswith("_soft_boundary_contrast")
    ):
        return "display_morphology", True
    if name.startswith("probability_quality."):
        return "probability_quality", False
    clean_continuous_names = {
        "generalized_ecotone_clean_score",
        "clean_score",
        "model_selection_score",
        "ecological_pearson",
        "ecological_spearman",
        "topk_overlap",
        "soft_boundary_contrast",
        "soft_boundary_contrast_norm",
    }
    if (
        name in clean_continuous_names
        or name.endswith("_spearman")
        or name.endswith("_topk_overlap")
        or name.endswith("_decile_monotonicity")
        or name.endswith("_soft_boundary_contrast")
        or name.startswith("process_")
        or name == "clean_probability_score"
    ):
        return "clean_continuous", False
    return "auxiliary_unclassified", False


def _forbidden_result_paths(mapping: dict[str, Any], *, prefix: str) -> list[str]:
    forbidden: list[str] = []
    for key, value in mapping.items():
        name = str(key)
        path = f"{prefix}.{name}"
        lowered = name.lower()
        if (
            lowered in _FORBIDDEN_PRIMARY_METRICS
            or lowered.startswith("lc_diagnostic_")
            or "landcover" in lowered
        ):
            forbidden.append(path)
        if isinstance(value, dict):
            forbidden.extend(_forbidden_result_paths(value, prefix=path))
    return forbidden


def write_final_test_artifact(
    *,
    output_paths: dict[str, Path],
    run: dict[str, Any],
    protocol: dict[str, Any],
    selection: dict[str, Any],
    metrics: dict[str, Any],
    probability_quality: dict[str, Any] | None = None,
    artifacts: dict[str, Any] | None = None,
) -> Path:
    """Write one canonical final-test JSON plus wide/long plotting tables."""
    forbidden = sorted(
        _forbidden_result_paths(dict(metrics), prefix="metrics")
        + _forbidden_result_paths(dict(probability_quality or {}), prefix="probability_quality")
    )
    if forbidden:
        raise ValueError(
            "Canonical final-test metrics must be publication-clean; move LC diagnostics to "
            f"diagnostics/landcover. Forbidden keys: {forbidden}"
        )
    generated = created_at()
    run_metadata = dict(run)
    run_metadata.setdefault("run_id", run_id())
    payload = {
        "schema_version": "ecoregion.final_test/v1",
        "artifact_type": "final_test_result",
        "created_at": generated,
        "status": "complete",
        "run": run_metadata,
        "protocol": dict(protocol),
        "selection": dict(selection),
        "metrics": dict(metrics),
        "probability_quality": dict(probability_quality or {}),
        "artifacts": dict(artifacts or {}),
    }
    result_path = output_paths["metrics"] / "final_test_result.json"
    result_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    identity = {
        "run_id": run_metadata.get("run_id", ""),
        "family": run_metadata.get("family", ""),
        "method": run_metadata.get("method", ""),
        "variant": run_metadata.get("variant", run_metadata.get("ablation_group", "")),
        "seed": run_metadata.get("seed", ""),
        "city": run_metadata.get("city", ""),
        "split": "test",
    }
    wide_row = {
        **identity,
        "threshold": selection.get("threshold", selection.get("value", "")),
        **dict(metrics),
        **{f"probability_quality.{key}": value for key, value in dict(probability_quality or {}).items()},
    }
    write_table_bundle(
        output_dir=output_paths["tables"],
        stem="final_metrics_wide",
        rows=[wide_row],
        artifact_type="final_metrics_wide",
        metadata={"source": str(result_path.resolve())},
    )

    long_rows: list[dict[str, Any]] = []
    flattened = {
        **dict(metrics),
        **{f"probability_quality.{key}": value for key, value in dict(probability_quality or {}).items()},
    }
    for name, value in flattened.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        scope, threshold_dependent = _metric_scope(str(name))
        long_rows.append(
            {
                **identity,
                "threshold": selection.get("threshold", selection.get("value", "")),
                "metric_scope": scope,
                "metric_name": str(name),
                "metric_value": float(value),
                "threshold_dependent": threshold_dependent,
            }
        )
    write_table_bundle(
        output_dir=output_paths["tables"],
        stem="final_metrics_long",
        rows=long_rows,
        artifact_type="final_metrics_long",
        metadata={"source": str(result_path.resolve())},
    )
    return result_path


__all__ = [
    "ARTIFACT_SCHEMA_VERSION",
    "created_at",
    "export_jsonl_table",
    "run_id",
    "timestamped",
    "write_artifact_manifest",
    "write_final_test_artifact",
    "write_table_bundle",
]
