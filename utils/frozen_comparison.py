"""Shared validation-freeze/final-test protocol for comparison experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


FROZEN_COMPARISON_SCHEMA_VERSION = 1
DEFAULT_THRESHOLD_GRID = tuple(round(index / 100.0, 2) for index in range(1, 100))
CLEAN_SCORE_DEFINITION = "generalized_ecotone_clean_frozen_2024_2025"


def normalized_years(values: Sequence[int] | None, *, name: str) -> list[int]:
    years = sorted({int(value) for value in values or []})
    if not years:
        raise ValueError(f"{name} must contain at least one year.")
    return years


def validate_validation_sweep(
    years: Sequence[int],
    val_years: Sequence[int],
    test_years: Sequence[int],
) -> list[int]:
    """Require comparison threshold selection to use only the full validation split."""
    selected = normalized_years(years, name="threshold-sweep years")
    validation = normalized_years(val_years, name="val_years")
    final_test = normalized_years(test_years, name="test_years")
    overlap = sorted(set(validation) & set(final_test))
    if overlap:
        raise ValueError(f"Validation and final-test years overlap: {overlap}.")
    test_overlap = sorted(set(selected) & set(final_test))
    if test_overlap:
        raise ValueError(
            "Threshold sweeping on configured final-test years is forbidden "
            f"({test_overlap}); use the frozen final-test mode."
        )
    if selected != validation:
        raise ValueError(
            f"Comparison threshold selection must use exactly val_years={validation}, got {selected}."
        )
    return selected


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evaluation_settings(args: argparse.Namespace, keys: Sequence[str]) -> dict[str, Any]:
    return {key: getattr(args, key) for key in keys}


def write_frozen_comparison_manifest(
    *,
    path: str | Path,
    family: str,
    method: str,
    city: str,
    selection_years: Sequence[int],
    val_years: Sequence[int],
    test_years: Sequence[int],
    best_selection: Mapping[str, Any],
    evaluation: Mapping[str, Any],
    artifact_path: str | Path,
    artifact_kind: str,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Write one immutable, method-specific comparison final-test manifest."""
    manifest_path = Path(path)
    if manifest_path.exists():
        raise FileExistsError(
            f"Frozen comparison manifest already exists: {manifest_path}. "
            "Do not re-select after freezing; use a new experiment output directory."
        )
    selected = validate_validation_sweep(selection_years, val_years, test_years)
    final_test = normalized_years(test_years, name="test_years")
    threshold = float(best_selection["threshold"])
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"Selected threshold must be in [0, 1], got {threshold}.")
    resolved_artifact = Path(artifact_path).resolve()
    if not resolved_artifact.exists():
        raise FileNotFoundError(f"Comparison artifact does not exist: {resolved_artifact}")
    clean_score_definition = str(evaluation.get("clean_score_version", ""))
    if clean_score_definition != CLEAN_SCORE_DEFINITION:
        raise ValueError(
            "Comparison freezing requires clean_score_version=%r; got %r."
            % (CLEAN_SCORE_DEFINITION, clean_score_definition)
        )
    payload = {
        "schema_version": FROZEN_COMPARISON_SCHEMA_VERSION,
        "status": "frozen",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        "family": str(family),
        "method": str(method),
        "city": str(city),
        "artifact": {
            "kind": str(artifact_kind),
            "path": str(resolved_artifact),
            "relative_to_manifest": os.path.relpath(
                resolved_artifact,
                manifest_path.parent,
            ).replace("\\", "/"),
            "sha256": sha256_file(resolved_artifact),
        },
        "selection": {
            "split": "validation",
            "years": selected,
            "primary_metric": "generalized_ecotone_clean_score",
            "threshold": threshold,
            "threshold_role": "display_only_not_boundary_accuracy",
            "threshold_criterion": "predefined_boundary_threshold",
            "score": float(best_selection["model_selection_score"]),
            "metrics": dict(best_selection),
            "threshold_grid": list(DEFAULT_THRESHOLD_GRID),
            "threshold_start": 0.01,
            "threshold_end": 0.99,
            "threshold_step": 0.01,
        },
        "final_test": {
            "split": "test",
            "years": final_test,
            "single_threshold_only": True,
        },
        "evaluation": dict(evaluation),
        "metadata": dict(metadata or {}),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return manifest_path


def _relocated_artifact_candidates(
    manifest_path: Path,
    artifact: Mapping[str, Any],
) -> list[Path]:
    """Return original and relocation-safe artifact paths for a frozen manifest."""
    candidates: list[Path] = []

    original = Path(str(artifact.get("path", "")))
    if str(original):
        candidates.append(original)

    relative = artifact.get("relative_to_manifest")
    if relative:
        candidates.append(manifest_path.parent / Path(str(relative)))

    # Schema-v1 manifests written before ``relative_to_manifest`` stored only
    # an absolute training-machine path. Comparison artifacts are method-local,
    # so recover them after copying the complete method directory elsewhere.
    original_name = str(artifact.get("path", "")).replace("\\", "/").rsplit("/", 1)[-1]
    if original_name:
        candidates.append(manifest_path.parent.parent / "checkpoints" / original_name)

    unique: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        key = str(resolved)
        if key not in seen:
            seen.add(key)
            unique.append(resolved)
    return unique


def _resolve_frozen_artifact(manifest_path: Path, artifact: Mapping[str, Any]) -> Path:
    """Resolve a frozen artifact after a run directory has moved across machines."""
    expected_hash = str(artifact.get("sha256", ""))
    candidates = _relocated_artifact_candidates(manifest_path, artifact)
    existing = [candidate for candidate in candidates if candidate.is_file()]
    for candidate in existing:
        if sha256_file(candidate) == expected_hash:
            return candidate
    if existing:
        actual = {str(candidate): sha256_file(candidate) for candidate in existing}
        raise ValueError(
            "Frozen comparison artifact hash mismatch; "
            f"expected {expected_hash}, found {actual}."
        )
    raise FileNotFoundError(
        "Frozen comparison artifact does not exist. Tried: "
        + ", ".join(str(candidate) for candidate in candidates)
    )


def load_frozen_comparison_manifest(
    path: str | Path,
    *,
    expected_family: str | None = None,
) -> dict[str, Any]:
    manifest_path = Path(path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Frozen comparison manifest does not exist: {manifest_path}")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if int(payload.get("schema_version", -1)) != FROZEN_COMPARISON_SCHEMA_VERSION:
        raise ValueError(f"Unsupported frozen comparison schema: {manifest_path}")
    if payload.get("status") != "frozen":
        raise ValueError(f"Comparison manifest is not frozen: {manifest_path}")
    if expected_family is not None and payload.get("family") != expected_family:
        raise ValueError(
            f"Expected comparison family {expected_family!r}, got {payload.get('family')!r}."
        )
    for key in ("method", "city", "artifact", "selection", "final_test", "evaluation"):
        if key not in payload:
            raise KeyError(f"Frozen comparison manifest is missing {key!r}: {manifest_path}")
    artifact_path = _resolve_frozen_artifact(manifest_path, payload["artifact"])
    # Keep the on-disk manifest immutable. Callers receive the verified local
    # path so final-test/profile code remains portable after directory transfer.
    payload["artifact"]["path"] = str(artifact_path)
    selection_years = normalized_years(payload["selection"].get("years"), name="selection years")
    test_years = normalized_years(payload["final_test"].get("years"), name="final-test years")
    if set(selection_years) & set(test_years):
        raise ValueError("Frozen validation and final-test years overlap.")
    if payload["selection"].get("split") != "validation" or payload["final_test"].get("split") != "test":
        raise ValueError("Frozen comparison manifest has invalid split roles.")
    if not bool(payload["final_test"].get("single_threshold_only")):
        raise ValueError("Frozen comparison manifest does not enforce a single final-test threshold.")
    if payload["selection"].get("primary_metric") != "generalized_ecotone_clean_score":
        raise ValueError("Comparison final testing requires clean-score validation selection.")
    clean_score_definition = str(payload["evaluation"].get("clean_score_version", ""))
    if clean_score_definition != CLEAN_SCORE_DEFINITION:
        raise ValueError(
            "Frozen comparison clean-score definition %r does not match %r."
            % (clean_score_definition, CLEAN_SCORE_DEFINITION)
        )
    threshold = float(payload["selection"]["threshold"])
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"Frozen threshold must be in [0, 1], got {threshold}.")
    return payload


def apply_frozen_comparison_args(
    args: argparse.Namespace,
    manifest: Mapping[str, Any],
) -> None:
    """Force method, split, threshold, and evaluation settings from a manifest."""
    args.city = str(manifest["city"])
    args.methods = [str(manifest["method"])]
    args.val_years = normalized_years(manifest["selection"]["years"], name="selection years")
    args.test_years = normalized_years(manifest["final_test"]["years"], name="final-test years")
    args.years = list(args.test_years)
    args.boundary_threshold = float(manifest["selection"]["threshold"])
    args.thresholds = None
    for key, value in manifest["evaluation"].items():
        setattr(args, key, value)


def final_test_output_dir(manifest_path: str | Path) -> Path:
    """Place final-test outputs under the method directory owning the manifest."""
    return Path(manifest_path).resolve().parent.parent / "final_test"


def acquire_final_test_lock(manifest_path: str | Path) -> tuple[Path, Path]:
    parent = Path(manifest_path).resolve().parent
    receipt_path = parent / "final_test_receipt.json"
    lock_path = parent / "final_test_running.lock"
    if receipt_path.exists():
        raise FileExistsError(
            f"Final test is already complete according to {receipt_path}; it must not be evaluated again."
        )
    try:
        with lock_path.open("x", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {
                        "status": "running",
                        "started_at": time.strftime("%Y-%m-%d %H:%M:%S%z", time.localtime()),
                    },
                    indent=2,
                )
            )
    except FileExistsError as exc:
        raise RuntimeError(f"A final test is already running, or a stale lock remains: {lock_path}") from exc
    return receipt_path, lock_path


def write_final_test_receipt(
    *,
    receipt_path: str | Path,
    manifest_path: str | Path,
    result_path: str | Path,
    years: Sequence[int],
    threshold: float,
) -> Path:
    receipt = Path(receipt_path)
    result = Path(result_path)
    payload = {
        "status": "complete",
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        "frozen_manifest": str(Path(manifest_path).resolve()),
        "frozen_manifest_sha256": sha256_file(manifest_path),
        "result": str(result.resolve()),
        "result_sha256": sha256_file(result),
        "years": normalized_years(years, name="final-test years"),
        "threshold": float(threshold),
    }
    temporary = receipt.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(receipt)
    return receipt
