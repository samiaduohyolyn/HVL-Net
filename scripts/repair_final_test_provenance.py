"""Repair canonical final-test identity from the frozen training proof.

This migration changes provenance fields only.  It does not recompute metrics,
touch checkpoints, or rerun the final-test split.  Each applied correction is
recorded with before/after hashes under ``final_test/metadata``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any


RESULT_JSONS = (
    Path("final_test/metrics/final_test_result.json"),
    Path("final_test/metrics/final_test_metrics.json"),
)
TABLE_JSONS = (
    Path("final_test/tables/final_metrics_wide.json"),
    Path("final_test/tables/final_metrics_long.json"),
)
TABLE_CSVS = (
    Path("final_test/tables/final_metrics_wide.csv"),
    Path("final_test/tables/final_metrics_long.csv"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Repair final-test seed/variant provenance from frozen training metadata."
    )
    parser.add_argument("--root", default="artifacts/runs/process")
    parser.add_argument("--groups", nargs="+", default=["M0", "M1", "M2", "M3"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write corrections. Without this flag the command performs a dry run.",
    )
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _identity_from_frozen(run_dir: Path) -> tuple[dict[str, Any], Path, str]:
    frozen_path = run_dir / "metrics" / "frozen_final_test.json"
    training_path = run_dir / "metadata" / "training_completion.json"
    frozen = _load_json(frozen_path)
    completion = frozen.get("training_completion")
    if not isinstance(completion, dict) or completion.get("status") != "complete":
        raise ValueError(f"Frozen manifest has no completed training proof: {frozen_path}")
    expected_training_hash = str(completion.get("sha256", ""))
    actual_training_hash = _sha256(training_path)
    if expected_training_hash != actual_training_hash:
        raise ValueError(
            f"Training proof hash mismatch for {training_path}: "
            f"{expected_training_hash} != {actual_training_hash}"
        )
    identity = {
        "family": str(completion.get("family", "")),
        "method": str(completion.get("method", "")),
        "variant": str(completion.get("variant", "")),
        "seed": int(completion["seed"]),
        "city": str(completion.get("city", frozen.get("city", ""))),
    }
    return identity, frozen_path, actual_training_hash


def _repair_result_payload(payload: dict[str, Any], identity: dict[str, Any]) -> bool:
    run = payload.get("run")
    if not isinstance(run, dict):
        raise ValueError("Final-test result has no run identity object.")
    before_metrics = json.dumps(payload.get("metrics"), sort_keys=True, separators=(",", ":"))
    changed = False
    expected = {
        "family": identity["family"],
        "method": identity["method"],
        "ablation_group": identity["variant"],
        "seed": identity["seed"],
        "city": identity["city"],
    }
    for key, value in expected.items():
        if run.get(key) != value:
            run[key] = value
            changed = True
    after_metrics = json.dumps(payload.get("metrics"), sort_keys=True, separators=(",", ":"))
    if before_metrics != after_metrics:
        raise RuntimeError("Metric payload changed during an identity-only provenance repair.")
    return changed


def _repair_table_json(payload: dict[str, Any], identity: dict[str, Any]) -> bool:
    rows = payload.get("rows")
    if not isinstance(rows, list):
        raise ValueError("Canonical table JSON has no rows list.")
    changed = False
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Canonical table contains a non-object row.")
        expected = {
            "family": identity["family"],
            "method": identity["method"],
            "variant": identity["variant"],
            "seed": identity["seed"],
            "city": identity["city"],
        }
        for key, value in expected.items():
            if row.get(key) != value:
                row[key] = value
                changed = True
    return changed


def _repair_table_csv(path: Path, identity: dict[str, Any], *, apply: bool) -> bool:
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    required = {"family", "method", "variant", "seed", "city"}
    if not required.issubset(fieldnames):
        raise ValueError(f"Canonical table CSV lacks identity columns: {path}")
    changed = False
    expected = {
        "family": identity["family"],
        "method": identity["method"],
        "variant": identity["variant"],
        "seed": str(identity["seed"]),
        "city": identity["city"],
    }
    for row in rows:
        for key, value in expected.items():
            if row.get(key) != value:
                row[key] = value
                changed = True
    if changed and apply:
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    return changed


def repair_run(
    run_dir: Path,
    *,
    expected_group: str,
    expected_seed: int,
    apply: bool,
) -> dict[str, Any]:
    identity, frozen_path, training_hash = _identity_from_frozen(run_dir)
    if identity["variant"] != expected_group or identity["seed"] != expected_seed:
        raise ValueError(
            f"Directory identity disagrees with frozen training proof for {run_dir}: {identity}"
        )

    paths = [run_dir / relative for relative in (*RESULT_JSONS, *TABLE_JSONS, *TABLE_CSVS)]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing final-test artifacts for {run_dir}: {missing}")

    before_hashes = {str(path): _sha256(path) for path in paths}
    changed_paths: list[Path] = []
    for relative in RESULT_JSONS:
        path = run_dir / relative
        payload = _load_json(path)
        if _repair_result_payload(payload, identity):
            changed_paths.append(path)
            if apply:
                _write_json(path, payload)
    for relative in TABLE_JSONS:
        path = run_dir / relative
        payload = _load_json(path)
        if _repair_table_json(payload, identity):
            changed_paths.append(path)
            if apply:
                _write_json(path, payload)
    for relative in TABLE_CSVS:
        path = run_dir / relative
        if _repair_table_csv(path, identity, apply=apply):
            changed_paths.append(path)

    report: dict[str, Any] = {
        "run_dir": str(run_dir),
        "identity": identity,
        "changed": bool(changed_paths),
        "changed_paths": [str(path) for path in changed_paths],
        "applied": bool(apply),
    }
    if not apply or not changed_paths:
        return report

    corrected_at = datetime.now().astimezone().isoformat(timespec="seconds")
    after_hashes = {str(path): _sha256(path) for path in paths}
    correction_path = run_dir / "final_test" / "metadata" / "provenance_correction.json"
    correction = {
        "schema_version": "ecoregion.provenance_correction/v1",
        "artifact_type": "final_test_identity_correction",
        "status": "complete",
        "corrected_at": corrected_at,
        "reason": "final_test_parser_default_seed_was_not_rebound_from_frozen_training_identity",
        "source_of_truth": {
            "frozen_manifest": str(frozen_path),
            "training_completion_sha256": training_hash,
            "identity": identity,
        },
        "assurances": {
            "numeric_metrics_changed": False,
            "checkpoint_changed": False,
            "final_test_rerun": False,
        },
        "files": [
            {
                "path": path,
                "old_sha256": before_hashes[path],
                "new_sha256": after_hashes[path],
            }
            for path in before_hashes
            if before_hashes[path] != after_hashes[path]
        ],
    }
    _write_json(correction_path, correction)

    receipt_path = run_dir / "metrics" / "final_test_receipt.json"
    receipt = _load_json(receipt_path)
    legacy_result_path = run_dir / RESULT_JSONS[1]
    receipt["result_json_sha256"] = _sha256(legacy_result_path)
    receipt["provenance_corrected_at"] = corrected_at
    receipt["provenance_correction"] = str(correction_path)
    receipt["provenance_correction_sha256"] = _sha256(correction_path)
    _write_json(receipt_path, receipt)
    report["correction_manifest"] = str(correction_path)
    return report


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    reports = []
    for group in args.groups:
        normalized_group = str(group).strip().upper()
        for seed in args.seeds:
            run_dir = root / normalized_group / f"seed_{int(seed)}"
            reports.append(
                repair_run(
                    run_dir,
                    expected_group=normalized_group,
                    expected_seed=int(seed),
                    apply=bool(args.apply),
                )
            )
    print(json.dumps(reports, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
