"""Aggregate canonical final-test artifacts into paper/plot-ready CSV and JSON tables."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from diagnostics.landcover.evaluation import LEGACY_LC_KEYS
from experiments.artifacts import created_at, write_artifact_manifest, write_table_bundle


CANONICAL_CANDIDATES = (
    Path("metrics/final_test_result.json"),
    Path("final_test/metrics/final_test_result.json"),
)
LEGACY_CANDIDATES = (
    Path("metrics/final_test_metrics.json"),
    Path("final_test/metrics/final_test_metrics.json"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate independent seed runs into clean publication tables."
    )
    parser.add_argument("--inputs", nargs="+", required=True, help="Canonical JSON files or run directories.")
    parser.add_argument("--metrics", nargs="+", default=None, help="Optional metric names to retain.")
    parser.add_argument("--minimum-runs", type=int, default=3)
    parser.add_argument("--output-dir", default="artifacts/reports/publication")
    parser.add_argument("--name", default="publication_results")
    parser.add_argument(
        "--allow-legacy",
        action="store_true",
        help="Allow old final_test_metrics objects/singleton arrays; canonical artifacts are required by default.",
    )
    return parser.parse_args()


def _resolve_result(path_value: str, *, allow_legacy: bool) -> Path:
    path = Path(path_value)
    if path.is_file():
        return path
    if path.is_dir():
        for relative in CANONICAL_CANDIDATES:
            candidate = path / relative
            if candidate.is_file():
                return candidate
        if allow_legacy:
            for relative in LEGACY_CANDIDATES:
                candidate = path / relative
                if candidate.is_file():
                    return candidate
    raise FileNotFoundError(f"No canonical final_test_result.json found under {path}.")


def _resolve_results(path_value: str, *, allow_legacy: bool) -> list[Path]:
    """Resolve one run or recursively discover method/seed final-test artifacts."""
    path = Path(path_value)
    try:
        return [_resolve_result(path_value, allow_legacy=allow_legacy)]
    except FileNotFoundError:
        if not path.is_dir():
            raise
    discovered = sorted(
        candidate
        for candidate in path.rglob("final_test_result.json")
        if candidate.parent.name == "metrics"
    )
    if not discovered and allow_legacy:
        discovered = sorted(
            candidate
            for candidate in path.rglob("final_test_metrics.json")
            if candidate.parent.name == "metrics"
        )
    if not discovered:
        raise FileNotFoundError(
            f"No canonical final_test_result.json found directly or recursively under {path}."
        )
    return discovered


def _finite_numeric(mapping: dict[str, Any]) -> dict[str, float]:
    result: dict[str, float] = {}
    for key, value in mapping.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        number = float(value)
        if math.isfinite(number):
            result[str(key)] = number
    return result


def _contains_lc_metric(name: str) -> bool:
    key = str(name).lower()
    return key in LEGACY_LC_KEYS or key.startswith("lc_diagnostic_") or "landcover" in key


def _protocol_fingerprint(protocol: dict[str, Any]) -> str:
    # The selected checkpoint step is a validation outcome that is expected to
    # vary across random seeds.  It remains available in each run's provenance,
    # but it must not make otherwise identical train/validation/test protocols
    # look incompatible during seed aggregation.
    comparable_protocol = {
        key: value
        for key, value in protocol.items()
        if key != "selected_checkpoint_optimizer_step"
    }
    encoded = json.dumps(
        comparable_protocol,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _load_run(path: Path, *, allow_legacy: bool, legacy_index: int) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        if not allow_legacy or len(payload) != 1 or not isinstance(payload[0], dict):
            raise ValueError(f"Expected canonical object in {path}; got a JSON list.")
        payload = {
            "schema_version": "legacy-singleton-list",
            "artifact_type": "legacy_final_test_result",
            "status": "complete",
            "run": {"method": path.parent.parent.name, "seed": legacy_index},
            "protocol": {},
            "selection": {"threshold": payload[0].get("threshold")},
            "metrics": payload[0],
            "probability_quality": {},
        }
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    canonical = payload.get("artifact_type") == "final_test_result"
    if not canonical and not allow_legacy:
        raise ValueError(f"{path} is not an ecoregion.final_test/v1 artifact.")
    if payload.get("status", "complete") != "complete":
        raise ValueError(f"Run is not complete: {path}")
    run = dict(payload.get("run") or {})
    if not run:
        run = {
            "family": payload.get("family", "legacy"),
            "method": payload.get("method", path.parent.parent.name),
            "variant": payload.get("method", path.parent.parent.name),
            "seed": legacy_index,
            "city": payload.get("city", ""),
        }
    protocol = dict(payload.get("protocol") or {})
    metrics_payload = payload.get("metrics", payload)
    if not isinstance(metrics_payload, dict):
        raise ValueError(f"metrics must be an object in {path}.")
    metrics = _finite_numeric(metrics_payload)
    quality = payload.get("probability_quality")
    if isinstance(quality, dict):
        metrics.update({f"probability_quality.{key}": value for key, value in _finite_numeric(quality).items()})
    forbidden = sorted(name for name in metrics if _contains_lc_metric(name))
    if forbidden:
        raise ValueError(
            f"Primary final-test artifact contains LC diagnostic metrics {forbidden}: {path}. "
            "Move them to diagnostics/landcover before publication aggregation."
        )
    selection = dict(payload.get("selection") or {})
    return {
        "path": str(path.resolve()),
        "schema_version": payload.get("schema_version", "legacy"),
        "created_at": payload.get("created_at", ""),
        "run": run,
        "protocol": protocol,
        "protocol_fingerprint": _protocol_fingerprint(protocol),
        "selection": selection,
        "metrics": metrics,
    }


def _group_key(run: dict[str, Any]) -> tuple[str, str, str, str, str]:
    metadata = run["run"]
    return (
        str(metadata.get("family", "")),
        str(metadata.get("method", "")),
        str(metadata.get("variant", metadata.get("ablation_group", ""))),
        str(metadata.get("track", "main")),
        str(metadata.get("city", "")),
    )


def aggregate(
    input_paths: list[Path],
    requested_metrics: list[str] | None,
    *,
    minimum_runs: int,
    allow_legacy: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    runs = [
        _load_run(path, allow_legacy=allow_legacy, legacy_index=index)
        for index, path in enumerate(input_paths, 1)
    ]
    grouped: dict[tuple[str, str, str, str, str], list[dict[str, Any]]] = {}
    for run in runs:
        grouped.setdefault(_group_key(run), []).append(run)

    summary_rows: list[dict[str, Any]] = []
    wide_rows: list[dict[str, Any]] = []
    for key, group in sorted(grouped.items()):
        if len(group) < max(int(minimum_runs), 1):
            raise ValueError(f"Publication group {key} requires {minimum_runs} runs; got {len(group)}.")
        seeds = [str(item["run"].get("seed", "")) for item in group]
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"Publication group {key} contains duplicate seeds: {seeds}")
        fingerprints = {item["protocol_fingerprint"] for item in group}
        if len(fingerprints) != 1:
            raise ValueError(f"Publication group {key} mixes protocol fingerprints: {sorted(fingerprints)}")
        metric_schemas = {tuple(sorted(item["metrics"])) for item in group}
        if len(metric_schemas) != 1:
            raise ValueError(
                f"Publication group {key} mixes metric schemas; refusing to silently drop missing metrics: "
                f"{sorted(metric_schemas)}"
            )
        common = set(group[0]["metrics"])
        metric_names = sorted(common if requested_metrics is None else requested_metrics)
        missing = {
            metric: [item["path"] for item in group if metric not in item["metrics"]]
            for metric in metric_names
            if any(metric not in item["metrics"] for item in group)
        }
        if missing:
            raise KeyError(f"Requested metrics are missing: {missing}")
        family, method, variant, track, city = key
        wide: dict[str, Any] = {
            "family": family,
            "method": method,
            "variant": variant,
            "track": track,
            "city": city,
            "n": len(group),
            "protocol_fingerprint": next(iter(fingerprints)),
        }
        for metric in metric_names:
            values = [float(item["metrics"][metric]) for item in group]
            mean = statistics.fmean(values)
            sample_std = statistics.stdev(values) if len(values) > 1 else 0.0
            summary_rows.append(
                {
                    "family": family,
                    "method": method,
                    "variant": variant,
                    "track": track,
                    "city": city,
                    "metric_name": metric,
                    "n": len(values),
                    "mean": mean,
                    "sample_std": sample_std,
                    "min": min(values),
                    "max": max(values),
                    "mean_pm_std": f"{mean:.6f} ± {sample_std:.6f}",
                }
            )
            wide[f"{metric}.mean"] = mean
            wide[f"{metric}.sample_std"] = sample_std
        wide_rows.append(wide)
    return runs, summary_rows, wide_rows


def _run_metric_rows(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in runs:
        metadata = item["run"]
        for metric, value in item["metrics"].items():
            rows.append(
                {
                    "source": item["path"],
                    "family": metadata.get("family", ""),
                    "method": metadata.get("method", ""),
                    "variant": metadata.get("variant", metadata.get("ablation_group", "")),
                    "seed": metadata.get("seed", ""),
                    "track": metadata.get("track", "main"),
                    "city": metadata.get("city", ""),
                    "split": "test",
                    "threshold": item["selection"].get("threshold", ""),
                    "metric_name": metric,
                    "metric_value": value,
                }
            )
    return rows


def _training_budget_rows(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten per-run budget records for fairness audits and supplement tables."""
    rows: list[dict[str, Any]] = []
    for item in runs:
        metadata = item["run"]
        budget = item["protocol"].get("training_budget", {})
        if not isinstance(budget, dict):
            budget = {}
        rows.append(
            {
                "source": item["path"],
                "family": metadata.get("family", ""),
                "method": metadata.get("method", ""),
                "variant": metadata.get("variant", metadata.get("ablation_group", "")),
                "seed": metadata.get("seed", ""),
                "track": metadata.get("track", "main"),
                "city": metadata.get("city", ""),
                "protocol_name": item["protocol"].get("name", ""),
                "budget_type": budget.get("budget_type", ""),
                "epochs": budget.get("epochs", ""),
                "steps_per_epoch": budget.get("steps_per_epoch", ""),
                "planned_optimizer_steps": budget.get("planned_optimizer_steps", ""),
                "actual_optimizer_steps": budget.get("actual_optimizer_steps", ""),
                "completed_as_planned": budget.get("completed_as_planned", ""),
                "max_train_samples": budget.get("max_train_samples", ""),
                "budget_claim": budget.get("budget_claim", ""),
            }
        )
    return rows


def main() -> None:
    args = parse_args()
    expanded = [
        path
        for value in args.inputs
        for path in _resolve_results(value, allow_legacy=bool(args.allow_legacy))
    ]
    paths = list(dict.fromkeys(path.resolve() for path in expanded))
    runs, summary, wide = aggregate(
        paths,
        args.metrics,
        minimum_runs=int(args.minimum_runs),
        allow_legacy=bool(args.allow_legacy),
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    final_long_json, final_long_csv = write_table_bundle(
        output_dir=output_dir,
        stem="final_metrics_long",
        rows=_run_metric_rows(runs),
        artifact_type="final_metrics_long",
    )
    summary_json, summary_csv = write_table_bundle(
        output_dir=output_dir,
        stem="seed_summary_long",
        rows=summary,
        artifact_type="seed_summary_long",
    )
    wide_json, wide_csv = write_table_bundle(
        output_dir=output_dir,
        stem="paper_table_wide",
        rows=wide,
        artifact_type="paper_table_wide",
    )
    ablation_rows = [row for row in wide if str(row.get("variant", ""))[:1] in {"L", "M", "P", "O", "S", "N", "D", "R"}]
    comparison_rows = [row for row in wide if row not in ablation_rows]
    comparison_json, comparison_csv = write_table_bundle(
        output_dir=output_dir,
        stem="comparison_runs_wide",
        rows=comparison_rows,
        artifact_type="comparison_runs_wide",
    )
    ablation_json, ablation_csv = write_table_bundle(
        output_dir=output_dir,
        stem="ablation_runs_wide",
        rows=ablation_rows,
        artifact_type="ablation_runs_wide",
    )
    budget_json, budget_csv = write_table_bundle(
        output_dir=output_dir,
        stem="training_budget_audit_wide",
        rows=_training_budget_rows(runs),
        artifact_type="training_budget_audit_wide",
    )
    manifest = write_artifact_manifest(
        output_dir / f"{args.name}.json",
        artifact_type="publication_report_bundle",
        files={
            "final_metrics_long_json": final_long_json,
            "final_metrics_long_csv": final_long_csv,
            "seed_summary_long_json": summary_json,
            "seed_summary_long_csv": summary_csv,
            "paper_table_wide_json": wide_json,
            "paper_table_wide_csv": wide_csv,
            "comparison_runs_wide_json": comparison_json,
            "comparison_runs_wide_csv": comparison_csv,
            "ablation_runs_wide_json": ablation_json,
            "ablation_runs_wide_csv": ablation_csv,
            "training_budget_audit_wide_json": budget_json,
            "training_budget_audit_wide_csv": budget_csv,
        },
        metadata={
            "created_at": created_at(),
            "input_count": len(paths),
            "minimum_runs_per_group": int(args.minimum_runs),
            "lc_diagnostics_included": False,
        },
    )
    print(f"[{created_at()}] Saved publication report bundle: {manifest}")


if __name__ == "__main__":
    main()
