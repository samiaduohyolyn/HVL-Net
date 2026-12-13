"""Contracts for formal paper protocols and publication result artifacts."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from diagnostics.landcover.evaluation import publication_metric_row
from experiments.artifacts import write_final_test_artifact
from experiments.protocol import PAPER_PROTOCOL, validate_deep_training_budget
from scripts.aggregate_seed_metrics import _resolve_results, _training_budget_rows, aggregate


def test_paper_protocol_requires_exact_shared_optimizer_update_budget() -> None:
    validate_deep_training_budget(
        epochs=16,
        steps_per_epoch=500,
        protocol_name="paper",
        context="unit-test",
    )
    assert PAPER_PROTOCOL.optimizer_steps == 8_000

    with pytest.raises(ValueError, match=r"requires epochs=16 and steps_per_epoch=500"):
        validate_deep_training_budget(
            epochs=15,
            steps_per_epoch=500,
            protocol_name="paper",
            context="unit-test",
        )
    with pytest.raises(ValueError, match=r"requires epochs=16 and steps_per_epoch=500"):
        validate_deep_training_budget(
            epochs=16,
            steps_per_epoch=499,
            protocol_name="paper",
            context="unit-test",
        )

    # Debug/custom runs remain available without weakening the formal protocol.
    validate_deep_training_budget(
        epochs=1,
        steps_per_epoch=None,
        protocol_name="custom",
        context="unit-test",
    )


def _output_paths(root: Path) -> dict[str, Path]:
    paths = {
        "metrics": root / "metrics",
        "tables": root / "tables",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def _write_result(
    root: Path,
    *,
    seed: int,
    protocol: dict[str, object] | None = None,
    metrics: dict[str, float] | None = None,
) -> Path:
    return write_final_test_artifact(
        output_paths=_output_paths(root),
        run={
            "run_id": f"unet-seed-{seed}",
            "family": "deep_baseline",
            "method": "unet",
            "variant": "full",
            "seed": seed,
            "city": "IM",
        },
        protocol=protocol
        or {
            "name": "generalized_ecotone_paper",
            "epochs": 16,
            "steps_per_epoch": 500,
            "train_years": [2018, 2019, 2020, 2021, 2022, 2023],
            "validation_years": [2024],
            "final_test_years": [2025],
        },
        selection={"threshold": 0.42, "selected_on": "validation_2024"},
        metrics=metrics
        or {
            "generalized_ecotone_clean_score": 0.61,
            "predicted_boundary_ratio": 0.07,
        },
        probability_quality={"brier": 0.12},
        artifacts={"prediction_tif": "prediction.tif"},
    )


def test_canonical_final_test_result_and_plot_tables_are_written(tmp_path: Path) -> None:
    result_path = _write_result(tmp_path / "run", seed=17)

    payload = json.loads(result_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "ecoregion.final_test/v1"
    assert payload["artifact_type"] == "final_test_result"
    assert payload["status"] == "complete"
    assert payload["created_at"]
    assert payload["run"]["seed"] == 17
    assert payload["selection"]["threshold"] == pytest.approx(0.42)
    assert payload["metrics"]["generalized_ecotone_clean_score"] == pytest.approx(0.61)

    table_dir = tmp_path / "run" / "tables"
    wide_json = json.loads((table_dir / "final_metrics_wide.json").read_text(encoding="utf-8"))
    long_json = json.loads((table_dir / "final_metrics_long.json").read_text(encoding="utf-8"))
    assert wide_json["artifact_type"] == "final_metrics_wide"
    assert wide_json["created_at"]
    assert wide_json["rows"][0]["family"] == "deep_baseline"
    assert wide_json["rows"][0]["probability_quality.brier"] == pytest.approx(0.12)
    assert {
        row["metric_name"] for row in long_json["rows"]
    } >= {
        "generalized_ecotone_clean_score",
        "predicted_boundary_ratio",
        "probability_quality.brier",
    }
    with (table_dir / "final_metrics_wide.csv").open(newline="", encoding="utf-8") as handle:
        csv_row = next(csv.DictReader(handle))
    assert csv_row["split"] == "test"
    assert csv_row["seed"] == "17"


def test_publication_metric_row_strips_all_lc_diagnostic_forms() -> None:
    clean = publication_metric_row(
        {
            "threshold": 0.4,
            "generalized_ecotone_clean_score": 0.7,
            "f1": 0.9,
            "tolerant_f1": 0.95,
            "lc_diagnostic_f1": 0.91,
            "lc_diagnostic_tolerant_f1": 0.96,
            "landcover_transition_diagnostic_overlap": 0.8,
            "ecotone_soft_iou": 0.75,
            "predicted_belt_ratio": 0.06,
        }
    )
    assert clean == {
        "threshold": 0.4,
        "generalized_ecotone_clean_score": 0.7,
    }


@pytest.mark.parametrize(
    "forbidden_metric",
    ("f1", "lc_diagnostic_f1", "landcover_transition_diagnostic_overlap"),
)
def test_canonical_writer_rejects_lc_metrics(
    tmp_path: Path,
    forbidden_metric: str,
) -> None:
    with pytest.raises(ValueError, match="Canonical final-test metrics must be publication-clean"):
        _write_result(
            tmp_path / forbidden_metric,
            seed=17,
            metrics={
                "generalized_ecotone_clean_score": 0.6,
                forbidden_metric: 0.9,
            },
        )


def test_canonical_writer_rejects_lc_probability_quality(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="probability_quality.lc_diagnostic_f1"):
        write_final_test_artifact(
            output_paths=_output_paths(tmp_path / "quality-leak"),
            run={"family": "proposed", "method": "model", "seed": 17},
            protocol={"name": "paper"},
            selection={"threshold": 0.4},
            metrics={"generalized_ecotone_clean_score": 0.6},
            probability_quality={"lc_diagnostic_f1": 0.9},
        )


def test_publication_aggregation_rejects_duplicate_seeds(tmp_path: Path) -> None:
    results = [
        _write_result(tmp_path / f"run-{index}", seed=seed)
        for index, seed in enumerate((17, 17, 43), start=1)
    ]
    with pytest.raises(ValueError, match="contains duplicate seeds"):
        aggregate(results, None, minimum_runs=3, allow_legacy=False)


def test_publication_input_root_recursively_discovers_final_results(tmp_path: Path) -> None:
    expected = {
        _write_result(tmp_path / "comparisons" / "unet" / f"seed-{seed}" / "final_test", seed=seed).resolve()
        for seed in (17, 29, 43)
    }
    discovered = set(
        _resolve_results(str(tmp_path / "comparisons"), allow_legacy=False)
    )
    assert discovered == expected


def test_publication_aggregation_rejects_mixed_protocols(tmp_path: Path) -> None:
    default_protocol = {
        "name": "generalized_ecotone_paper",
        "epochs": 16,
        "steps_per_epoch": 500,
    }
    results = [
        _write_result(tmp_path / "seed-17", seed=17, protocol=default_protocol),
        _write_result(tmp_path / "seed-29", seed=29, protocol=default_protocol),
        _write_result(
            tmp_path / "seed-43",
            seed=43,
            protocol={**default_protocol, "steps_per_epoch": 499},
        ),
    ]
    with pytest.raises(ValueError, match="mixes protocol fingerprints"):
        aggregate(results, None, minimum_runs=3, allow_legacy=False)


def test_publication_aggregation_allows_seed_specific_selected_checkpoint_steps(
    tmp_path: Path,
) -> None:
    results = [
        _write_result(
            tmp_path / f"seed-{seed}",
            seed=seed,
            protocol={
                "name": "generalized_ecotone_paper",
                "epochs": 16,
                "steps_per_epoch": 500,
                "selected_checkpoint_optimizer_step": selected_step,
            },
        )
        for seed, selected_step in ((17, 6000), (29, 4500), (43, 8000))
    ]

    runs, summary, wide = aggregate(
        results,
        ["generalized_ecotone_clean_score"],
        minimum_runs=3,
        allow_legacy=False,
    )

    assert len(runs) == 3
    assert len(summary) == 1
    assert len(wide) == 1


def test_publication_aggregation_returns_long_and_wide_seed_statistics(tmp_path: Path) -> None:
    values = {17: 0.50, 29: 0.60, 43: 0.70}
    results = [
        _write_result(
            tmp_path / f"seed-{seed}",
            seed=seed,
            metrics={"generalized_ecotone_clean_score": value},
        )
        for seed, value in values.items()
    ]
    runs, summary, wide = aggregate(
        results,
        ["generalized_ecotone_clean_score"],
        minimum_runs=3,
        allow_legacy=False,
    )
    assert len(runs) == 3
    assert len(summary) == 1
    assert summary[0]["n"] == 3
    assert summary[0]["mean"] == pytest.approx(0.60)
    assert summary[0]["sample_std"] == pytest.approx(0.10)
    assert len(wide) == 1
    assert wide[0]["generalized_ecotone_clean_score.mean"] == pytest.approx(0.60)
    assert wide[0]["generalized_ecotone_clean_score.sample_std"] == pytest.approx(0.10)

    runs[0]["protocol"]["training_budget"] = {
        "budget_type": "optimizer_updates",
        "epochs": 16,
        "steps_per_epoch": 500,
        "planned_optimizer_steps": 8000,
        "actual_optimizer_steps": 8000,
        "completed_as_planned": True,
    }
    budget_row = _training_budget_rows(runs)[0]
    assert budget_row["planned_optimizer_steps"] == 8000
    assert budget_row["actual_optimizer_steps"] == 8000
    assert budget_row["completed_as_planned"] is True
