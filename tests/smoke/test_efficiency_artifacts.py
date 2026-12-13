from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from experiments.artifacts import export_jsonl_table
from experiments.efficiency import profile_torch_model, write_efficiency_artifact


def _paths(root: Path) -> dict[str, Path]:
    paths = {
        "root": root,
        "metrics": root / "metrics",
        "tables": root / "tables",
        "efficiency": root / "efficiency",
        "metadata": root / "metadata",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def test_cpu_efficiency_profile_and_plot_tables(tmp_path: Path) -> None:
    device = torch.device("cpu")
    model = nn.Conv2d(3, 1, kernel_size=3, padding=1).to(device)
    inputs = torch.ones(1, 3, 8, 8, device=device)

    profile = profile_torch_model(
        model=model,
        forward_once=lambda: model(inputs),
        device=device,
        warmup=0,
        iterations=1,
        input_metadata={"model_input_shape": list(inputs.shape)},
        training_loss=lambda logits: logits.square().mean(),
    )
    assert profile["parameter_count"] == 28
    assert profile["trainable_parameter_count"] == 28
    assert (
        profile["supported_operator_flops_per_forward"] is None
        or profile["supported_operator_flops_per_forward"] > 0
    )
    assert profile["inference_peak_cuda_allocated_bytes"] is None

    artifact = write_efficiency_artifact(
        output_paths=_paths(tmp_path / "run"),
        run={
            "family": "deep_baseline",
            "method": "tiny_conv",
            "variant": "main",
            "seed": 17,
            "city": "IM",
        },
        protocol={
            "name": "paper",
            "training_budget": {
                "epochs": 16,
                "steps_per_epoch": 500,
                "planned_optimizer_steps": 8000,
            },
        },
        profile=profile,
    )
    payload = json.loads(artifact.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "ecoregion.efficiency/v1"
    assert payload["created_at"]
    assert payload["run"]["run_id"]
    wide = json.loads(artifact.with_name("efficiency_wide.json").read_text(encoding="utf-8"))["rows"]
    long = json.loads(artifact.with_name("efficiency_long.json").read_text(encoding="utf-8"))["rows"]
    assert wide[0]["method"] == "tiny_conv"
    assert wide[0]["input.model_input_shape"] == "[1,3,8,8]"
    assert any(row["metric_name"] == "parameter_count" for row in long)


def test_jsonl_export_adds_table_metadata(tmp_path: Path) -> None:
    source = tmp_path / "train.jsonl"
    source.write_text(
        '{"created_at":"2026-07-14T10:00:00+08:00","step":1,"loss":0.5}\n',
        encoding="utf-8",
    )
    result = export_jsonl_table(
        source=source,
        output_dir=tmp_path / "tables",
        stem="training_curve",
        artifact_type="training_curve",
    )
    assert result is not None
    json_path, csv_path = result
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["artifact_type"] == "training_curve"
    assert payload["created_at"]
    assert csv_path.read_text(encoding="utf-8").splitlines()[0].startswith("schema_version,")
