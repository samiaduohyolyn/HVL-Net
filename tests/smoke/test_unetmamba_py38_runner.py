"""Compatibility and dispatch checks for the isolated UNetMamba runner."""

from __future__ import annotations

import argparse
import ast
from pathlib import Path

import pytest

import semantic_segmentation_baselines as shared_runner
import unetmamba_baseline_py38 as unetmamba_runner


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PY38_RUNTIME_FILES = (
    "unetmamba_baseline_py38.py",
    "semantic_segmentation_baselines.py",
    "train_boundary.py",
    "models/official_baselines.py",
    "datasets/ndvi_evi.py",
    "datasets/climate.py",
    "datasets/landcover.py",
    "utils/sliding_window.py",
    "utils/stratified_sampler.py",
)


@pytest.mark.parametrize("relative_path", PY38_RUNTIME_FILES)
def test_unetmamba_runtime_sources_parse_as_python38(relative_path: str) -> None:
    source = (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
    ast.parse(source, filename=relative_path, feature_version=(3, 8))


def test_python38_runtime_guard_is_exact() -> None:
    unetmamba_runner.require_python38((3, 8, 20))
    with pytest.raises(RuntimeError, match="Python 3.8"):
        unetmamba_runner.require_python38((3, 9, 0))


@pytest.mark.parametrize(
    ("mode", "target_name"),
    (
        ("train-validate", "run"),
        ("profile", "run_efficiency_profile"),
    ),
)
def test_unetmamba_runner_dispatches_all_registered_flows(
    mode: str,
    target_name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = []
    monkeypatch.setattr(shared_runner, target_name, lambda args: called.append(args.mode))
    args = argparse.Namespace(methods=["unetmamba_full"], mode=mode)
    unetmamba_runner.dispatch(args)
    assert called == [mode]


def test_unetmamba_runner_dispatches_only_its_frozen_final_test(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        shared_runner,
        "load_frozen_comparison_manifest",
        lambda *_args, **_kwargs: {"method": "unetmamba_full"},
    )
    called = []
    monkeypatch.setattr(
        shared_runner,
        "run_final_test",
        lambda args: called.append(args.mode),
    )
    args = argparse.Namespace(
        methods=list(shared_runner.MAIN_TABLE_METHODS),
        mode="final-test",
        frozen_evaluation="frozen.json",
    )
    unetmamba_runner.dispatch(args)
    assert called == ["final-test"]


def test_unetmamba_runner_rejects_another_method_manifest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        shared_runner,
        "load_frozen_comparison_manifest",
        lambda *_args, **_kwargs: {"method": "unet_full"},
    )
    args = argparse.Namespace(
        methods=list(shared_runner.MAIN_TABLE_METHODS),
        mode="final-test",
        frozen_evaluation="frozen.json",
    )
    with pytest.raises(ValueError, match="UNetMamba frozen manifest"):
        unetmamba_runner.dispatch(args)


def test_unetmamba_runner_rejects_mixed_methods() -> None:
    args = argparse.Namespace(
        methods=["unetmamba_full", "unet_full"],
        mode="train-validate",
    )
    with pytest.raises(ValueError, match="exactly"):
        unetmamba_runner.dispatch(args)


def test_python38_runtime_imports_avoid_evaluated_pep585_generics() -> None:
    forbidden = (
        "Dataset[dict[",
        "WindowDict = dict[",
        "argparse.BooleanOptionalAction",
    )
    for relative_path in PY38_RUNTIME_FILES:
        source = (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
        assert not any(token in source for token in forbidden), relative_path
