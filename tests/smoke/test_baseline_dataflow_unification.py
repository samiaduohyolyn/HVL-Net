"""Regression checks for baseline train/val/test/profile input parity."""

from __future__ import annotations

import argparse
import ast
import inspect
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

import classical_ml_baselines as classical
import semantic_segmentation_baselines as semantic


class _MeanEstimator:
    def predict(self, features: np.ndarray) -> np.ndarray:
        return features.mean(axis=1, dtype=np.float32)


def _synthetic_raw_batch() -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
    generator = torch.Generator().manual_seed(101)
    vegetation = torch.rand(1, 4, 12, 6, 6, generator=generator)
    vegetation[:, :, 8] = 1.0
    vegetation[:, :, 9] = 0.0
    vegetation[:, :, 10] = 0.0
    vegetation[:, :, 11] = 0.0
    aligned = torch.rand(1, 4, 6, 6, 6, generator=generator)
    climate_batch = {
        # Deliberately different geometry and values: this tensor must never
        # enter either model adapter.
        "climate": torch.full((1, 4, 6, 2, 2), -999.0),
        "aligned_climate": aligned,
        "aligned_valid_mask": torch.ones_like(aligned),
    }
    landcover = torch.randint(0, 13, (1, 6, 6), generator=generator)
    return vegetation, climate_batch, landcover


def _called_function_names(module: ModuleType, function_name: str) -> set[str]:
    tree = ast.parse(inspect.getsource(module))
    function = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == function_name
    )
    names: set[str] = set()
    for node in ast.walk(function):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name):
            names.add(node.func.id)
        elif isinstance(node.func, ast.Attribute):
            names.add(node.func.attr)
    return names


def test_classical_adapter_ignores_native_climate_context() -> None:
    vegetation, climate_batch, landcover = _synthetic_raw_batch()
    _vegetation, climate, _landcover, reference = classical._prepare_classical_model_inputs(
        vegetation=vegetation,
        climate_batch=climate_batch,
        landcover=landcover,
    )
    altered = dict(climate_batch)
    altered["climate"] = torch.full_like(climate_batch["climate"], 999.0)
    _vegetation, altered_climate, _landcover, candidate = classical._prepare_classical_model_inputs(
        vegetation=vegetation,
        climate_batch=altered,
        landcover=landcover,
    )
    assert torch.equal(climate, climate_batch["aligned_climate"])
    assert torch.equal(altered_climate, climate_batch["aligned_climate"])
    np.testing.assert_array_equal(candidate, reference)


def test_semantic_adapter_ignores_native_climate_context() -> None:
    vegetation, climate_batch, landcover = _synthetic_raw_batch()
    _vegetation, climate, _landcover, reference = semantic._prepare_semantic_model_inputs(
        "unet_full",
        vegetation=vegetation,
        climate_batch=climate_batch,
        landcover=landcover,
        device=torch.device("cpu"),
    )
    altered = dict(climate_batch)
    altered["climate"] = torch.full_like(climate_batch["climate"], 999.0)
    _vegetation, altered_climate, _landcover, candidate = semantic._prepare_semantic_model_inputs(
        "unet_full",
        vegetation=vegetation,
        climate_batch=altered,
        landcover=landcover,
        device=torch.device("cpu"),
    )
    assert torch.equal(climate, climate_batch["aligned_climate"])
    assert torch.equal(altered_climate, climate_batch["aligned_climate"])
    assert torch.equal(candidate, reference)


@pytest.mark.parametrize(
    "prepare",
    (
        lambda vegetation, climate_batch, landcover: classical._prepare_classical_model_inputs(
            vegetation=vegetation,
            climate_batch=climate_batch,
            landcover=landcover,
        ),
        lambda vegetation, climate_batch, landcover: semantic._prepare_semantic_model_inputs(
            "unet_full",
            vegetation=vegetation,
            climate_batch=climate_batch,
            landcover=landcover,
            device=torch.device("cpu"),
        ),
    ),
)
def test_baseline_adapters_reject_unregistered_climate(prepare) -> None:
    vegetation, climate_batch, landcover = _synthetic_raw_batch()
    climate_batch.pop("aligned_climate")
    with pytest.raises(KeyError, match="aligned_climate"):
        prepare(vegetation, climate_batch, landcover)


def test_semantic_real_profile_obeys_the_same_alignment_contract(monkeypatch) -> None:
    vegetation, climate_batch, landcover = _synthetic_raw_batch()

    class _Loader:
        def __init__(self, batch, dataset) -> None:
            self.batch = batch
            self.dataset = dataset

        def __iter__(self):
            yield self.batch

    vegetation_dataset = SimpleNamespace(grid=object())
    climate_dataset = object()
    monkeypatch.setattr(
        semantic,
        "_build_eval_loaders",
        lambda *_args, **_kwargs: (
            _Loader({"veg": vegetation}, vegetation_dataset),
            _Loader({"landcover": landcover}, object()),
            SimpleNamespace(dataset=climate_dataset),
            [],
            object(),
        ),
    )
    monkeypatch.setattr(
        semantic,
        "_windows_from_batch",
        lambda _batch: [{"row_off": 0, "col_off": 0, "height": 6, "width": 6}],
    )
    monkeypatch.setattr(
        semantic,
        "_climate_batch_for_vegetation_windows",
        lambda **_kwargs: climate_batch,
    )
    args = argparse.Namespace(
        profile_batch_size=1,
        profile_time_steps=None,
        years=[2024],
        val_years=[2024],
        train_patch_size=6,
        temporal_model_input_size=6,
        stride=3,
    )
    prepared_vegetation, climate, _landcover, features, years = semantic._representative_profile_inputs(
        args,
        torch.device("cpu"),
        {},
        "unet_full",
    )
    assert climate.shape[-2:] == prepared_vegetation.shape[-2:]
    assert features.shape[0] == 1
    assert years == [2024]


def test_classical_patch_profiler_accepts_canonical_features() -> None:
    features = np.arange(2 * 4 * 4 * 3, dtype="float32").reshape(2, 4, 4, 3)
    profile = classical._profile_classical_patch(
        _MeanEstimator(),
        features,
        argparse.Namespace(
            profile_warmup=0,
            profile_iterations=2,
            prediction_chunk_size=7,
        ),
    )
    assert profile["timed_iterations"] == 2
    assert profile["latency_ms_mean"] >= 0.0
    assert profile["supported_operator_flops_per_forward"] is None
    assert profile["weights"] == "trained_checkpoint"


def test_classical_full_map_profiler_merges_window_predictions(monkeypatch) -> None:
    """Exercise the optional full-map branch so its merge dependency stays wired."""

    class _Loader:
        def __init__(self, batch, dataset) -> None:
            self.batch = batch
            self.dataset = dataset

        def __iter__(self):
            yield self.batch

    window = {"row_off": 0, "col_off": 0, "height": 2, "width": 2}
    vegetation_dataset = SimpleNamespace(grid=object())
    monkeypatch.setattr(
        classical,
        "_build_eval_loaders",
        lambda **_kwargs: (
            _Loader({"veg": torch.zeros(1, 1, 1, 2, 2)}, vegetation_dataset),
            _Loader({"landcover": torch.zeros(1, 2, 2)}, object()),
            SimpleNamespace(dataset=object()),
            [window],
            SimpleNamespace(height=2, width=2),
        ),
    )
    monkeypatch.setattr(classical, "_windows_from_batch", lambda _batch: [window])
    monkeypatch.setattr(
        classical,
        "_climate_batch_for_vegetation_windows",
        lambda **_kwargs: {},
    )
    monkeypatch.setattr(
        classical,
        "_prepare_classical_model_inputs",
        lambda **_kwargs: (
            torch.empty(0),
            torch.empty(0),
            torch.empty(0),
            np.ones((1, 2, 2, 1), dtype=np.float32),
        ),
    )

    profile = classical._time_full_map_inference(
        estimator=_MeanEstimator(),
        args=argparse.Namespace(
            years=[2024],
            val_years=[2024],
            prediction_chunk_size=4,
            merge_mode="average",
            merge_sigma_scale=0.25,
        ),
        climate_stats={},
    )

    assert profile["full_map_years"] == [2024]
    assert profile["full_map_shape"] == [2, 2]
    assert profile["full_map_windows"] == 1
    assert profile["full_map_end_to_end_inference_seconds"] >= 0.0


def test_all_baseline_dataflows_route_through_canonical_adapters() -> None:
    # Training has its own sampler; validation and frozen testing intentionally
    # share evaluate_*; profile has both patch and optional full-map paths.
    assert "_prepare_classical_model_inputs" in _called_function_names(
        classical, "build_training_samples"
    )
    assert "_prepare_classical_model_inputs" in _called_function_names(
        classical, "evaluate_estimator"
    )
    assert "_build_clean_evaluation_patch" in _called_function_names(
        classical, "evaluate_estimator"
    )
    assert "_normalize_clean_full_map_references" in _called_function_names(
        classical, "evaluate_estimator"
    )
    assert "StreamingMultiMapMerger" in _called_function_names(
        classical, "evaluate_estimator"
    )
    assert "_mask_probability_to_clean_domain" in _called_function_names(
        classical, "evaluate_estimator"
    )
    assert "_ecotone_prior_batch_for_windows" in _called_function_names(
        classical, "evaluate_estimator"
    )
    assert "_build_stratified_ecotone_sampler" in _called_function_names(
        classical, "build_training_samples"
    )
    assert "evaluate_estimator" in _called_function_names(classical, "run")
    assert "evaluate_estimator" in _called_function_names(classical, "run_final_test")
    assert "_prepare_classical_model_inputs" in _called_function_names(
        classical, "_representative_profile_inputs"
    )
    assert "_prepare_classical_model_inputs" in _called_function_names(
        classical, "_time_full_map_inference"
    )
    assert "run_efficiency_profile" in _called_function_names(classical, "main")

    assert "_prepare_semantic_model_inputs" in _called_function_names(
        semantic, "_train_one_method"
    )
    assert "build_loss" in _called_function_names(semantic, "_train_one_method")
    assert "_shared_full_objective_forward" in _called_function_names(
        semantic, "_train_one_method"
    )
    assert "_prepare_semantic_model_inputs" in _called_function_names(
        semantic, "evaluate_model"
    )
    assert "_build_clean_evaluation_patch" in _called_function_names(
        semantic, "evaluate_model"
    )
    assert "_normalize_clean_full_map_references" in _called_function_names(
        semantic, "evaluate_model"
    )
    assert "StreamingMultiMapMerger" in _called_function_names(
        semantic, "evaluate_model"
    )
    assert "_mask_probability_to_clean_domain" in _called_function_names(
        semantic, "evaluate_model"
    )
    assert "_ecotone_prior_batch_for_windows" in _called_function_names(
        semantic, "evaluate_model"
    )
    assert "evaluate_model" in _called_function_names(semantic, "run")
    assert "evaluate_model" in _called_function_names(semantic, "run_final_test")
    assert "_representative_profile_inputs" in _called_function_names(
        semantic, "run_efficiency_profile"
    )
    assert "_prepare_semantic_model_inputs" in _called_function_names(
        semantic, "_representative_profile_inputs"
    )
    assert "_prepare_semantic_model_inputs" in _called_function_names(
        semantic, "_time_full_map_inference"
    )
    assert "run_efficiency_profile" in _called_function_names(semantic, "main")


def test_classical_window_sampler_replays_the_deep_epoch_step_sequence() -> None:
    calls: list[tuple[int, int, int, int]] = []

    class _Sampler:
        def sample_batch(self, *, batch_id, epoch, total_epochs, batch_size):
            calls.append((epoch, batch_id, total_epochs, batch_size))
            window = {
                "row_off": len(calls) - 1,
                "col_off": 0,
                "height": 4,
                "width": 4,
            }
            return [window], {}, {}

    windows = classical._training_windows(
        argparse.Namespace(
            patch_size=4,
            steps_per_epoch=2,
            epochs=2,
            batch_size=1,
        ),
        grid=SimpleNamespace(width=8, height=8),
        rng=np.random.default_rng(17),
        count=4,
        start_index=0,
        stratified_sampler=_Sampler(),
    )

    assert calls == [
        (1, 1, 2, 1),
        (1, 2, 2, 1),
        (2, 1, 2, 1),
        (2, 2, 2, 1),
    ]
    assert [window["row_off"] for window in windows] == [0, 1, 2, 3]
