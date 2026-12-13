"""Regression tests for memory-safe full-map validation."""

from __future__ import annotations

import argparse
import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import semantic_segmentation_baselines as semantic
import train_boundary as boundary_training
from metrics.ecotone_metrics import (
    belt_component_metrics,
    fragmentation_index,
    main_component_ratio,
)
from metrics.spatial_quality_metrics import _run_lengths


def _metric_inputs() -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(2027)
    shape = (1, 1, 12, 15)
    probability = torch.rand(shape, generator=generator)
    vegetation = torch.rand(shape, generator=generator)
    climate = torch.rand(shape, generator=generator)
    coupling = torch.sqrt((vegetation * climate).clamp_min(0.0))
    return {
        "boundary_prob": probability,
        "weak_boundary": (torch.rand(shape, generator=generator) > 0.7).float(),
        "clean_valid_mask": torch.ones(shape, dtype=torch.bool),
        "lc_diagnostic_mask": torch.ones(shape, dtype=torch.bool),
        "ecological_target": vegetation,
        "veg_gradient_target": vegetation,
        "climate_gradient_target": climate,
        "veg_climate_coupling_target": coupling,
        "ecotone_label": torch.rand(shape, generator=generator),
        "ecotone_mask": torch.ones(shape, dtype=torch.bool),
    }


def test_cached_threshold_sweep_matches_naive_full_recomputation() -> None:
    inputs = _metric_inputs()
    thresholds = [0.2, 0.5, 0.8]
    optimized = boundary_training._threshold_sweep_rows(
        **inputs,
        thresholds=thresholds,
        tolerance=1,
        topk_percent=10.0,
        small_component_pixels=4,
        spatial_connectivity=8,
    )

    expected = []
    for threshold in thresholds:
        metrics = boundary_training._metrics_from_merged_maps(
            **inputs,
            threshold=threshold,
            tolerance=1,
            topk_percent=10.0,
            small_component_pixels=4,
            spatial_connectivity=8,
        )
        expected.append(
            {
                "threshold": threshold,
                "predicted_boundary_ratio": boundary_training._boundary_ratio(
                    inputs["boundary_prob"],
                    inputs["clean_valid_mask"],
                    threshold,
                ),
                **metrics,
            }
        )

    assert len(optimized) == len(expected)
    for actual_row, expected_row in zip(optimized, expected):
        assert actual_row.keys() == expected_row.keys()
        for name, expected_value in expected_row.items():
            assert actual_row[name] == pytest.approx(expected_value, rel=0.0, abs=1.0e-7), name


def test_threshold_sweep_runs_continuous_full_map_metrics_once(monkeypatch: pytest.MonkeyPatch) -> None:
    inputs = _metric_inputs()
    full_calls = 0
    dependent_calls = 0
    original_full = boundary_training._metrics_from_merged_maps
    original_dependent = boundary_training._threshold_dependent_metrics_from_merged_maps

    def counted_full(*args, **kwargs):
        nonlocal full_calls
        full_calls += 1
        return original_full(*args, **kwargs)

    def counted_dependent(*args, **kwargs):
        nonlocal dependent_calls
        dependent_calls += 1
        return original_dependent(*args, **kwargs)

    monkeypatch.setattr(boundary_training, "_metrics_from_merged_maps", counted_full)
    monkeypatch.setattr(
        boundary_training,
        "_threshold_dependent_metrics_from_merged_maps",
        counted_dependent,
    )
    boundary_training._threshold_sweep_rows(
        **inputs,
        thresholds=[0.2, 0.5, 0.8],
    )
    assert full_calls == 1
    assert dependent_calls == 2


def test_component_pair_reuses_one_definition() -> None:
    probability = torch.tensor(
        [
            [0.9, 0.9, 0.0, 0.0],
            [0.9, 0.0, 0.0, 0.8],
            [0.0, 0.0, 0.8, 0.8],
        ],
        dtype=torch.float32,
    )
    paired = belt_component_metrics(probability, threshold=0.5, connectivity=4)
    assert paired["main_component_ratio"] == pytest.approx(0.5)
    assert paired["fragmentation_index"] == pytest.approx(2.0 / 6.0)
    assert main_component_ratio(probability, threshold=0.5, connectivity=4) == pytest.approx(
        paired["main_component_ratio"]
    )
    assert fragmentation_index(probability, threshold=0.5, connectivity=4) == pytest.approx(
        paired["fragmentation_index"]
    )


def test_vectorized_run_lengths_preserve_exact_axis_semantics() -> None:
    binary = np.asarray(
        [
            [True, True, False, True],
            [False, True, True, True],
            [True, False, True, True],
        ],
        dtype=bool,
    )
    assert np.array_equal(
        _run_lengths(binary, axis=1),
        np.asarray(
            [
                [2, 2, 0, 1],
                [0, 3, 3, 3],
                [1, 0, 2, 2],
            ],
            dtype=np.float32,
        ),
    )
    assert np.array_equal(
        _run_lengths(binary, axis=0),
        np.asarray(
            [
                [1, 2, 0, 3],
                [0, 2, 2, 3],
                [1, 0, 2, 3],
            ],
            dtype=np.float32,
        ),
    )


def test_epoch_checkpoint_selection_uses_only_preregistered_main_threshold() -> None:
    args = argparse.Namespace(boundary_threshold=0.3)
    assert semantic._checkpoint_selection_thresholds(args) == [0.3]
    source = inspect.getsource(semantic._train_one_method)
    assert "thresholds=_checkpoint_selection_thresholds(full_args)" in source


def test_static_reference_cache_round_trip_is_exact_and_disk_backed(tmp_path: Path) -> None:
    shape = (1, 5, 7)
    references = {
        name: torch.full(shape, float(index), dtype=torch.float32)
        for index, name in enumerate(semantic._FULL_MAP_STATIC_REFERENCE_NAMES, 1)
    }
    signature = "unit-test-signature"
    semantic._write_full_map_reference_cache(
        tmp_path,
        signature=signature,
        references=references,
    )
    loaded = semantic._load_full_map_reference_cache(
        tmp_path,
        signature=signature,
        output_shape=shape[-2:],
    )
    assert loaded is not None
    for name, expected in references.items():
        assert torch.equal(loaded[name], expected)
        assert (tmp_path / f"{name}.npy").is_file()
    semantic._close_full_map_reference_cache(loaded)
    assert loaded == {}
    assert semantic._load_full_map_reference_cache(
        tmp_path,
        signature="different-signature",
        output_shape=shape[-2:],
    ) is None


def test_repeated_model_evaluation_reuses_static_reference_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    grid = SimpleNamespace(height=4, width=4)
    window = {"row_off": 0, "col_off": 0, "height": 4, "width": 4}

    class DummyDataset:
        def __init__(self) -> None:
            self.grid = grid

        def close(self) -> None:
            pass

    class DummyLoader:
        def __init__(self, batches) -> None:
            self._batches = list(batches)
            self.dataset = DummyDataset()

        def __iter__(self):
            return iter(self._batches)

    veg_batch = {"veg": torch.zeros((1, 1, 12, 4, 4), dtype=torch.float32)}
    landcover_batch = {"landcover": torch.zeros((1, 4, 4), dtype=torch.long)}

    def fake_loaders(*_args, **_kwargs):
        return (
            DummyLoader([veg_batch]),
            DummyLoader([landcover_batch]),
            DummyLoader([]),
            [window],
            grid,
        )

    monkeypatch.setattr(semantic, "_build_eval_loaders", fake_loaders)
    monkeypatch.setattr(semantic, "_windows_from_batch", lambda _batch: [window])
    monkeypatch.setattr(
        semantic,
        "_climate_batch_for_vegetation_windows",
        lambda **_kwargs: {"aligned_valid_mask": torch.ones((1, 1, 1, 4, 4), dtype=torch.bool)},
    )
    monkeypatch.setattr(
        semantic,
        "_prepare_semantic_model_inputs",
        lambda *_args, **_kwargs: (
            torch.zeros((1, 1, 12, 4, 4), dtype=torch.float32),
            torch.zeros((1, 1, 5, 4, 4), dtype=torch.float32),
            torch.zeros((1, 4, 4), dtype=torch.long),
            torch.zeros((1, 3, 4, 4), dtype=torch.float32),
        ),
    )
    monkeypatch.setattr(
        semantic,
        "landcover_to_diagnostic_boundary",
        lambda *_args, **_kwargs: (
            torch.zeros((1, 1, 4, 4), dtype=torch.float32),
            torch.ones((1, 1, 4, 4), dtype=torch.bool),
        ),
    )
    monkeypatch.setattr(semantic, "_weak_boundary_kwargs", lambda *_args, **_kwargs: {})
    clean_calls = 0

    def fake_clean_reference(**_kwargs):
        nonlocal clean_calls
        clean_calls += 1
        return {
            "clean_valid_mask": torch.ones((1, 1, 4, 4), dtype=torch.bool),
            "veg_gradient_target": torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4),
            "climate_gradient_target": torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4),
            "veg_climate_coupling_target": torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4),
        }

    monkeypatch.setattr(semantic, "_build_clean_evaluation_patch", fake_clean_reference)
    metric_row = {
        "threshold": 0.3,
        "lc_diagnostic_f1": 0.0,
        "lc_diagnostic_tolerant_f1": 0.0,
        "model_selection_score": 0.25,
    }
    monkeypatch.setattr(
        semantic,
        "_threshold_sweep_rows_from_maps",
        lambda *_args, **_kwargs: [dict(metric_row)],
    )
    monkeypatch.setattr(semantic, "_write_rows", lambda *_args, **_kwargs: (tmp_path / "a.json", tmp_path / "a.csv"))
    monkeypatch.setattr(
        semantic,
        "_write_probability_quality",
        lambda *_args, **_kwargs: (tmp_path / "q.json", tmp_path / "q.csv"),
    )
    monkeypatch.setattr(semantic, "_write_selected_thresholds", lambda *_args, **_kwargs: tmp_path / "selected.json")

    class ConstantModel(torch.nn.Module):
        def forward(self, features: torch.Tensor) -> torch.Tensor:
            return torch.zeros((features.shape[0], 1, *features.shape[-2:]))

    args = argparse.Namespace(
        city="IM",
        root_dir="data",
        years=[2024],
        val_years=[2024],
        patch_size=4,
        stride=4,
        merge_mode="average",
        merge_sigma_scale=0.25,
        climate_patch_size=2,
        progress_interval=1,
        use_ecotone_prior=False,
        boundary_threshold=0.3,
    )
    output_paths = {
        "root": tmp_path,
        "predictions": tmp_path,
    }
    model = ConstantModel()
    for _ in range(2):
        semantic.evaluate_model(
            model,
            "unet_full",
            args,
            climate_stats={},
            device=torch.device("cpu"),
            output_paths=output_paths,
            save_predictions=False,
            thresholds=[0.3],
        )
    assert clean_calls == 1
    assert (tmp_path / "full_map_static_reference_cache" / "manifest.json").is_file()
