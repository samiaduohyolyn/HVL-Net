"""Smoke checks for the pre-indexed ecotone stratified sampler."""

from __future__ import annotations

import numpy as np
import pytest

from utils.stratified_sampler import StratifiedEcotoneSampler
from utils import stratified_sampler as sampler_module


def _synthetic_priors(size: int = 96) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, size, dtype="float32"),
        np.linspace(0.0, 1.0, size, dtype="float32"),
        indexing="ij",
    )
    label = ((yy + xx) * 0.5).astype("float32")
    mask = np.ones((size, size), dtype="float32")
    lc_transition = np.zeros((size, size), dtype="float32")
    lc_transition[20:72, 10:30] = 1.0
    return label, mask, lc_transition


def test_stratified_sampler_uses_fixed_continuous_prior_cycle_even_with_lc_diagnostic() -> None:
    label, mask, lc_transition = _synthetic_priors()
    sampler = StratifiedEcotoneSampler.from_arrays(
        label=label,
        mask=mask,
        lc_transition=lc_transition,
        patch_size=16,
        index_stride=8,
        min_valid_ratio=0.5,
        high_threshold=0.7,
        tile_rows=4,
        tile_cols=4,
        rng_seed=3,
    )

    windows, prior_batch, diagnostics = sampler.sample_batch(
        batch_id=2,
        epoch=1,
        total_epochs=8,
        batch_size=4,
    )
    assert len(windows) == 4
    assert prior_batch["ecotone_label"].shape == (4, 1, 16, 16)
    assert diagnostics["sampler_bucket_core_count"] == 1.0
    assert diagnostics["sampler_bucket_soft_count"] == 1.0
    assert diagnostics["sampler_bucket_bg_count"] == 1.0
    assert diagnostics["sampler_bucket_uniform_count"] == 1.0
    assert diagnostics["sampler_bucket_lc_count"] == 0.0
    assert diagnostics["sampler_tile_unique_count"] >= 2.0

    _windows, _prior_batch, cycle_diagnostics = sampler.sample_batch(
        batch_id=1,
        epoch=8,
        total_epochs=8,
        batch_size=20,
    )
    assert cycle_diagnostics["sampler_requested_core_count"] == 6.0
    assert cycle_diagnostics["sampler_requested_soft_count"] == 6.0
    assert cycle_diagnostics["sampler_requested_bg_count"] == 5.0
    assert cycle_diagnostics["sampler_requested_uniform_count"] == 3.0
    assert cycle_diagnostics["sampler_requested_lc_count"] == 0.0
    assert cycle_diagnostics["sampler_fallback_count"] == 0.0


def test_lc_free_sampler_uses_fixed_four_strata_without_lc_fallback() -> None:
    label, mask, _lc_transition = _synthetic_priors()
    sampler = StratifiedEcotoneSampler.from_arrays(
        label=label,
        mask=mask,
        lc_transition=None,
        patch_size=16,
        index_stride=8,
        min_valid_ratio=0.5,
        high_threshold=0.7,
        tile_rows=4,
        tile_cols=4,
        rng_seed=3,
    )

    _windows, prior_batch, diagnostics = sampler.sample_batch(
        batch_id=2,
        epoch=1,
        total_epochs=8,
        batch_size=4,
    )
    assert set(prior_batch) == {"ecotone_label", "ecotone_mask"}
    assert diagnostics["sampler_requested_core_count"] == 1.0
    assert diagnostics["sampler_requested_soft_count"] == 1.0
    assert diagnostics["sampler_requested_bg_count"] == 1.0
    assert diagnostics["sampler_requested_uniform_count"] == 1.0
    assert diagnostics["sampler_requested_lc_count"] == 0.0
    assert diagnostics["sampler_fallback_count"] == 0.0

    requested = []
    for batch_id in range(1, 21):
        _windows, _prior, row = sampler.sample_batch(
            batch_id=batch_id,
            epoch=1,
            total_epochs=8,
            batch_size=1,
        )
        requested.append(
            (
                row["sampler_requested_core_count"],
                row["sampler_requested_soft_count"],
                row["sampler_requested_bg_count"],
                row["sampler_requested_uniform_count"],
            )
        )
    assert sum(row[0] for row in requested) == 6.0
    assert sum(row[1] for row in requested) == 6.0
    assert sum(row[2] for row in requested) == 5.0
    assert sum(row[3] for row in requested) == 3.0


def test_stratified_sampler_applies_s1_filter_to_foreground_buckets() -> None:
    label, mask, _lc_transition = _synthetic_priors()
    sampler = StratifiedEcotoneSampler.from_arrays(
        label=label,
        mask=mask,
        patch_size=16,
        index_stride=8,
        min_valid_ratio=0.5,
        high_threshold=0.7,
        rng_seed=11,
    )
    sampler.configure_ecotone_candidate_filter(
        min_label_mean=0.30,
        max_label_mean=0.80,
        min_high_ratio=0.01,
        max_high_ratio=0.60,
    )
    buckets = sampler._bucket_indices(sampler.curriculum_thresholds(epoch=8, total_epochs=8))
    foreground = np.concatenate((buckets["ecotone_core"], buckets["ecotone_soft"]))
    assert foreground.size > 0
    assert np.all(sampler.candidates["label_mean"][foreground] >= 0.30)
    assert np.all(sampler.candidates["label_mean"][foreground] <= 0.80)
    assert np.all(sampler.candidates["high_ratio"][foreground] >= 0.01)
    # Background is intentionally retained as the negative fourth stratum.
    assert buckets["low_prior_background"].size > 0
    # Exploration covers the complete valid domain and is not another positive
    # foreground bucket.
    assert buckets["uniform_valid"].size == sampler.candidate_count
    assert np.any(sampler.candidates["label_mean"][buckets["uniform_valid"]] < 0.30)


def test_stratified_sampler_reports_observed_ranges_for_empty_filter() -> None:
    label, mask, _lc_transition = _synthetic_priors()
    sampler = StratifiedEcotoneSampler.from_arrays(
        label=label,
        mask=mask,
        patch_size=16,
        index_stride=8,
        min_valid_ratio=0.5,
        high_threshold=0.99,
        rng_seed=11,
    )

    with pytest.raises(ValueError) as exc_info:
        sampler.configure_ecotone_candidate_filter(
            min_label_mean=0.30,
            max_label_mean=0.80,
            min_high_ratio=0.50,
            max_high_ratio=0.60,
        )

    message = str(exc_info.value)
    assert "observed_label_mean_range=" in message
    assert "observed_high_ratio_range=" in message
    assert "label_bounds_count=" in message
    assert "high_bounds_count=0/" in message


def test_reliability_aware_sampler_returns_reliability_and_filters_strata() -> None:
    label, mask, _lc_transition = _synthetic_priors()
    reliability = np.full_like(label, 0.2)
    reliability[:, 48:] = 0.9
    sampler = StratifiedEcotoneSampler.from_arrays(
        label=label,
        mask=mask,
        reliability=reliability,
        reliability_aware=True,
        patch_size=16,
        index_stride=8,
        min_valid_ratio=0.5,
        high_threshold=0.7,
        tile_rows=4,
        tile_cols=4,
        rng_seed=5,
    )

    _windows, prior_batch, diagnostics = sampler.sample_batch(
        batch_id=2,
        epoch=1,
        total_epochs=8,
        batch_size=4,
    )
    assert "ecotone_reliability" in prior_batch
    assert prior_batch["ecotone_reliability"].shape == (4, 1, 16, 16)
    assert sampler.summary()["reliability_aware"] is True
    assert diagnostics["sampler_reliability_mean"] > 0.0


def test_disk_sampler_recovers_observation_mask_from_reliability(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    size = 32
    label = np.linspace(0.0, 1.0, num=size * size, dtype="float32").reshape(size, size)
    legacy_mask = np.zeros_like(label)
    reliability = np.ones_like(label)
    reliability[0, 0] = 0.0
    paths = {
        "ecotone_label": tmp_path / "label.tif",
        "ecotone_mask": tmp_path / "mask.tif",
        "ecotone_reliability": tmp_path / "reliability.tif",
    }
    for path in paths.values():
        path.touch()
    raster_by_name = {
        "label.tif": label,
        "mask.tif": legacy_mask,
        "reliability.tif": reliability,
    }
    monkeypatch.setattr(
        sampler_module,
        "_read_raster",
        lambda path, _shape: raster_by_name[path.name].copy(),
    )

    sampler = StratifiedEcotoneSampler.build_or_load(
        prior_paths=paths,
        grid=type("Grid", (), {"height": size, "width": size})(),
        patch_size=8,
        index_stride=4,
        min_valid_ratio=0.5,
        high_threshold=0.3,
        cache_dir=tmp_path / "cache",
        rebuild=True,
    )
    assert sampler.mask[0, 0] == 0.0
    assert np.all(sampler.mask[reliability > 0.0] == 1.0)
    assert sampler.meta["index_schema_version"] == 5


def test_spatial_balance_tracks_tiles_across_batch_size_one_epoch() -> None:
    label, mask, _lc_transition = _synthetic_priors()
    sampler = StratifiedEcotoneSampler.from_arrays(
        label=label,
        mask=mask,
        patch_size=16,
        index_stride=8,
        min_valid_ratio=0.5,
        high_threshold=0.7,
        tile_rows=4,
        tile_cols=4,
        rng_seed=13,
        spatially_balanced=True,
    )

    rows = []
    for batch_id in range(1, 17):
        _windows, _prior, diagnostics = sampler.sample_batch(
            batch_id=batch_id,
            epoch=1,
            total_epochs=8,
            batch_size=1,
        )
        rows.append(diagnostics)

    assert rows[-1]["sampler_tile_unique_count"] >= 8.0
    assert rows[-1]["sampler_tile_entropy"] > 0.8
    assert rows[-1]["sampler_fallback_count"] == 0.0


def test_foreground_thresholds_are_recalibrated_inside_candidate_filter() -> None:
    label, mask, _lc_transition = _synthetic_priors()
    sampler = StratifiedEcotoneSampler.from_arrays(
        label=label,
        mask=mask,
        patch_size=16,
        index_stride=8,
        min_valid_ratio=0.5,
        high_threshold=0.7,
        rng_seed=17,
    )
    sampler.configure_ecotone_candidate_filter(
        min_label_mean=0.30,
        max_label_mean=0.45,
        min_high_ratio=0.0,
        max_high_ratio=0.20,
    )
    thresholds = sampler.curriculum_thresholds(epoch=8, total_epochs=8)
    buckets = sampler._bucket_indices(thresholds)

    assert thresholds["core_low"] <= float(
        sampler.candidates["evidence_score"][buckets["ecotone_core"]].max()
    )
    assert buckets["ecotone_core"].size > 0
    assert buckets["ecotone_soft"].size > 0
