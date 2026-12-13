import ast
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from scripts.run_direct_evidence_baselines import paired_enrichment
from utils import direct_evidence as de


def test_fusion_uses_only_available_weight_and_preserves_missingness():
    vegetation = np.array([[0.8, np.nan, np.nan, 0.0]], dtype="float32")
    climate = np.array([[0.2, 0.6, np.nan, 0.0]], dtype="float32")
    qv = np.array([[0.5, 1.0, 0.2, 1.0]], dtype="float32")
    qc = np.array([[1.0, 1.0, 0.5, 1.0]], dtype="float32")
    kwargs = (vegetation, climate), (qv, qc), (0.35, 0.35)
    expected = np.array([[0.4, 0.6, np.nan, 0.0]])
    np.testing.assert_allclose(de.fuse_evidence(*kwargs), expected)
    np.testing.assert_array_equal(de.fuse_evidence(*kwargs), de.fuse_evidence(*kwargs))
    with pytest.raises(ValueError, match=r"\[0,1\]"):
        de.fuse_evidence((vegetation + 1,), (qv,), (1,))


def test_lag_quality_inverts_canonical_conflict_weighted_reliability():
    qv = np.array([0.3, 0.8, 0.5], dtype="float32")
    qc = np.array([0.9, 1.0, 0.9], dtype="float32")
    qlag = np.array([0.1, 0.7, 0.0], dtype="float32")
    weights = 0.35, 0.35, 0.30
    conflict = np.array([0.1, 0.8, 0.2], dtype="float32")
    coverage = weights[0] * qv + weights[1] * qc + weights[2] * de.coupling_quality(qv, qc, qlag)
    reliability = coverage * np.exp(-2.0 * conflict)
    np.testing.assert_allclose(de.recover_lag_quality(reliability, conflict, qv, qc, weights, 2), qlag, atol=1e-6)


def test_geotiff_roundtrip_preserves_scale_and_rejects_grid_shift(tmp_path):
    values = np.array([[0.0, 0.42, 1.0], [0.1, np.nan, 0.99]], dtype="float32")
    profile = dict(height=2, width=3, crs=rasterio.crs.CRS.from_epsg(4326),
                   transform=from_origin(100, 50, 0.01, 0.01))
    path = tmp_path / "response.tif"
    de.write_response(path, values, profile)
    np.testing.assert_array_equal(de.read_layer(path, profile), values)
    with pytest.raises(ValueError, match="Grid mismatch"):
        de.read_layer(path, {**profile, "transform": from_origin(100.01, 50, 0.01, 0.01)})


def test_annual_climate_uses_training_standardization(monkeypatch):
    stack = np.ones((12, 6, 4, 4), dtype="float32")
    profile = dict(crs="EPSG:4326", transform=from_origin(100, 50, 0.01, 0.01))
    valid = np.ones((4, 4), dtype=bool)
    annual_stats = {"ppt": {"mean": 9999, "std": 100}}
    training_stats = {"ppt": {"mean": 42, "std": 5}}

    def annual_stack(city, years):
        assert years == (2025,)
        return stack, [f"2025_{month:02}" for month in range(1, 13)], annual_stats, valid, profile

    def transform(data, stats, mask, **kwargs):
        assert data is stack
        assert stats is training_stats
        return np.ones(valid.shape, dtype="float32"), {}

    monkeypatch.setattr(de.l4, "_native_climate_stack", annual_stack)
    monkeypatch.setattr(de, "hydrothermal_transition_target_np", transform)
    monkeypatch.setattr(de.l4, "_resample_to_reference_mask_aware",
                        lambda values, *args, **kwargs: (values, values, valid))
    training = (np.ones((72, 6, 4, 4)), list(range(72)), training_stats, valid, profile)
    evidence, quality, _ = de._annual_climate("IM", 2025, profile, training, (2, 98))
    np.testing.assert_array_equal(evidence, 0)
    np.testing.assert_array_equal(quality, 1)


def test_generation_has_no_evaluation_target_dependencies():
    tree = ast.parse(Path(de.__file__).read_text(encoding="utf-8"))
    imported = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert all(not name.startswith(("metrics", "train_boundary", "scripts")) for name in imported)
    forbidden = {"_build_clean_metric_targets", "ecological_gradient_target",
                 "physics_gradient_target", "lagged_response_transition_torch"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            assert node.id not in forbidden
        if isinstance(node, ast.Attribute):
            assert node.attr not in forbidden


def test_paired_spatial_draws_are_deterministic_and_common():
    valid = np.ones((4, 4), dtype=bool)
    target = np.arange(1, 17).reshape((4, 4))
    high = np.ones_like(valid)
    high[:, :1] = False
    args = (target, valid, {"a": high, "b": high.copy()}, from_origin(0, 4000, 1000, 1000), 2, 100, 123)
    draws = paired_enrichment(*args)
    np.testing.assert_array_equal(draws["a"], draws["b"])
    np.testing.assert_array_equal(draws["a"], paired_enrichment(*args)["a"])
