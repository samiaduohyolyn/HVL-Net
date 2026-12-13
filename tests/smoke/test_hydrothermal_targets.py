"""Regression tests for shared hydrothermal and lagged-response targets."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch
from affine import Affine

from train_boundary import _align_climate_to_vegetation_window
from utils.hydrothermal import (
    CLIMATE_FEATURE_ORDER,
    _geometric_mean_reliability_np,
    _geometric_mean_reliability_torch,
    hydrothermal_transition_target_np,
    hydrothermal_transition_target_torch,
    lagged_response_transition_np,
    lagged_response_transition_torch,
)


def test_numpy_and_torch_hydrothermal_targets_share_the_same_process_definition() -> None:
    rng = np.random.default_rng(17)
    climate = rng.normal(size=(24, 6, 18, 20)).astype("float32")
    row_gradient = np.linspace(-1.0, 1.0, 18, dtype="float32")[None, :, None]
    climate[:, 0] += row_gradient
    climate[:, 4] += 0.5 * row_gradient
    climate[:, 3] -= row_gradient
    climate[:, 5] -= 0.5 * row_gradient
    stats = {name: {"mean": 0.0, "std": 1.0} for name in CLIMATE_FEATURE_ORDER}
    valid = np.ones((18, 20), dtype=bool)
    numpy_target, _ = hydrothermal_transition_target_np(climate, stats, valid)
    torch_target = hydrothermal_transition_target_torch(torch.from_numpy(climate).unsqueeze(0))[0, 0].numpy()
    correlation = float(np.corrcoef(numpy_target.ravel(), torch_target.ravel())[0, 1])
    assert correlation > 0.90
    assert np.isfinite(numpy_target).all()
    assert np.isfinite(torch_target).all()


def test_hydrothermal_target_does_not_create_nan_clip_edges() -> None:
    climate = np.full((24, 6, 24, 24), np.nan, dtype="float32")
    climate[:, :, 3:-3, 3:-3] = 0.0
    climate[:, 0, 3:-3, 3:-3] = np.linspace(-1.0, 1.0, 18, dtype="float32")[None, :, None]
    climate[:, 5, 3:-3, 3:-3] = -climate[:, 0, 3:-3, 3:-3]
    valid = np.zeros((24, 24), dtype=bool)
    valid[4:-4, 4:-4] = True
    stats = {name: {"mean": 0.0, "std": 1.0} for name in CLIMATE_FEATURE_ORDER}
    target, _ = hydrothermal_transition_target_np(climate, stats, valid)
    assert np.all(target[~valid] == 0.0)
    assert float(target[valid].max()) <= 1.0
    assert np.isfinite(target).all()


def test_lagged_response_transition_recovers_a_regime_boundary() -> None:
    rng = np.random.default_rng(23)
    periods = [f"{year}_{month:02d}" for year in range(2018, 2024) for month in range(1, 13)]
    stress = rng.normal(size=(72, 12, 14)).astype("float32")
    sensitivity = np.full((12, 14), -0.25, dtype="float32")
    sensitivity[:, 7:] = -0.90
    ndvi = np.zeros_like(stress)
    evi = np.zeros_like(stress)
    ndvi[1:] = sensitivity * stress[:-1] + 0.03 * rng.normal(size=(71, 12, 14))
    evi[1:] = 0.9 * sensitivity * stress[:-1] + 0.03 * rng.normal(size=(71, 12, 14))
    transition, diagnostics = lagged_response_transition_np(
        ndvi,
        evi,
        stress,
        periods,
        np.ones((12, 14), dtype=bool),
    )
    boundary_mean = float(transition[:, 6:8].mean())
    interior_mean = float(np.concatenate([transition[:, :4].ravel(), transition[:, 10:].ravel()]).mean())
    assert boundary_mean > interior_mean
    reliable = diagnostics["reliability"] > 0.5
    assert float((diagnostics["selected_lag"][reliable] == 1.0).mean()) > 0.8
    reconstructed_reliability = _geometric_mean_reliability_np(
        diagnostics["observation_support"],
        diagnostics["index_agreement"],
        diagnostics["correlation_support"],
        diagnostics["sign_stability"],
    )
    np.testing.assert_allclose(
        diagnostics["reliability"],
        reconstructed_reliability,
        rtol=1.0e-6,
        atol=1.0e-6,
    )


def test_discrete_selected_lag_gradient_is_disabled_by_default() -> None:
    rng = np.random.default_rng(29)
    periods = [f"{year}_{month:02d}" for year in range(2018, 2024) for month in range(1, 13)]
    stress = rng.normal(size=(72, 8, 10)).astype("float32")
    ndvi = np.zeros_like(stress)
    evi = np.zeros_like(stress)
    ndvi[1:] = -0.6 * stress[:-1]
    evi[1:] = -0.55 * stress[:-1]
    valid = np.ones((8, 10), dtype=bool)

    transition_default, _ = lagged_response_transition_np(
        ndvi,
        evi,
        stress,
        periods,
        valid,
    )
    transition_explicit, _ = lagged_response_transition_np(
        ndvi,
        evi,
        stress,
        periods,
        valid,
        lag_gradient_weight=0.0,
    )

    np.testing.assert_allclose(transition_default, transition_explicit, atol=1.0e-7)


def test_geometric_reliability_avoids_product_scale_collapse() -> None:
    components_np = (
        np.full((2, 3), 0.8, dtype="float32"),
        np.full((2, 3), 0.6, dtype="float32"),
        np.full((2, 3), 0.5, dtype="float32"),
        np.full((2, 3), 0.4, dtype="float32"),
    )
    geometric_np = _geometric_mean_reliability_np(*components_np)
    product_np = np.prod(np.stack(components_np), axis=0)
    assert np.all(geometric_np > product_np)
    expected = float((0.8 * 0.6 * 0.5 * 0.4) ** 0.25)
    np.testing.assert_allclose(geometric_np, expected, rtol=1.0e-6, atol=1.0e-6)

    components_torch = tuple(torch.from_numpy(component) for component in components_np[:2])
    geometric_torch = _geometric_mean_reliability_torch(*components_torch)
    torch.testing.assert_close(
        geometric_torch,
        torch.full((2, 3), float((0.8 * 0.6) ** 0.5)),
    )


def test_heldout_torch_response_target_is_finite_and_spatial() -> None:
    rng = np.random.default_rng(31)
    climate = rng.normal(size=(1, 12, 6, 10, 12)).astype("float32")
    vegetation = np.zeros((1, 12, 12, 10, 12), dtype="float32")
    stress = (0.55 * climate[:, :, 5] + 0.45 * climate[:, :, 3]) - (
        0.55 * climate[:, :, 0] + 0.45 * climate[:, :, 4]
    )
    sensitivity = np.full((10, 12), -0.2, dtype="float32")
    sensitivity[:, 6:] = -0.8
    vegetation[:, 1:, 0] = sensitivity * stress[:, :-1]
    vegetation[:, 1:, 1] = 0.9 * sensitivity * stress[:, :-1]
    target = lagged_response_transition_torch(
        torch.from_numpy(vegetation),
        torch.from_numpy(climate),
    )
    assert tuple(target.shape) == (1, 1, 10, 12)
    assert torch.isfinite(target).all()
    assert float(target.max()) > float(target.mean())


def test_climate_target_sampling_matches_vegetation_pixel_centers() -> None:
    x_values = np.arange(16, dtype="float64")
    y_values = np.arange(16, dtype="float64")[::-1]
    climate_grid = SimpleNamespace(x_values=x_values, y_values=y_values)
    vegetation_grid = SimpleNamespace(transform=Affine.translation(4.0, 10.0) * Affine.scale(0.25, -0.25))
    climate_window = {"col_off": 0, "row_off": 0, "width": 16, "height": 16}
    vegetation_window = {"col_off": 0, "row_off": 0, "width": 8, "height": 8}
    yy, xx = np.meshgrid(y_values, x_values, indexing="ij")
    field = torch.from_numpy((xx + 10.0 * yy).astype("float32"))
    climate = field.view(1, 1, 16, 16)
    aligned = _align_climate_to_vegetation_window(
        climate,
        climate_grid,
        climate_window,
        vegetation_grid,
        vegetation_window,
    )[0, 0]
    expected_x = 4.0 + (np.arange(8) + 0.5) * 0.25
    expected_y = 10.0 - (np.arange(8) + 0.5) * 0.25
    expected = expected_x[None, :] + 10.0 * expected_y[:, None]
    assert np.allclose(aligned.numpy(), expected, atol=1.0e-4)
