"""Deterministic process-clean patch validation checks."""

from __future__ import annotations

import torch

from train_boundary import (
    _observation_valid_patch_indices,
    _robust_normalize_full_map_reference,
    _spatially_balanced_window_order,
)


def test_patch_validation_window_order_is_deterministic_and_spatially_balanced() -> None:
    windows = [
        {"row_off": row, "col_off": col, "height": 10, "width": 10}
        for row in (0, 10, 20, 30)
        for col in (0, 10, 20, 30)
    ]

    first = _spatially_balanced_window_order(
        windows,
        grid_height=40,
        grid_width=40,
        tile_rows=2,
        tile_cols=2,
    )
    second = _spatially_balanced_window_order(
        windows,
        grid_height=40,
        grid_width=40,
        tile_rows=2,
        tile_cols=2,
    )

    assert first == second
    assert len(first) == len(windows)
    first_tiles = {
        (int(window["row_off"] >= 20), int(window["col_off"] >= 20))
        for window in first[:4]
    }
    assert first_tiles == {(0, 0), (0, 1), (1, 0), (1, 1)}


def test_patch_validation_rejects_low_observation_support_before_inference() -> None:
    clean_valid = torch.zeros(4, 1, 4, 4, dtype=torch.bool)
    clean_valid[0] = True
    clean_valid[1, :, :2] = True
    clean_valid[2, :, :1] = True
    clean_valid[3, :, :3] = True

    indices, ratios = _observation_valid_patch_indices(
        clean_valid,
        min_valid_ratio=0.5,
        max_count=2,
    )

    assert torch.equal(indices, torch.tensor([0, 1]))
    assert torch.allclose(ratios, torch.tensor([1.0, 0.5, 0.25, 0.75]))


def test_patch_process_targets_share_one_accepted_set_normalization() -> None:
    target = torch.tensor(
        [
            [[[0.0, 1.0], [0.5, 1.0]]],
            [[[10.0, 11.0], [10.5, 11.0]]],
        ]
    )
    valid = torch.ones_like(target, dtype=torch.bool)

    normalized = _robust_normalize_full_map_reference(target, valid)

    assert float(normalized[0].max()) < float(normalized[1].min())
    assert float(normalized.min()) == 0.0
    assert float(normalized.max()) == 1.0
