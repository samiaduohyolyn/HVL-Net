from __future__ import annotations

import torch

from utils.sliding_window import (
    StreamingMultiMapMerger,
    merge_sliding_window_predictions,
    sliding_window_overlap_disagreement,
)


def test_overlap_disagreement_detects_crop_dependent_predictions() -> None:
    windows = [
        {"row_off": 0, "col_off": 0, "height": 2, "width": 2},
        {"row_off": 0, "col_off": 1, "height": 2, "width": 2},
    ]
    consistent = [torch.zeros(1, 2, 2), torch.zeros(1, 2, 2)]
    inconsistent = [torch.zeros(1, 2, 2), torch.ones(1, 2, 2)]

    consistent_std, counts = sliding_window_overlap_disagreement(
        consistent,
        windows,
        output_shape=(2, 3),
    )
    inconsistent_std, _ = sliding_window_overlap_disagreement(
        inconsistent,
        windows,
        output_shape=(2, 3),
    )

    overlap = counts > 1
    assert torch.count_nonzero(consistent_std[overlap]) == 0
    assert torch.all(inconsistent_std[overlap] > 0)


def test_streaming_multi_map_merge_matches_legacy_merge_and_seam() -> None:
    windows = [
        {"row_off": 0, "col_off": 0, "height": 2, "width": 2},
        {"row_off": 0, "col_off": 1, "height": 2, "width": 2},
        {"row_off": 1, "col_off": 0, "height": 2, "width": 2},
        {"row_off": 1, "col_off": 1, "height": 2, "width": 2},
    ]
    probability = [
        torch.tensor([[[0.1, 0.2], [0.3, 0.4]]], dtype=torch.float32),
        torch.tensor([[[0.7, 0.6], [0.5, 0.4]]], dtype=torch.float32),
        torch.tensor([[[0.9, 0.8], [0.7, 0.6]]], dtype=torch.float32),
        torch.tensor([[[0.2, 0.4], [0.6, 0.8]]], dtype=torch.float32),
    ]
    proxy = [1.0 - patch for patch in probability]
    expected_probability = merge_sliding_window_predictions(
        probability,
        windows,
        output_shape=(3, 3),
        merge_mode="gaussian",
        merge_sigma_scale=0.25,
    )
    expected_proxy = merge_sliding_window_predictions(
        proxy,
        windows,
        output_shape=(3, 3),
        merge_mode="gaussian",
        merge_sigma_scale=0.25,
    )
    expected_seam, expected_count = sliding_window_overlap_disagreement(
        probability,
        windows,
        output_shape=(3, 3),
    )

    merger = StreamingMultiMapMerger(
        output_shape=(3, 3),
        merge_mode="gaussian",
        merge_sigma_scale=0.25,
        seam_key="probability",
    )
    for start in (0, 2):
        merger.update(
            {
                "probability": torch.stack(probability[start : start + 2]),
                "proxy": torch.stack(proxy[start : start + 2]),
            },
            windows[start : start + 2],
        )
    merged, seam, count = merger.finalize()

    torch.testing.assert_close(merged["probability"], expected_probability, rtol=0.0, atol=0.0)
    torch.testing.assert_close(merged["proxy"], expected_proxy, rtol=0.0, atol=0.0)
    assert seam is not None
    assert count is not None
    torch.testing.assert_close(seam, expected_seam, rtol=0.0, atol=0.0)
    torch.testing.assert_close(count, expected_count, rtol=0.0, atol=0.0)
