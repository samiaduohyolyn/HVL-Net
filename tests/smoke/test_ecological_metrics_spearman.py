from __future__ import annotations

import pytest
import torch

from metrics.ecological_metrics import _pearson_values, spearman_corr_map


def _as_map(values: list[float]) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float32).view(1, 1, 1, -1)


def test_spearman_uses_average_ranks_for_ties() -> None:
    x = _as_map([1.0, 1.0, 2.0, 3.0])
    y = _as_map([1.0, 2.0, 2.0, 3.0])

    assert spearman_corr_map(x, y) == pytest.approx(5.0 / 6.0, abs=1.0e-6)


def test_spearman_preserves_perfect_monotonicity_with_ties() -> None:
    x = _as_map([1.0, 1.0, 2.0, 3.0, 3.0, 3.0])
    increasing = _as_map([7.0, 7.0, 9.0, 11.0, 11.0, 11.0])
    decreasing = -increasing

    assert spearman_corr_map(x, increasing) == pytest.approx(1.0, abs=1.0e-6)
    assert spearman_corr_map(x, decreasing) == pytest.approx(-1.0, abs=1.0e-6)


def test_rank_pearson_does_not_overflow_on_full_region_scale() -> None:
    # At this length, multiplying both float32 sums of squares before taking
    # the square root overflows.  This directly guards the numerical failure
    # that made full-map Spearman correlations collapse to zero.
    ranks = torch.arange(6_500_000, dtype=torch.float32)

    assert _pearson_values(ranks, ranks) == pytest.approx(1.0, abs=1.0e-6)


def test_spearman_returns_zero_for_a_constant_map() -> None:
    constant = _as_map([1.0, 1.0, 1.0, 1.0])
    varying = _as_map([0.0, 1.0, 2.0, 3.0])

    assert spearman_corr_map(constant, varying) == 0.0
