from __future__ import annotations

import numpy as np

from plot.plot_lag_attention import DRIVERS, _bootstrap_summaries
from plot.figS05b_hulunbuer_historical_probability_map import (
    _overlap_categories,
    _select_primary_rows,
)
from scripts.validate_historical_forest_grassland_enrichment import _threshold_metrics


def test_spatial_block_bootstrap_recovers_registered_driver_peaks() -> None:
    rng = np.random.default_rng(7)
    base = np.asarray(
        [
            [0.25, 0.55, 0.20],
            [0.30, 0.50, 0.20],
            [0.55, 0.30, 0.15],
            [0.50, 0.35, 0.15],
        ],
        dtype="float64",
    )
    matrix = np.repeat(base[None], 40, axis=0)
    matrix += rng.normal(0.0, 0.01, size=matrix.shape)
    matrix = np.clip(matrix, 1.0e-6, None)
    matrix /= matrix.sum(axis=2, keepdims=True)

    weight_rows, fraction_rows, summary = _bootstrap_summaries(
        matrix,
        replicates=500,
        seed=11,
    )

    assert len(weight_rows) == len(DRIVERS) * 3
    assert len(fraction_rows) == len(DRIVERS) * 3
    assert [summary[driver]["peak_lag_months"] for driver in DRIVERS] == [1, 1, 0, 0]
    assert all(
        summary[driver]["peak_minus_runner_up_ci95"][0] > 0.0
        for driver in DRIVERS
    )


def test_top_fraction_enrichment_uses_a_rank_threshold() -> None:
    probability = np.asarray([[0.90, 0.80], [0.20, 0.10]], dtype="float32")
    historical = np.asarray([[True, True], [False, False]])
    valid = np.ones((2, 2), dtype=bool)

    high, metrics = _threshold_metrics(
        probability,
        historical,
        valid,
        top_fraction=0.50,
    )

    assert int(high.sum()) == 2
    assert metrics["historical_fraction_within_high_probability"] == 1.0
    assert metrics["historical_prevalence"] == 0.5
    assert metrics["enrichment_ratio"] == 2.0


def test_three_panel_overlap_categories_and_primary_rows() -> None:
    historical = np.asarray([[True, True], [False, False]])
    high_probability = np.asarray([[False, True], [True, False]])
    valid = np.asarray([[True, True], [True, False]])
    categories = _overlap_categories(historical, high_probability, valid)

    assert categories[0, 0] == 1
    assert categories[0, 1] == 3
    assert categories[1, 0] == 2
    assert bool(categories.mask[1, 1])

    rows = _select_primary_rows(
        __import__("pandas").DataFrame(
            {
                "top_fraction_requested": [0.1, 0.1, 0.1, 0.2],
                "block_km": [150.0, 50.0, 100.0, 100.0],
                "spatial_blocks": [25, 137, 44, 44],
                "enrichment_ratio": [1.8, 1.8, 1.8, 1.6],
                "enrichment_ci95_lower": [1.2, 1.3, 1.27, 1.2],
                "enrichment_ci95_upper": [2.8, 2.2, 2.35, 2.0],
                "bootstrap_replicates": [5000, 5000, 5000, 5000],
            }
        )
    )
    assert rows["block_km"].tolist() == [50.0, 100.0, 150.0]
