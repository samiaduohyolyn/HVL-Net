"""Contracts for the post-hoc clean-score weight and Pareto audit."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.analyze_clean_score_sensitivity import (
    CANONICAL_WEIGHTS,
    COMPONENTS,
    filter_runs,
    normalized_weights,
    ordinal_ranks,
    pareto_front,
    sample_local_weights,
    scenario_weights,
)
from plot.figS06_clean_score_weight_sensitivity import (
    COMPONENTS as FIGURE_COMPONENTS,
    _focus_rank_distribution,
    _scenario_rank_matrix,
)


def test_canonical_weights_are_normalized_and_match_six_components() -> None:
    assert CANONICAL_WEIGHTS.shape == (len(COMPONENTS),)
    assert CANONICAL_WEIGHTS.sum() == pytest.approx(1.0)
    assert np.all(CANONICAL_WEIGHTS > 0.0)


def test_leave_one_component_out_scenarios_are_renormalized() -> None:
    scenarios = scenario_weights()
    assert set(scenarios) == {
        "canonical",
        "equal",
        *(f"drop_{component}" for component in COMPONENTS),
    }
    for weights in scenarios.values():
        assert weights.sum() == pytest.approx(1.0)
        assert np.all(weights >= 0.0)
    for index, component in enumerate(COMPONENTS):
        assert scenarios[f"drop_{component}"][index] == pytest.approx(0.0)


def test_local_weight_sampling_is_reproducible_and_bounded() -> None:
    first = sample_local_weights(samples=50, relative_delta=0.30, random_seed=2027)
    second = sample_local_weights(samples=50, relative_delta=0.30, random_seed=2027)
    assert np.array_equal(first, second)
    assert np.allclose(first.sum(axis=1), 1.0)
    assert np.all(first > 0.0)


def test_ordinal_ranks_use_competition_ranking_for_ties() -> None:
    ranks = ordinal_ranks([0.9, 0.7, 0.7, 0.1])
    assert ranks.tolist() == [1, 2, 2, 4]


def test_pareto_front_uses_all_original_dimensions() -> None:
    matrix = np.asarray(
        [
            [0.9, 0.9, 0.9, 0.9, 0.1, 0.1],
            [0.8, 0.8, 0.8, 0.8, 0.8, 0.8],
            [0.7, 0.7, 0.7, 0.7, 0.7, 0.7],
        ],
        dtype=float,
    )
    front, dominated_by = pareto_front(matrix)
    assert front.tolist() == [True, True, False]
    assert dominated_by.tolist() == [0, 0, 1]


def test_normalized_weights_reject_all_zero_vector() -> None:
    with pytest.raises(ValueError, match="At least one weight"):
        normalized_weights(np.zeros(len(COMPONENTS)))


def test_paper_filter_excludes_retired_and_redundant_variants() -> None:
    runs = [
        {"variant": "M3"},
        {"variant": "M4"},
        {"variant": "WS-FULL"},
        {"variant": "WS-SOFT"},
    ]
    retained = filter_runs(runs, include_ws_full=False)
    assert [run["variant"] for run in retained] == ["M3", "WS-SOFT"]

    retained_with_alias = filter_runs(runs, include_ws_full=True)
    assert [run["variant"] for run in retained_with_alias] == [
        "M3",
        "WS-FULL",
        "WS-SOFT",
    ]


def test_publication_figure_reconstructs_focus_rank_distribution() -> None:
    weights = pd.DataFrame(
        [
            [0.5, 0.1, 0.1, 0.1, 0.1, 0.1],
            [0.1, 0.5, 0.1, 0.1, 0.1, 0.1],
        ],
        columns=FIGURE_COMPONENTS,
    )
    weights["post_hoc_audit_only"] = True
    components = pd.DataFrame(
        [
            [0.9, 0.2, 0.5, 0.5, 0.5, 0.5],
            [0.2, 0.9, 0.5, 0.5, 0.5, 0.5],
        ],
        columns=FIGURE_COMPONENTS,
    )
    components["method"] = ["M3", "Baseline"]

    ranks, fractions = _focus_rank_distribution(weights, components)

    assert ranks.tolist() == [1, 2]
    assert fractions.tolist() == [0.5, 0.5]


def test_publication_figure_orders_fixed_scenarios_by_canonical_rank() -> None:
    scenarios = []
    for scenario in scenario_weights():
        scenarios.extend(
            [
                {
                    "post_hoc_audit_only": True,
                    "scenario": scenario,
                    "method": "M3",
                    "rank": 1 if scenario == "canonical" else 2,
                },
                {
                    "post_hoc_audit_only": True,
                    "scenario": scenario,
                    "method": "Baseline",
                    "rank": 2 if scenario == "canonical" else 1,
                },
            ]
        )
    methods, matrix = _scenario_rank_matrix(pd.DataFrame(scenarios))

    assert methods == ["M3", "Baseline"]
    assert matrix.shape == (2, 8)
    assert matrix[0, 0] == 1
