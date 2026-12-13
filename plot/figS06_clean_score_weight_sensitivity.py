"""Draw Fig. S6: Score component-weight sensitivity for HVL-Net."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import transforms
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle

from plot.publication_figure_common import SCORE_LABEL, parse_figure_args


AUDIT_ROOT = PROJECT_ROOT / "artifacts" / "reports" / "clean_score_sensitivity"
COMPONENTS = (
    "process_rank_score",
    "process_topk_score",
    "process_monotonicity_score",
    "process_contrast_score",
    "clean_probability_score",
    "morphology_quality_score",
)
SCENARIO_ORDER = (
    "canonical",
    "equal",
    "drop_process_rank_score",
    "drop_process_topk_score",
    "drop_process_monotonicity_score",
    "drop_process_contrast_score",
    "drop_clean_probability_score",
    "drop_morphology_quality_score",
)
SCENARIO_LABELS = (
    "Canonical",
    "Equal",
    "No process\nrank",
    "No process\ntop-k",
    "No\nmonotonicity",
    "No process\ncontrast",
    "No probability\nquality",
    "No\nmorphology",
)
FOCUS_METHOD = "M3"
FOCUS_LABEL = "HVL-Net"
FOCUS_COLOR = "#C62828"
FOCUS_LIGHT = "#F2B8B5"
BLUE = "#0F4D92"
TEXT = "#272727"


def _validate_paths(paths: list[Path]) -> None:
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing sensitivity input(s): " + ", ".join(missing))


def _require_post_hoc(table: pd.DataFrame, *, name: str) -> None:
    if "post_hoc_audit_only" not in table.columns:
        raise ValueError(f"{name} does not declare post_hoc_audit_only.")
    values = table["post_hoc_audit_only"].astype(str).str.lower()
    if not values.isin(["true", "1"]).all():
        raise ValueError(f"{name} includes rows not declared as post-hoc audit only.")


def _scenario_rank_matrix(
    scenarios: pd.DataFrame,
) -> tuple[list[str], np.ndarray]:
    _require_post_hoc(scenarios, name="scenario table")
    observed = set(scenarios["scenario"].astype(str))
    missing = [scenario for scenario in SCENARIO_ORDER if scenario not in observed]
    if missing:
        raise ValueError("Missing registered scenarios: " + ", ".join(missing))
    canonical = scenarios.loc[scenarios["scenario"] == "canonical"].copy()
    canonical = canonical.sort_values(["rank", "method"])
    methods = canonical["method"].astype(str).tolist()
    if FOCUS_METHOD not in methods:
        raise ValueError(f"Focus method {FOCUS_METHOD!r} is absent.")
    lookup = scenarios.set_index(["method", "scenario"])["rank"]
    matrix = np.asarray(
        [
            [float(lookup.loc[(method, scenario)]) for scenario in SCENARIO_ORDER]
            for method in methods
        ],
        dtype="float64",
    )
    if not np.isfinite(matrix).all():
        raise ValueError("Scenario rank matrix contains non-finite values.")
    return methods, matrix


def _focus_rank_distribution(
    sampled_weights: pd.DataFrame,
    method_components: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    _require_post_hoc(sampled_weights, name="sampled-weight table")
    missing_weights = [component for component in COMPONENTS if component not in sampled_weights]
    missing_components = [
        component for component in COMPONENTS if component not in method_components
    ]
    if missing_weights or missing_components:
        raise ValueError(
            f"Missing weight columns {missing_weights} or component columns {missing_components}."
        )
    weights = sampled_weights.loc[:, COMPONENTS].to_numpy(dtype="float64")
    components = method_components.loc[:, COMPONENTS].to_numpy(dtype="float64")
    methods = method_components["method"].astype(str).tolist()
    if FOCUS_METHOD not in methods:
        raise ValueError(f"Focus method {FOCUS_METHOD!r} is absent from component table.")
    if not np.allclose(weights.sum(axis=1), 1.0, atol=1.0e-10):
        raise ValueError("Sampled weights are not normalized.")
    scores = weights @ components.T
    focus_index = methods.index(FOCUS_METHOD)
    focus_scores = scores[:, focus_index]
    ranks = 1 + np.sum(scores > focus_scores[:, None] + 1.0e-12, axis=1)
    unique, counts = np.unique(ranks.astype("int64"), return_counts=True)
    fractions = counts.astype("float64") / float(ranks.size)
    return unique, fractions


def _validate_summary(
    summary: pd.DataFrame,
    ranks: np.ndarray,
    fractions: np.ndarray,
) -> dict[str, Any]:
    _require_post_hoc(summary, name="perturbation-summary table")
    row = summary.loc[summary["method"].astype(str) == FOCUS_METHOD]
    if len(row) != 1:
        raise ValueError("Expected exactly one M3 perturbation-summary row.")
    record = row.iloc[0].to_dict()
    rank1 = float(fractions[ranks == 1][0]) if np.any(ranks == 1) else 0.0
    if not np.isclose(rank1, float(record["rank1_fraction"]), atol=1.0e-12):
        raise ValueError("Recomputed M3 rank-1 frequency disagrees with the audit summary.")
    if int(record["samples"]) <= 0:
        raise ValueError("Perturbation sample count must be positive.")
    return record


def _validate_pairwise(
    pairwise: pd.DataFrame,
    *,
    expected_samples: int,
    expected_created_at: str,
) -> pd.DataFrame:
    expected_artifact = "clean_score_focus_pairwise_weight_robustness"
    if set(pairwise["artifact_type"].astype(str)) != {expected_artifact}:
        raise ValueError("Unexpected pairwise artifact type.")
    if set(pairwise["created_at"].astype(str)) != {str(expected_created_at)}:
        raise ValueError("Pairwise rows are not from the post-hoc summary batch.")
    if set(pairwise["focus_method"].astype(str)) != {FOCUS_METHOD}:
        raise ValueError("Pairwise table does not exclusively compare M3.")
    if pairwise["competitor"].duplicated().any():
        raise ValueError("Pairwise competitor rows are duplicated.")
    required = [
        "difference_q05",
        "difference_q50",
        "difference_q95",
        "focus_win_fraction",
    ]
    if not np.isfinite(pairwise[required].to_numpy(dtype="float64")).all():
        raise ValueError("Pairwise table contains non-finite values.")
    if expected_samples <= 0:
        raise ValueError("Expected sample count must be positive.")
    return pairwise.sort_values("difference_q50", ascending=True).reset_index(drop=True)


def _add_panel_label(
    axis: plt.Axes,
    label: str,
    *,
    x: float = -0.055,
    y: float = 1.035,
) -> None:
    axis.text(
        x,
        y,
        label,
        transform=axis.transAxes,
        fontsize=9,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def _plot_scenario_panel(
    axis: plt.Axes,
    methods: list[str],
    matrix: np.ndarray,
) -> None:
    cmap = plt.get_cmap("Blues_r")
    norm = Normalize(vmin=1.0, vmax=float(len(methods)))
    image = axis.imshow(matrix, cmap=cmap, norm=norm, aspect="auto", interpolation="none")
    axis.set_xticks(np.arange(len(SCENARIO_LABELS)), SCENARIO_LABELS, fontsize=6.1)
    display_methods = [FOCUS_LABEL if method == FOCUS_METHOD else method for method in methods]
    axis.set_yticks(np.arange(len(methods)), display_methods, fontsize=6.3)
    axis.tick_params(length=0)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = int(matrix[row, column])
            red, green, blue, _ = cmap(norm(value))
            luminance = 0.299 * red + 0.587 * green + 0.114 * blue
            axis.text(
                column,
                row,
                str(value),
                ha="center",
                va="center",
                fontsize=5.8,
                color="white" if luminance < 0.52 else TEXT,
                fontweight="bold" if methods[row] == FOCUS_METHOD else "normal",
            )
    focus_row = methods.index(FOCUS_METHOD)
    axis.add_patch(
        Rectangle(
            (-0.49, focus_row - 0.49),
            matrix.shape[1] - 0.02,
            0.98,
            fill=False,
            edgecolor=FOCUS_COLOR,
            linewidth=1.4,
            clip_on=False,
        )
    )
    axis.get_yticklabels()[focus_row].set_color(FOCUS_COLOR)
    axis.get_yticklabels()[focus_row].set_fontweight("bold")
    axis.set_title("Fixed alternative weight scenarios", fontsize=8, pad=5)
    colorbar = axis.figure.colorbar(image, ax=axis, fraction=0.018, pad=0.012, aspect=28)
    colorbar.set_label("Rank (1 = best)", fontsize=6.2, labelpad=3)
    colorbar.set_ticks([1, 4, 7, 10])
    colorbar.ax.tick_params(labelsize=5.8, length=2)
    colorbar.outline.set_linewidth(0.5)
    _add_panel_label(axis, "a")


def _plot_rank_frequency_panel(
    axis: plt.Axes,
    ranks: np.ndarray,
    fractions: np.ndarray,
    summary: dict[str, Any],
) -> None:
    percentages = fractions * 100.0
    colors = [FOCUS_COLOR if rank == 1 else FOCUS_LIGHT for rank in ranks]
    bars = axis.bar(
        np.arange(len(ranks)),
        percentages,
        width=0.62,
        color=colors,
        edgecolor=TEXT,
        linewidth=0.6,
    )
    for bar, value in zip(bars, percentages, strict=True):
        inside_bar = value >= 92.0
        axis.text(
            bar.get_x() + bar.get_width() / 2.0,
            value - 2.2 if inside_bar else value + 2.0,
            f"{value:.1f}%",
            ha="center",
            va="top" if inside_bar else "bottom",
            fontsize=6.8,
            fontweight="bold",
            color="white" if inside_bar else TEXT,
        )
    axis.set_xticks(np.arange(len(ranks)), [f"Rank {rank}" for rank in ranks], fontsize=6.5)
    axis.set_ylabel("Weight samples (%)", fontsize=6.7)
    axis.set_ylim(0.0, 100.0)
    axis.set_yticks([0, 25, 50, 75, 100])
    axis.tick_params(axis="y", labelsize=6.0, length=2.5)
    axis.tick_params(axis="x", length=0)
    axis.set_title(
        f"{FOCUS_LABEL} rank under local perturbations\n"
        f"{int(summary['samples']):,} samples; weights ±"
        f"{float(summary['relative_delta']) * 100:.0f}%",
        fontsize=7.5,
        pad=6,
        linespacing=1.35,
    )
    axis.text(
        0.50,
        0.82,
        f"Median rank = {float(summary['rank_median']):.0f}\n"
        f"5th–95th = {float(summary['rank_q05']):.0f}–{float(summary['rank_q95']):.0f}",
        transform=axis.transAxes,
        ha="center",
        va="top",
        fontsize=6.0,
        color="white",
    )
    _add_panel_label(axis, "b", x=-0.16)


def _plot_pairwise_panel(axis: plt.Axes, pairwise: pd.DataFrame) -> None:
    competitors = pairwise["competitor"].astype(str).tolist()
    low = pairwise["difference_q05"].to_numpy(dtype="float64")
    median = pairwise["difference_q50"].to_numpy(dtype="float64")
    high = pairwise["difference_q95"].to_numpy(dtype="float64")
    win = pairwise["focus_win_fraction"].to_numpy(dtype="float64")
    y = np.arange(len(pairwise), dtype="float64")
    axis.axvline(0.0, color="#767676", linestyle="--", linewidth=0.9, zorder=0)
    for y_value, lo, centre, hi in zip(y, low, median, high, strict=True):
        sensitive = lo <= 0.0 <= hi
        color = FOCUS_COLOR if not sensitive else BLUE
        if sensitive:
            axis.axhspan(
                y_value - 0.38,
                y_value + 0.38,
                color=BLUE,
                alpha=0.055,
                zorder=-1,
            )
        axis.plot([lo, hi], [y_value, y_value], color=color, linewidth=1.3)
        axis.plot(
            centre,
            y_value,
            marker="o",
            markersize=3.8,
            color=color,
            markeredgecolor="white",
            markeredgewidth=0.45,
        )
    axis.set_yticks(y, competitors, fontsize=6.1)
    axis.invert_yaxis()
    axis.set_xlim(min(-0.018, float(low.min()) - 0.008), max(0.43, float(high.max()) + 0.08))
    axis.set_xlabel(f"Δ {SCORE_LABEL} ({FOCUS_LABEL} − competitor)", fontsize=6.7)
    axis.set_title("Pairwise margins under local perturbations", fontsize=8, pad=14)
    axis.tick_params(axis="x", labelsize=6.0, length=2.5)
    axis.tick_params(axis="y", length=0)
    axis.spines["left"].set_visible(False)
    blended = transforms.blended_transform_factory(axis.transAxes, axis.transData)
    for y_value, value in zip(y, win, strict=True):
        axis.text(
            0.99,
            y_value,
            f"{value * 100:.1f}%",
            transform=blended,
            ha="right",
            va="center",
            fontsize=5.8,
            color=TEXT,
        )
    axis.text(
        0.99,
        1.035,
        f"{FOCUS_LABEL} win fraction",
        transform=axis.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.0,
        color="#606060",
    )
    _add_panel_label(axis, "c")


def _create_figure(
    methods: list[str],
    scenario_matrix: np.ndarray,
    ranks: np.ndarray,
    fractions: np.ndarray,
    summary: dict[str, Any],
    pairwise: pd.DataFrame,
) -> plt.Figure:
    figure = plt.figure(figsize=(183.0 / 25.4, 150.0 / 25.4), facecolor="white")
    outer = figure.add_gridspec(
        2,
        1,
        height_ratios=[1.10, 1.0],
        left=0.12,
        right=0.965,
        bottom=0.085,
        top=0.965,
        hspace=0.43,
    )
    axis_a = figure.add_subplot(outer[0, 0])
    bottom = outer[1, 0].subgridspec(1, 2, width_ratios=[0.30, 0.70], wspace=0.34)
    axis_b = figure.add_subplot(bottom[0, 0])
    axis_c = figure.add_subplot(bottom[0, 1])
    _plot_scenario_panel(axis_a, methods, scenario_matrix)
    _plot_rank_frequency_panel(axis_b, ranks, fractions, summary)
    _plot_pairwise_panel(axis_c, pairwise)
    return figure


def _export(
    figure: plt.Figure,
    output_dir: Path,
    stem: str,
    *,
    preview_dpi: int,
    publication_dpi: int,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [output_dir / f"{stem}.{suffix}" for suffix in ("svg", "pdf", "png", "tiff")]
    figure.savefig(outputs[0], facecolor="white")
    figure.savefig(outputs[1], facecolor="white")
    figure.savefig(outputs[2], dpi=preview_dpi, facecolor="white")
    figure.savefig(
        outputs[3],
        dpi=publication_dpi,
        facecolor="white",
        pil_kwargs={"compression": "tiff_lzw"},
    )
    return outputs


def _legend(summary: dict[str, Any], seed_count: int) -> str:
    return (
        "**Fig. X | Sensitivity of the generalized ecological transition-zone "
        f"{SCORE_LABEL} ranking to component weights.** **a,** Model ranks under the "
        "canonical weights, equal weights and six leave-one-component-out scenarios; "
        f"the red outline marks {FOCUS_LABEL}. **b,** Empirical {FOCUS_LABEL} rank frequencies across "
        f"{int(summary['samples']):,} locally perturbed weight vectors. Each canonical "
        f"component weight was independently perturbed by ±{float(summary['relative_delta']) * 100:.0f}% "
        f"and renormalized before scoring. **c,** Pairwise {SCORE_LABEL} differences "
        f"between {FOCUS_LABEL} and each competitor across the same perturbations. Points denote "
        "medians, horizontal intervals denote the 5th–95th percentiles, and right-hand "
        f"annotations report the fraction of weight vectors for which {FOCUS_LABEL} scores higher. "
        f"All methods use the registered 2025 final-test outputs ({seed_count} seed per "
        "method). This post-hoc audit assesses weight sensitivity only; it was not used "
        "to revise the predeclared canonical weights or select a model."
    )


def _placement_recommendation() -> str:
    return """# Recommended manuscript placement

Use this combined three-panel figure in the evaluation-metric robustness subsection.
HVL-Net remains first under every sampled local perturbation and under six of eight
fixed scenarios; removing probability quality or morphology changes its first-place
rank. This post-hoc audit demonstrates robustness of interpretation, not a procedure
for choosing new metric weights.
"""


def _write_metadata(
    path: Path,
    args: Any,
    methods: list[str],
    matrix: np.ndarray,
    ranks: np.ndarray,
    fractions: np.ndarray,
    summary: dict[str, Any],
    pairwise: pd.DataFrame,
    outputs: list[Path],
) -> None:
    focus_row = methods.index(FOCUS_METHOD)
    payload = {
        "figure_contract": {
            "core_conclusion": (
                f"{FOCUS_LABEL} is locally stable to moderate Score-weight perturbations "
                "while leave-one-component-out scenarios show dependence on probability quality "
                "and morphology."
            ),
            "archetype": "asymmetric quantitative grid",
            "backend": "Python/matplotlib",
            "final_size_mm": [183.0, 150.0],
        },
        "summary": {
            "fixed_scenario_m3_ranks": matrix[focus_row].astype(int).tolist(),
            "local_rank_distribution": {
                str(int(rank)): float(fraction)
                for rank, fraction in zip(ranks, fractions, strict=True)
            },
            "samples": int(summary["samples"]),
            "relative_weight_delta": float(summary["relative_delta"]),
            "pairwise": pairwise.to_dict(orient="records"),
        },
        "source_data": {
            "fixed_scenarios": str(args.scenarios.resolve()),
            "perturbation_summary": str(args.perturbation_summary.resolve()),
            "pairwise": str(args.pairwise.resolve()),
            "sampled_weights": str(args.sampled_weights.resolve()),
            "method_components": str(args.method_components.resolve()),
        },
        "outputs": [str(output.resolve()) for output in outputs],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def draw(output_dir: Path, preview_dpi: int, publication_dpi: int) -> dict[str, object]:
    scenarios_path = AUDIT_ROOT / "fixed_weight_scenarios_long.csv"
    summary_path = AUDIT_ROOT / "local_weight_perturbation_summary.csv"
    pairwise_path = AUDIT_ROOT / "focus_pairwise_weight_robustness.csv"
    sampled_path = AUDIT_ROOT / "sampled_local_weights.csv"
    components_path = AUDIT_ROOT / "method_components.csv"
    _validate_paths([scenarios_path, summary_path, pairwise_path, sampled_path, components_path])
    scenarios = pd.read_csv(scenarios_path)
    perturbation_summary = pd.read_csv(summary_path)
    pairwise = pd.read_csv(pairwise_path)
    sampled_weights = pd.read_csv(sampled_path)
    method_components = pd.read_csv(components_path)
    methods, scenario_matrix = _scenario_rank_matrix(scenarios)
    ranks, fractions = _focus_rank_distribution(sampled_weights, method_components)
    summary = _validate_summary(perturbation_summary, ranks, fractions)
    pairwise = _validate_pairwise(
        pairwise,
        expected_samples=int(summary["samples"]),
        expected_created_at=str(summary["created_at"]),
    )
    figure = _create_figure(methods, scenario_matrix, ranks, fractions, summary, pairwise)
    figure_dir = output_dir / "figures"
    notes_dir = output_dir / "figure_notes"
    notes_dir.mkdir(parents=True, exist_ok=True)
    stem = "figS06_clean_score_weight_sensitivity"
    outputs = _export(
        figure,
        figure_dir,
        stem,
        preview_dpi=preview_dpi,
        publication_dpi=publication_dpi,
    )
    plt.close(figure)
    seed_count = int(method_components["n_seeds"].min())
    if not (method_components["n_seeds"].astype(int) == seed_count).all():
        raise ValueError("Methods have unequal registered seed counts.")
    (notes_dir / f"{stem}_legend.md").write_text(
        _legend(summary, seed_count) + "\n",
        encoding="utf-8",
    )
    (notes_dir / f"{stem}_placement.md").write_text(
        _placement_recommendation(),
        encoding="utf-8",
    )

    class Args:
        scenarios = scenarios_path
        perturbation_summary = summary_path
        pairwise = pairwise_path
        sampled_weights = sampled_path
        method_components = components_path

    metadata_path = notes_dir / f"{stem}_metadata.json"
    _write_metadata(
        metadata_path,
        Args(),
        methods,
        scenario_matrix,
        ranks,
        fractions,
        summary,
        pairwise,
        outputs,
    )
    files: dict[str, str] = {}
    for path in outputs:
        files[path.suffix.lstrip(".")] = str(path.relative_to(PROJECT_ROOT))
    return {
        "stem": stem,
        "files": files,
        "metadata": str(metadata_path.relative_to(PROJECT_ROOT)),
    }


def main() -> None:
    args = parse_figure_args(__doc__ or "")
    record = draw(args.output_dir.resolve(), args.preview_dpi, args.publication_dpi)
    print(json.dumps(record, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
