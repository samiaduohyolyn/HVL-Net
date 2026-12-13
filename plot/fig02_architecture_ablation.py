"""Draw Fig. 2: three-seed architecture ablation for the proposed model."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from plot.publication_figure_common import (
    COMPONENT_LABELS,
    COMPONENTS,
    MODEL_COLOR,
    MODEL_GROUP,
    MODEL_NAME,
    SCORE_LABEL,
    SEED_COLORS,
    SEED_MARKERS,
    load_process_final,
    parse_figure_args,
)
from plot.publication_utils import (
    add_panel_labels,
    export_figure_bundle,
    setup_publication_style,
    write_source_data,
)


def draw(output_dir: Path, preview_dpi: int, publication_dpi: int) -> dict[str, object]:
    groups = ["M1", "M2", MODEL_GROUP]
    seeds = [17, 29, 43]
    table = load_process_final(groups)
    subset = table.loc[table["group"].isin(groups)].copy()
    subset["display_name"] = subset["group"].replace({MODEL_GROUP: MODEL_NAME})
    counts = subset.groupby("group")["seed"].nunique().to_dict()
    if any(counts.get(group, 0) != 3 for group in groups):
        raise ValueError(f"M1-M3 require exactly three seeds each; observed {counts}")
    write_source_data(
        subset.loc[
            :,
            [
                "group",
                "display_name",
                "seed",
                "source",
                "generalized_ecotone_clean_score",
                *COMPONENTS,
            ],
        ],
        output_dir / "source_data" / "fig02_architecture_ablation.csv",
    )

    fig = plt.figure(figsize=(7.16, 5.55), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, height_ratios=(1.0, 1.05), width_ratios=(1.25, 0.75))
    ax_seed = fig.add_subplot(grid[0, 0])
    ax_delta = fig.add_subplot(grid[0, 1])
    ax_heat = fig.add_subplot(grid[1, :])
    proposed = subset.loc[subset["group"] == MODEL_GROUP].set_index("seed")
    comparisons = ["M1", "M2"]
    comparison_colors = {"M1": "#0072B2", "M2": "#D55E00"}
    score_deltas: dict[str, np.ndarray] = {}
    for group in comparisons:
        other = subset.loc[subset["group"] == group].set_index("seed")
        score_deltas[group] = (
            proposed.loc[seeds, "generalized_ecotone_clean_score"].to_numpy(float)
            - other.loc[seeds, "generalized_ecotone_clean_score"].to_numpy(float)
        )

    seed_x = np.arange(len(seeds))
    for group in comparisons:
        ax_seed.plot(
            seed_x,
            score_deltas[group],
            color=comparison_colors[group],
            marker="o" if group == "M1" else "s",
            linestyle="-" if group == "M1" else "--",
            label=f"{MODEL_NAME} − {group}",
            alpha=0.92,
        )
    ax_seed.axhline(0.0, color="#6F7782", linestyle="--", linewidth=0.8)
    ax_seed.set_xticks(seed_x, [f"Seed {seed}" for seed in seeds])
    ax_seed.set_ylabel(f"{SCORE_LABEL} difference")
    ax_seed.set_title(f"Seed-wise paired {SCORE_LABEL} gains")
    ax_seed.set_ylim(-0.03, 0.07)
    ax_seed.set_yticks([-0.02, 0.00, 0.02, 0.04, 0.06])
    ax_seed.legend(ncol=1, loc="upper right", handlelength=2.0)
    ax_seed.grid(axis="y", color="#E7E7E7", linewidth=0.55)

    for group_index, group in enumerate(comparisons):
        deltas = score_deltas[group]
        for jitter, (seed, delta) in enumerate(zip(seeds, deltas, strict=True)):
            ax_delta.scatter(
                delta,
                group_index + (jitter - 1) * 0.08,
                color=SEED_COLORS[seed],
                marker=SEED_MARKERS[seed],
                s=28,
                zorder=3,
            )
        ax_delta.errorbar(
            deltas.mean(),
            group_index,
            xerr=deltas.std(ddof=1),
            fmt="D",
            color="#222222",
            markerfacecolor="white",
            capsize=2.5,
            zorder=4,
        )
        ax_delta.text(
            min(float(deltas.max()) + 0.006, 0.079),
            group_index,
            f"{deltas.mean():+.3f}",
            ha="left",
            va="center",
            fontsize=6.5,
        )
    ax_delta.axvline(0.0, color="#6F7782", linestyle="--", linewidth=0.8)
    ax_delta.set_yticks(
        np.arange(len(comparisons)),
        [f"{MODEL_NAME} − {group}" for group in comparisons],
    )
    for tick in ax_delta.get_yticklabels():
        tick.set_color(MODEL_COLOR)
    ax_delta.set_xlabel(f"Paired {SCORE_LABEL} difference")
    ax_delta.set_title("Within-seed gains")
    ax_delta.set_xlim(-0.035, 0.085)
    ax_delta.set_xticks([-0.02, 0.00, 0.02, 0.04, 0.06])
    ax_delta.grid(axis="x", color="#E7E7E7", linewidth=0.55)

    component_means = subset.groupby("group")[list(COMPONENTS)].mean().reindex(groups)
    matrix = component_means.to_numpy(float)
    heat_cmap = plt.get_cmap("Blues")
    image = ax_heat.imshow(
        matrix,
        cmap=heat_cmap,
        vmin=0.0,
        vmax=1.0,
        aspect="auto",
    )
    ax_heat.set_xticks(np.arange(len(COMPONENTS)), COMPONENT_LABELS)
    ax_heat.set_yticks(
        np.arange(len(groups)),
        [
            f"M1\n({MODEL_NAME} − M1)",
            f"M2\n({MODEL_NAME} − M2)",
            f"{MODEL_NAME}\n(reference)",
        ],
    )
    ax_heat.get_yticklabels()[-1].set_color(MODEL_COLOR)
    ax_heat.get_yticklabels()[-1].set_fontweight("bold")
    ax_heat.tick_params(length=0)
    ax_heat.set_title(f"Cross-seed mean {SCORE_LABEL} components")
    for row_index in range(matrix.shape[0]):
        for col_index in range(matrix.shape[1]):
            value = matrix[row_index, col_index]
            rgba = heat_cmap(value)
            luminance = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            ax_heat.text(
                col_index,
                row_index,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=6.3,
                color="black" if luminance > 0.57 else "white",
            )
    ax_heat.add_patch(
        Rectangle(
            (-0.5, len(groups) - 1.5),
            len(COMPONENTS),
            1.0,
            fill=False,
            edgecolor=MODEL_COLOR,
            linewidth=1.5,
        )
    )
    colorbar = fig.colorbar(image, ax=ax_heat, orientation="vertical", fraction=0.018, pad=0.018)
    colorbar.set_label(f"Mean {SCORE_LABEL} component")
    colorbar.set_ticks([0.0, 0.5, 1.0])
    add_panel_labels([ax_seed, ax_delta, ax_heat])
    return export_figure_bundle(
        fig,
        output_dir / "figures" / "fig02_architecture_ablation",
        preview_dpi=preview_dpi,
        publication_dpi=publication_dpi,
    )


def main() -> None:
    args = parse_figure_args(__doc__ or "")
    setup_publication_style()
    record = draw(args.output_dir.resolve(), args.preview_dpi, args.publication_dpi)
    print(record["files"]["png"])


if __name__ == "__main__":
    main()
