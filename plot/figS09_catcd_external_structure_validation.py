"""Draw Fig. S9: multi-seed CATCD external structural validation."""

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
import pandas as pd

from plot.publication_figure_common import (
    GRID_COLOR,
    MODEL_COLOR,
    MODEL_GROUP,
    NEUTRAL_COLOR,
    SEED_COLORS,
    SEED_MARKERS,
    VALIDATION_ROOT,
    parse_figure_args,
    require_paths,
)
from plot.publication_utils import (
    add_panel_labels,
    export_figure_bundle,
    setup_publication_style,
    write_source_data,
)


def _horizontal_intervals(
    axis: plt.Axes,
    table: pd.DataFrame,
    *,
    center: str,
    lower: str,
    upper: str,
    null: float,
    xlabel: str,
) -> None:
    y = np.arange(len(table))[::-1]
    for position, (_, row) in zip(y, table.iterrows(), strict=True):
        seed = int(row["seed"])
        axis.plot([float(row[lower]), float(row[upper])], [position, position], color=SEED_COLORS[seed], lw=1.7)
        axis.plot(
            float(row[center]),
            position,
            marker=SEED_MARKERS[seed],
            color=SEED_COLORS[seed],
            markeredgecolor="white",
            markeredgewidth=0.5,
            ms=5.4,
        )
    axis.axvline(null, color=NEUTRAL_COLOR, linestyle="--", linewidth=0.85)
    axis.set_yticks(y, [f"Seed {int(seed)}" for seed in table["seed"]])
    axis.set_xlabel(xlabel)
    axis.grid(axis="x", color=GRID_COLOR, linewidth=0.5)
    axis.spines["left"].set_visible(False)
    axis.tick_params(axis="y", length=0)


def draw(output_dir: Path, preview_dpi: int, publication_dpi: int) -> dict[str, object]:
    path = (
        VALIDATION_ROOT
        / f"{MODEL_GROUP}_multiseed_IM2025_CATCD_CLCD"
        / "tables"
        / "external_validation_multiseed_summary.csv"
    )
    require_paths([path])
    table = pd.read_csv(path).sort_values("seed").reset_index(drop=True)
    table["source_path"] = str(path.relative_to(PROJECT_ROOT))
    write_source_data(table, output_dir / "source_data" / "figS09_CATCD_external_validation.csv")

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.72), constrained_layout=True)
    _horizontal_intervals(
        axes[0],
        table,
        center="catcd_enrichment",
        lower="catcd_enrichment_ci95_lower",
        upper="catcd_enrichment_ci95_upper",
        null=1.0,
        xlabel="CATCD gradient enrichment",
    )
    axes[0].set_title("Independent structural concordance")
    for _, row in table.iterrows():
        seed = int(row["seed"])
        axes[1].scatter(
            float(row["catcd_spearman_rho"]),
            float(row["catcd_target_contrast"]),
            color=SEED_COLORS[seed],
            marker=SEED_MARKERS[seed],
            s=36,
            edgecolor="white",
            linewidth=0.5,
            label=f"Seed {seed}",
        )
    axes[1].axhline(0.0, color=NEUTRAL_COLOR, linestyle="--", linewidth=0.85)
    axes[1].set_xlabel(r"CATCD Spearman $\rho$")
    axes[1].set_ylabel("Top-10% CATCD contrast")
    axes[1].set_title("Rank and contrast agreement")
    axes[1].grid(color=GRID_COLOR, linewidth=0.5)
    axes[1].legend(
        loc="lower right",
        bbox_to_anchor=(0.99, 0.14),
        borderaxespad=0.0,
        fontsize=6.4,
    )

    y = np.arange(len(table))[::-1]
    controls = (
        ("WorldCover", "worldcover", NEUTRAL_COLOR, "o", 0.10),
        ("CLCD 2025", "clcd", MODEL_COLOR, "s", -0.10),
    )
    for label, prefix, color, marker, offset in controls:
        for position, (_, row) in zip(y + offset, table.iterrows(), strict=True):
            axes[2].plot(
                [float(row[f"{prefix}_enrichment_ci95_lower"]), float(row[f"{prefix}_enrichment_ci95_upper"])],
                [position, position],
                color=color,
                lw=1.35,
            )
            axes[2].plot(
                float(row[f"{prefix}_enrichment"]),
                position,
                marker=marker,
                color=color,
                markeredgecolor="white",
                markeredgewidth=0.45,
                ms=4.4,
            )
        axes[2].plot([], [], color=color, marker=marker, linestyle="None", label=label)
    axes[2].axvline(1.0, color=NEUTRAL_COLOR, linestyle="--", linewidth=0.85)
    axes[2].set_xlim(0.90, 2.22)
    axes[2].set_xticks([1.0, 1.25, 1.5, 1.75, 2.0])
    axes[2].set_ylim(-0.78, 2.35)
    axes[2].set_yticks(y, [f"Seed {int(seed)}" for seed in table["seed"]])
    axes[2].set_xlabel("Built-boundary enrichment")
    axes[2].set_title("Isolated shortcut controls")
    axes[2].grid(axis="x", color=GRID_COLOR, linewidth=0.5)
    axes[2].spines["left"].set_visible(False)
    axes[2].tick_params(axis="y", length=0)
    axes[2].legend(
        loc="lower right",
        bbox_to_anchor=(0.99, 0.015),
        ncol=2,
        borderaxespad=0.0,
        handletextpad=0.4,
        columnspacing=0.9,
        fontsize=6.2,
    )
    axes[2].text(
        1.02,
        -0.30,
        "LC diagnostics\nonly",
        color=NEUTRAL_COLOR,
        fontsize=5.6,
        ha="left",
        va="center",
        linespacing=0.9,
    )
    add_panel_labels(axes, x=-0.12)
    return export_figure_bundle(
        fig,
        output_dir / "figures" / "figS09_CATCD_external_structure_validation",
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
