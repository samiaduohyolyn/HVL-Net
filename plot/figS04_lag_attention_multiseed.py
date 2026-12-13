"""Draw Fig. S4: multi-seed lag-attention allocation by climate driver."""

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
from matplotlib.lines import Line2D

from plot.publication_figure_common import (
    MODEL_GROUP,
    NEUTRAL_COLOR,
    SEED_COLORS,
    SEED_LINESTYLES,
    SEED_MARKERS,
    parse_figure_args,
    require_paths,
)
from plot.publication_utils import (
    add_panel_labels,
    export_figure_bundle,
    setup_publication_style,
    write_source_data,
)


def draw(output_dir: Path, preview_dpi: int, publication_dpi: int) -> dict[str, object]:
    rows = []
    for seed in (17, 29, 43):
        path = (
            PROJECT_ROOT
            / "artifacts"
            / "reports"
            / "lag_attention"
            / f"{MODEL_GROUP}_seed{seed}_train2018_2023"
            / "tables"
            / "lag_attention_spatial_block_bootstrap.csv"
        )
        require_paths([path])
        table = pd.read_csv(path)
        table["seed"] = seed
        table["source"] = str(path.relative_to(PROJECT_ROOT))
        rows.append(table)
    data = pd.concat(rows, ignore_index=True)
    write_source_data(data, output_dir / "source_data" / "figS04_lag_attention_multiseed.csv")

    drivers = ["ppt", "water_balance", "soil", "neg_vpd"]
    titles = ["Precipitation", "Water balance", "Soil moisture", "Negative VPD"]
    fig = plt.figure(figsize=(7.16, 4.85), constrained_layout=True)
    grid = fig.add_gridspec(3, 2, height_ratios=(1.0, 1.0, 0.10))
    axes = np.asarray(
        [
            [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])],
            [fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])],
        ]
    )
    legend_axis = fig.add_subplot(grid[2, :])
    for axis, driver, title in zip(axes.flat, drivers, titles, strict=True):
        for offset, seed in zip((-0.045, 0.0, 0.045), (17, 29, 43), strict=True):
            subset = data.loc[
                (data["driver"] == driver) & (data["seed"] == seed)
            ].sort_values("lag_months")
            x = subset["lag_months"].to_numpy(float) + offset
            y = subset["mean_weight"].to_numpy(float)
            lower = y - subset["ci95_lower"].to_numpy(float)
            upper = subset["ci95_upper"].to_numpy(float) - y
            axis.errorbar(
                x,
                y,
                yerr=np.vstack([lower, upper]),
                color=SEED_COLORS[seed],
                marker=SEED_MARKERS[seed],
                linestyle=SEED_LINESTYLES[seed],
                capsize=2.0,
                linewidth=1.0,
                label=f"Seed {seed}",
            )
        axis.axhline(1.0 / 3.0, color=NEUTRAL_COLOR, linestyle="--", linewidth=0.7)
        axis.set_title(title)
        axis.set_xticks([0, 1, 2])
        axis.grid(axis="y", color="#E7E7E7", linewidth=0.55)
    for axis in axes[-1, :]:
        axis.set_xlabel("Candidate lag (months)")
    for axis in axes[:, 0]:
        axis.set_ylabel("Attention weight")
    handles = [
        Line2D(
            [0],
            [0],
            color=SEED_COLORS[seed],
            marker=SEED_MARKERS[seed],
            linestyle=SEED_LINESTYLES[seed],
            label=f"Seed {seed}",
        )
        for seed in (17, 29, 43)
    ]
    handles.append(Line2D([0], [0], color=NEUTRAL_COLOR, linestyle="--", label="Uniform 1/3"))
    legend_axis.legend(handles=handles, ncol=4, loc="center")
    legend_axis.axis("off")
    add_panel_labels(axes.flat)
    return export_figure_bundle(
        fig,
        output_dir / "figures" / "figS04_lag_attention_multiseed",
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
