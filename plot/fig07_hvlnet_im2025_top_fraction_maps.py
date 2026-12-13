"""Draw Fig. 7: HVL-Net IM 2025 top-5/10/15/20% probability overlays."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

from plot.plot_colormaps import HIGH_TAIL_COLOR, high_probability_overlay, probability_colormap
from plot.publication_figure_common import (
    MODEL_COLOR,
    MODEL_GROUP,
    MODEL_NAME,
    PROCESS_ROOT,
    load_probability_display,
    parse_figure_args,
)
from plot.publication_utils import export_figure_bundle, setup_publication_style, write_source_data


FRACTIONS = (0.05, 0.10, 0.15, 0.20)


def draw(output_dir: Path, preview_dpi: int, publication_dpi: int) -> dict[str, object]:
    path = PROCESS_ROOT / MODEL_GROUP / "seed_17" / "final_test" / "predictions" / "IM_2025_boundary_prob.tif"
    display, record = load_probability_display(path, max_dimension=1400)
    fig = plt.figure(figsize=(7.16, 5.35), constrained_layout=True)
    grid = fig.add_gridspec(3, 2, height_ratios=(1.0, 1.0, 0.10))
    axes = [
        fig.add_subplot(grid[0, 0]),
        fig.add_subplot(grid[0, 1]),
        fig.add_subplot(grid[1, 0]),
        fig.add_subplot(grid[1, 1]),
    ]
    legend_axis = fig.add_subplot(grid[2, :])
    cmap = probability_colormap(masked_color="white")
    thresholds = []
    artist = None
    for index, (axis, fraction) in enumerate(zip(axes, FRACTIONS, strict=True)):
        artist = axis.imshow(display, cmap=cmap, vmin=0.0, vmax=1.0, interpolation="nearest", rasterized=True)
        overlay, threshold = high_probability_overlay(
            display,
            fraction=fraction,
            color=HIGH_TAIL_COLOR,
            alpha=0.76,
        )
        axis.imshow(overlay, interpolation="nearest", rasterized=True)
        thresholds.append(
            {
                "model": MODEL_NAME,
                "year": 2025,
                "top_fraction": fraction,
                "top_percent": int(round(fraction * 100)),
                "probability_threshold": threshold,
                **record,
            }
        )
        axis.set_title(
            f"{MODEL_NAME} · top {fraction * 100:.0f}%",
            color=MODEL_COLOR,
            fontweight="bold",
        )
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.55)
            spine.set_edgecolor("#222222")
        axis.text(
            0.02,
            0.97,
            f"({chr(97 + index)})",
            transform=axis.transAxes,
            va="top",
            ha="left",
            fontsize=8.0,
            fontweight="bold",
            color="#222222",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 0.6},
        )
    if artist is None:
        raise ValueError("No HVL-Net probability map loaded.")
    colorbar = fig.colorbar(artist, ax=axes, orientation="horizontal", fraction=0.050, pad=0.025, aspect=40)
    colorbar.set_label("Raw generalized ecological transition-zone probability (fixed [0,1] scale)")
    colorbar.set_ticks([0.0, 0.5, 1.0])
    legend_axis.legend(
        handles=[Patch(facecolor=HIGH_TAIL_COLOR, edgecolor="none", alpha=0.76)],
        labels=["Selected within-map upper-tail area (panel-specific fraction)"],
        loc="center",
        frameon=False,
        fontsize=6.5,
    )
    legend_axis.axis("off")
    write_source_data(pd.DataFrame(thresholds), output_dir / "source_data" / "fig07_hvlnet_im2025_top_fraction_thresholds.csv")
    return export_figure_bundle(
        fig,
        output_dir / "figures" / "fig07_HVLNet_IM2025_top_fraction_maps",
        preview_dpi=preview_dpi,
        publication_dpi=publication_dpi,
        raster_panel=True,
    )


def main() -> None:
    args = parse_figure_args(__doc__ or "")
    setup_publication_style()
    record = draw(args.output_dir.resolve(), args.preview_dpi, args.publication_dpi)
    print(record["files"]["png"])


if __name__ == "__main__":
    main()
