"""Draw Fig. 6: 2025 cross-region probability maps from frozen HVL-Net."""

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
from matplotlib.patches import Patch

from plot.plot_colormaps import (
    DEFAULT_HIGH_TAIL_FRACTION,
    HIGH_TAIL_COLOR,
    high_probability_overlay,
    probability_colormap,
)
from plot.publication_figure_common import (
    GENERALIZATION_ROOT,
    MODEL_COLOR,
    MODEL_GROUP,
    MODEL_NAME,
    PROCESS_ROOT,
    load_probability_display,
    parse_figure_args,
)
from plot.publication_utils import export_figure_bundle, setup_publication_style, write_source_data


REGIONAL_PATHS = (
    ("IM", PROCESS_ROOT / MODEL_GROUP / "seed_17" / "final_test" / "predictions" / "IM_2025_boundary_prob.tif"),
    ("XJ", GENERALIZATION_ROOT / "IM_to_XJ" / "seed_17" / "final_test" / "predictions" / "XJ_2025_boundary_prob.tif"),
    ("GX", GENERALIZATION_ROOT / "IM_to_GX" / "seed_17" / "final_test" / "predictions" / "GX_2025_boundary_prob.tif"),
    ("QH", GENERALIZATION_ROOT / "IM_to_QH" / "seed_17" / "final_test" / "predictions" / "QH_2025_boundary_prob.tif"),
)


def draw(
    output_dir: Path,
    preview_dpi: int,
    publication_dpi: int,
    *,
    single_column: bool = False,
) -> dict[str, object]:
    maps = []
    stats: list[dict[str, object]] = []
    for region, path in REGIONAL_PATHS:
        display, record = load_probability_display(path, max_dimension=1100)
        maps.append((region, display))
        stats.append({"model": MODEL_NAME, "region": region, **record})
    if single_column:
        fig = plt.figure(figsize=(3.50, 4.55))
        grid = fig.add_gridspec(2, 2, left=.018, right=.982, bottom=.185, top=.925,
                                wspace=.018, hspace=.055)
        axes_grid = np.asarray([[fig.add_subplot(grid[row, col]) for col in range(2)] for row in range(2)])
    else:
        fig, axes_grid = plt.subplots(2, 2, figsize=(7.16, 5.0), constrained_layout=True)
    axes = axes_grid.ravel()
    cmap = probability_colormap(masked_color="white")
    artist = None
    for index, (axis, (region, display)) in enumerate(zip(axes, maps, strict=True)):
        artist = axis.imshow(display, cmap=cmap, vmin=0.0, vmax=1.0, interpolation="nearest", rasterized=True)
        overlay, threshold = high_probability_overlay(display)
        axis.imshow(overlay, interpolation="nearest", rasterized=True)
        stats[index]["top05_threshold"] = threshold
        axis.set_title(f"{MODEL_NAME} · {region} (2025)", color=MODEL_COLOR, fontweight="bold",
                       fontsize=6.8 if single_column else plt.rcParams["axes.titlesize"])
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_box_aspect(0.68)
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
            fontsize=6.0 if single_column else 8.0,
            fontweight="bold",
            color="#222222",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 0.6},
        )
    if artist is None:
        raise ValueError("No regional maps loaded.")
    if single_column:
        color_axis = fig.add_axes((.055, .070, .890, .035))
        colorbar = fig.colorbar(artist, cax=color_axis, orientation="horizontal")
    else:
        colorbar = fig.colorbar(artist, ax=axes, orientation="horizontal", fraction=0.055, pad=0.035, aspect=40)
    colorbar.set_label("Raw generalized ecological transition-zone probability (fixed [0,1] scale)",
                       fontsize=5.4 if single_column else plt.rcParams["axes.labelsize"], labelpad=1)
    colorbar.set_ticks([0.0, 0.5, 1.0])
    fig.legend(
        handles=[Patch(facecolor=HIGH_TAIL_COLOR, edgecolor="none", alpha=0.72)],
        labels=[f"Within-region top {DEFAULT_HIGH_TAIL_FRACTION * 100:.0f}%"],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.125 if single_column else 0.005),
        frameon=False,
        fontsize=5.2 if single_column else 6.5,
        handlelength=1.0,
    )
    write_source_data(pd.DataFrame(stats), output_dir / "source_data" / "fig06_cross_region_map_summary.csv")
    return export_figure_bundle(
        fig,
        output_dir / "figures" / "fig06_cross_region_probability_maps",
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
