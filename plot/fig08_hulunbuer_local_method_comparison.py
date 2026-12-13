"""Draw Fig. 8: local Hulunbuer probability-map comparison for all methods."""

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
    METHOD_MAPS,
    MODEL_COLOR,
    load_probability_display,
    parse_figure_args,
)
from plot.publication_utils import export_figure_bundle, setup_publication_style, write_source_data


COMPARISON_TOP_FRACTION = 0.10


def draw(output_dir: Path, preview_dpi: int, publication_dpi: int) -> dict[str, object]:
    boundary = PROJECT_ROOT / "data" / "boundary" / "hulunbeier.geojson"
    maps = []
    stats: list[dict[str, object]] = []
    for method, family, path in METHOD_MAPS:
        display, record = load_probability_display(
            path,
            boundary_path=boundary,
            max_dimension=1800,
            crop_to_boundary=True,
        )
        maps.append((method, family, display))
        stats.append({"method": method, "family": family, "region": "Hulunbuer", **record})

    shapes = {tuple(display.shape) for _, _, display in maps}
    if len(shapes) != 1:
        raise ValueError(f"Local comparison maps do not share one display grid: {sorted(shapes)}")
    fig = plt.figure(figsize=(7.16, 3.55), constrained_layout=True)
    grid = fig.add_gridspec(3, 5, height_ratios=(1.0, 1.0, 0.12))
    axes = [fig.add_subplot(grid[row, column]) for row in range(2) for column in range(5)]
    legend_axis = fig.add_subplot(grid[2, :])
    fig.set_constrained_layout_pads(w_pad=0.018, h_pad=0.012, wspace=0.025, hspace=0.02)
    cmap = probability_colormap(masked_color="white")
    artist = None
    for index, (axis, (method, family, display)) in enumerate(zip(axes, maps, strict=True)):
        artist = axis.imshow(display, cmap=cmap, vmin=0.0, vmax=1.0, interpolation="nearest", rasterized=True)
        overlay, threshold = high_probability_overlay(
            display,
            fraction=COMPARISON_TOP_FRACTION,
        )
        axis.imshow(overlay, interpolation="nearest", rasterized=True)
        stats[index]["top10_threshold"] = threshold
        proposed = family == "proposed"
        axis.set_title(
            method,
            color=MODEL_COLOR if proposed else "#222222",
            fontweight="bold" if proposed else "normal",
            pad=2.5,
        )
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_anchor("S" if index < 5 else "N")
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(1.15 if proposed else 0.45)
            spine.set_edgecolor(MODEL_COLOR if proposed else "#BBBBBB")
        axis.text(
            0.02,
            0.97,
            f"({chr(97 + index)})",
            transform=axis.transAxes,
            va="top",
            ha="left",
            fontsize=7.5,
            fontweight="bold",
            color="#222222",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 0.6},
        )
    if artist is None:
        raise ValueError("No Hulunbuer comparison maps loaded.")
    colorbar = fig.colorbar(artist, ax=axes, orientation="horizontal", fraction=0.045, pad=0.020, aspect=45)
    colorbar.set_label("Raw generalized ecological transition-zone probability (fixed [0,1] scale)")
    colorbar.set_ticks([0.0, 0.5, 1.0])
    legend_axis.legend(
        handles=[Patch(facecolor=HIGH_TAIL_COLOR, edgecolor="none", alpha=0.72)],
        labels=[f"Within-method top {COMPARISON_TOP_FRACTION * 100:.0f}% in Hulunbuer"],
        loc="center",
        frameon=False,
        fontsize=6.5,
    )
    legend_axis.axis("off")
    write_source_data(pd.DataFrame(stats), output_dir / "source_data" / "fig08_hulunbuer_local_method_comparison.csv")
    return export_figure_bundle(
        fig,
        output_dir / "figures" / "fig08_Hulunbuer_local_method_comparison",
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
