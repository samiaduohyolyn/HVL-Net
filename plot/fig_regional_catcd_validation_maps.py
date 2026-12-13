"""Draw one region's frozen probability and visible low-cover CATCD map."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np

from plot.regional_validation_common import CATCD_GAMMA, CATCD_NORM, CATCD_TICKS, KINDS, catcd_colormap, finish_figure, load_region, probability_panel, top10_overlay
from plot.publication_figure_common import parse_figure_args
from plot.publication_utils import setup_publication_style


def draw(output_dir: Path, preview_dpi: int, publication_dpi: int, *, region: str = "hulunbeier") -> dict[str, object]:
    spatial = load_region(region)
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 4.65), gridspec_kw={"left": .08, "right": .98, "bottom": .31, "top": .85, "wspace": .25})
    probability = probability_panel(axes[0], spatial)
    catcd = axes[1].imshow(spatial["catcd"], extent=spatial["extent"], origin="upper", cmap=catcd_colormap(),
                          norm=CATCD_NORM, interpolation="nearest", rasterized=True)
    top10_overlay(axes[1], spatial, ~np.ma.getmaskarray(spatial["catcd"]))
    axes[1].set_title("CATCD 2025 tree cover · 30 m source", fontsize=8)
    for axis, image, ticks, label in ((axes[0], probability, [0, .25, .5, .75, 1], "Raw probability (fixed [0,1])"),
                                      (axes[1], catcd, CATCD_TICKS, f"Tree cover (%) · power display, γ={CATCD_GAMMA:g}")):
        bar = fig.colorbar(image, ax=axis, orientation="horizontal", fraction=.06, pad=.14)
        bar.set_ticks(ticks)
        bar.ax.tick_params(labelsize=6)
        bar.set_label(label, fontsize=6.7)
    return finish_figure(fig, axes, spatial, KINDS[1], output_dir, preview_dpi, publication_dpi)


if __name__ == "__main__":
    args = parse_figure_args(__doc__ or "")
    setup_publication_style()
    print(draw(args.output_dir.resolve(), args.preview_dpi, args.publication_dpi)["files"]["png"])
