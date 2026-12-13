"""Draw one region's frozen probability and integrated historical range."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from plot.regional_validation_common import HISTORICAL_COLOR, KINDS, finish_figure, load_region, probability_panel, top10_overlay
from plot.publication_figure_common import parse_figure_args
from plot.publication_utils import setup_publication_style


def draw(output_dir: Path, preview_dpi: int, publication_dpi: int, *, region: str = "hulunbeier") -> dict[str, object]:
    spatial = load_region(region)
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 4.65), gridspec_kw={"left": .08, "right": .98, "bottom": .31, "top": .85, "wspace": .25})
    image = probability_panel(axes[0], spatial)
    colorbar = fig.colorbar(image, ax=axes[0], orientation="horizontal", fraction=.06, pad=.14)
    colorbar.set_ticks([0, .25, .5, .75, 1])
    colorbar.set_label("Raw probability (fixed [0,1])", fontsize=6.7)
    categories = spatial["historical"].astype("uint8")
    axes[1].imshow(np.ma.array(categories, mask=~spatial["inside"]), extent=spatial["extent"], origin="upper",
                   cmap=ListedColormap(["#E2E2E2", HISTORICAL_COLOR]).with_extremes(bad="white"),
                   vmin=0, vmax=1, interpolation="nearest", rasterized=True)
    top10_overlay(axes[1], spatial)
    axes[1].set_title("Historical range · 1990–2020", fontsize=8)
    axes[1].legend(handles=[Patch(facecolor=HISTORICAL_COLOR, label="Forest–grassland range"),
                           Patch(facecolor="#E2E2E2", label="Outside historical range")],
                   loc="upper center", bbox_to_anchor=(.5, -.22), fontsize=6.4)
    return finish_figure(fig, axes, spatial, KINDS[0], output_dir, preview_dpi, publication_dpi)


if __name__ == "__main__":
    args = parse_figure_args(__doc__ or "")
    setup_publication_style()
    print(draw(args.output_dir.resolve(), args.preview_dpi, args.publication_dpi)["files"]["png"])
