"""Draw one region's frozen probability and isolated CLCD land-cover diagnostic."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

from plot.regional_validation_common import CLCD_COLORS, CLCD_LABELS, KINDS, finish_figure, load_region, probability_panel, top10_overlay
from plot.publication_figure_common import parse_figure_args
from plot.publication_utils import setup_publication_style


def draw(output_dir: Path, preview_dpi: int, publication_dpi: int, *, region: str = "hulunbeier") -> dict[str, object]:
    spatial = load_region(region)
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 4.65), gridspec_kw={"left": .08, "right": .98, "bottom": .31, "top": .85, "wspace": .25})
    image = probability_panel(axes[0], spatial)
    bar = fig.colorbar(image, ax=axes[0], orientation="horizontal", fraction=.06, pad=.14)
    bar.set_ticks([0, .25, .5, .75, 1])
    bar.set_label("Raw probability (fixed [0,1])", fontsize=6.7)
    cmap = ListedColormap([CLCD_COLORS[c] for c in CLCD_LABELS]).with_extremes(bad="white")
    axes[1].imshow(spatial["clcd"], extent=spatial["extent"], origin="upper", cmap=cmap,
                   norm=BoundaryNorm(np.arange(.5, 10.5), cmap.N), interpolation="nearest", rasterized=True)
    top10_overlay(axes[1], spatial, ~np.ma.getmaskarray(spatial["clcd"]))
    axes[1].set_title("CLCD 2025 · isolated LC diagnostic", fontsize=8)
    present = [c for c in CLCD_LABELS if np.any(spatial["clcd"].compressed() == c)]
    axes[1].legend(handles=[Patch(facecolor=CLCD_COLORS[c], edgecolor="#888888", linewidth=.3, label=CLCD_LABELS[c]) for c in present],
                   loc="upper center", bbox_to_anchor=(.5, -.22), ncol=3, fontsize=5.9,
                   handlelength=1, columnspacing=.8, handletextpad=.35)
    return finish_figure(fig, axes, spatial, KINDS[2], output_dir, preview_dpi, publication_dpi)


if __name__ == "__main__":
    args = parse_figure_args(__doc__ or "")
    setup_publication_style()
    print(draw(args.output_dir.resolve(), args.preview_dpi, args.publication_dpi)["files"]["png"])
