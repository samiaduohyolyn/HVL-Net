"""One three-panel external enrichment map per city, from frozen inputs."""

from __future__ import annotations

import argparse
import json
import sys
from functools import partial
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from pyproj import Transformer

from plot.publication_figure_common import DEFAULT_OUTPUT_DIR, MODEL_NAME
from plot.publication_utils import export_figure_bundle, setup_publication_style, write_source_data
from plot.regional_validation_common import (
    CATCD_NORM, CATCD_TICKS, CLCD_COLORS, CLCD_LABELS, HISTORICAL_COLOR,
    catcd_colormap, style_map,
)
from scripts.analyze_city_external_enrichment import CITIES, CRS, analyze_city

STEMS = {region: f"fig{13 + index:02d}_{label}_external_enrichment_triptych"
         for index, (region, label, _) in enumerate(CITIES)}
TOP_COLOR = "#C218B8"


def _edges(metadata: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    a, _, c, _, e, f = metadata["transform"]
    height, width = metadata["shape"]
    x = c + np.arange(width + 1) * a
    y = f + np.arange(height + 1) * e
    transformer = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)
    longitude, _ = transformer.transform(x, np.full_like(x, y.mean()))
    _, latitude = transformer.transform(np.full_like(y, x.mean()), y)
    return longitude, latitude


def draw(
    output_dir: Path,
    preview_dpi: int,
    publication_dpi: int,
    *,
    region: str = "huhehaote",
    single_column: bool = False,
) -> dict[str, object]:
    metadata = analyze_city(region, output_dir)
    label = metadata["city"]
    stem = STEMS[region]
    with np.load(output_dir / "source_data" / f"{label}_external_enrichment_1500m.npz") as data:
        arrays = {key: data[key] for key in data.files}
    valid, top = arrays["valid"], arrays["top10"]
    longitude, latitude = _edges(metadata)
    boundary = gpd.read_file(PROJECT_ROOT / metadata["sources"]["boundary"]).to_crs(4326)
    spatial = {"boundary": boundary, "bounds": tuple(boundary.total_bounds)}
    if single_column:
        # The three maps use almost the full single-column width.  The source
        # grid and all colour normalization remain identical to the main figure.
        fig = plt.figure(figsize=(3.50, 2.80))
        axes = [fig.add_axes((left, .285, .285, .57)) for left in (.035, .357, .679)]
        title_size, tick_size = 5.6, 4.8
    else:
        fig = plt.figure(figsize=(7.2, 3.35))
        axes = [fig.add_axes((left, .255, .267, .60)) for left in (.062, .373, .684)]
        title_size, tick_size = 7.8, 6.0
    titles = ("Historical forest–grassland", "CATCD 2025 tree cover", "CLCD 2025 land cover")
    cmap = ListedColormap(["#E3E7EB", HISTORICAL_COLOR]).with_extremes(bad="white")
    axes[0].pcolormesh(longitude, latitude, np.ma.array(arrays["historical"].astype(int), mask=~valid),
                       cmap=cmap, vmin=0, vmax=1, shading="flat", rasterized=True)
    cover = axes[1].pcolormesh(longitude, latitude, np.ma.array(arrays["catcd_cover"], mask=~valid),
                              cmap=catcd_colormap(), norm=CATCD_NORM, shading="flat", rasterized=True)
    class_cmap = ListedColormap([CLCD_COLORS[c] for c in CLCD_LABELS]).with_extremes(bad="white")
    axes[2].pcolormesh(longitude, latitude, np.ma.array(arrays["clcd"], mask=~valid),
                       cmap=class_cmap, norm=BoundaryNorm(np.arange(.5, 10.5), class_cmap.N),
                       shading="flat", rasterized=True)
    overlay = np.ma.array(np.ones(valid.shape), mask=~top)
    overlay_cmap = ListedColormap([TOP_COLOR])
    for index, axis in enumerate(axes):
        axis.pcolormesh(longitude, latitude, overlay, cmap=overlay_cmap, vmin=0, vmax=1,
                        shading="flat", alpha=.70, rasterized=True, zorder=4)
        style_map(axis, spatial, None, compact=single_column)
        axis.set_title(rf"$\mathbf{{({'abc'[index]})}}$ {titles[index]}", fontsize=title_size,
                       pad=3 if single_column else 8)
        axis.tick_params(labelsize=tick_size)
        if index:
            axis.tick_params(labelleft=False)
    axes[0].legend(handles=[Patch(facecolor=HISTORICAL_COLOR, label="1990–2020 integrated range"),
                           Patch(facecolor="#E3E7EB", label="Outside historical range")],
                   loc="upper center", bbox_to_anchor=(.5, -.12 if single_column else -.15),
                   fontsize=4.4 if single_column else 6, handlelength=1.0 if single_column else 1.2,
                   borderaxespad=0, labelspacing=.45)
    color_axis = fig.add_axes((.370, .165 if single_column else .162, .260 if single_column else .216, .022 if single_column else .025))
    bar = fig.colorbar(cover, cax=color_axis, orientation="horizontal")
    bar.set_ticks(CATCD_TICKS)
    bar.ax.tick_params(labelsize=4.4 if single_column else 5.8, length=2)
    bar.set_label("Tree cover (%) · shared power display", fontsize=4.8 if single_column else 6,
                  labelpad=2 if single_column else 3)
    present = [code for code in CLCD_LABELS if np.any(arrays["clcd"][valid] == code)]
    axes[2].legend(handles=[Patch(facecolor=CLCD_COLORS[code], label=CLCD_LABELS[code]) for code in present],
                   loc="upper center", bbox_to_anchor=(.5, -.12 if single_column else -.15),
                   fontsize=4.0 if single_column else 5.5, ncol=3,
                   handlelength=.9, columnspacing=.6, handletextpad=.3, borderaxespad=0, labelspacing=.4)
    fig.legend(handles=[Patch(facecolor=TOP_COLOR, alpha=.70,
                              label=f"{MODEL_NAME} 2025 top 10% · P ≥ {metadata['probability_threshold']:.3f}")],
               loc="upper center", bbox_to_anchor=(.5, .995),
               fontsize=5.4 if single_column else 7.1, handlelength=1.1 if single_column else 1.3)
    source = output_dir / "source_data" / f"{stem}.csv"
    write_source_data(pd.DataFrame(metadata["metrics"]), source)
    record = export_figure_bundle(fig, output_dir / "figures" / stem,
                                 preview_dpi=preview_dpi, publication_dpi=publication_dpi, raster_panel=True)
    record["source_data"] = str(source.relative_to(PROJECT_ROOT))
    record["analysis_metadata"] = str((output_dir / "source_data" / f"{label}_external_enrichment_1500m.json").relative_to(PROJECT_ROOT))
    record["display_arrays"] = str((output_dir / "source_data" / f"{label}_external_enrichment_1500m.npz").relative_to(PROJECT_ROOT))
    return record


BUILDERS = tuple((STEMS[region], partial(draw, region=region)) for region, _, _ in CITIES)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--preview-dpi", type=int, default=300)
    parser.add_argument("--publication-dpi", type=int, default=600)
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    setup_publication_style()
    records = []
    for _, builder in BUILDERS:
        record = builder(output_dir, args.preview_dpi, args.publication_dpi)
        records.append(record)
        print(f"Built {record['stem']}: {record['layout_issues']}", flush=True)
    notes = output_dir / "figure_notes"
    notes.mkdir(parents=True, exist_ok=True)
    (notes / "city_external_enrichment_manifest.json").write_text(
        json.dumps({"records": records}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (notes / "city_external_enrichment_contract.md").write_text(
        "# City external enrichment figures\n\n"
        "Conclusion: assess regional concentration of the frozen probability upper tail against three independent reference proxies, retaining city/reference differences.\n"
        "Archetype: three-panel image plate; enrichment statistics remain in source data and accompanying result text.\n"
        "Layout: no city-level headline, statistic cards or footer. Panel letters are inline with their subtitles; the upper-tail key and reference legends are retained.\n"
        "Panels: historical 1990–2020 forest–grassland range; CATCD 2025 continuous tree cover (gradient quantified); CLCD 2025 class map (vegetation-interface neighbourhood quantified).\n"
        "Python/matplotlib; 183 mm width; editable SVG/PDF; PNG 300 dpi; LZW TIFF 600 dpi. Same city AOI, equal-area grid, common domain and top-decile mask in all panels. White outside domain.\n"
        "Statistics: one already frozen M3 seed-17 map, descriptive ratios; cells are area units, not independent biological replicates. No error bars, hypothesis test or significance claim. These reference proxies do not establish ecological ground truth.\n"
        "CATCD visual normalization: fixed PowerNorm gamma=0.45, 0–100%; numeric enrichment uses robust normalized gradient, not displayed tree-cover colour. CLCD mode resampling, unlike vegetation-class interfaces only, 1.5 km centre-distance band; impervious/water/barren interfaces excluded.\n"
        "All references are isolated post-hoc diagnostics and do not enter training, labels, clean-score ranking or model selection.\n", encoding="utf-8")
    print(json.dumps(records, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
