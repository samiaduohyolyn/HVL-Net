"""Full-IM historical-range enrichment curves with spatial-block intervals."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot.publication_figure_common import DEFAULT_OUTPUT_DIR, SEED_COLORS, SEED_MARKERS, SEED_LINESTYLES
from plot.publication_utils import export_figure_bundle, setup_publication_style
from scripts.analyze_im_historical_enrichment import SEEDS, STEM, analyze


def draw(output_dir: Path, preview_dpi: int, publication_dpi: int) -> dict[str, object]:
    table = analyze(output_dir)
    primary = table.loc[table.block_km.eq(100)].copy()
    fig, axis = plt.subplots(figsize=(7.2, 3.35), gridspec_kw={"left": .115, "right": .97, "bottom": .19, "top": .85})
    for seed in SEEDS:
        data = primary.loc[primary.model_seed.eq(seed)].sort_values("top_fraction_requested")
        x = data.top_fraction_requested.to_numpy() * 100
        y = data.enrichment_ratio.to_numpy()
        interval = np.vstack([y - data.enrichment_ci95_lower.to_numpy(), data.enrichment_ci95_upper.to_numpy() - y])
        axis.errorbar(x, y, yerr=interval, color=SEED_COLORS[seed], marker=SEED_MARKERS[seed],
                      linestyle=SEED_LINESTYLES[seed], linewidth=1.65, markersize=5.5,
                      elinewidth=1.05, capsize=3.5, capthick=1.05, label=f"Seed {seed}", zorder=3)
    axis.axhline(1, color="#59616B", linestyle=(0, (4, 3)), linewidth=1, zorder=1)
    axis.text(20.9, 1.025, "$E=1$", ha="right", va="bottom", color="#59616B", fontsize=7)
    axis.set_xlim(4, 21)
    axis.set_ylim(.9, float(primary.enrichment_ci95_upper.max()) + .15)
    axis.set_xticks([5, 10, 20])
    axis.set_xlabel("High-probability area fraction (%)")
    axis.set_ylabel("Historical-range enrichment")
    axis.yaxis.grid(True, color="#E8EBEE", linewidth=.55)
    axis.set_axisbelow(True)
    fig.legend(*axis.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.54, .98),
               ncol=3, columnspacing=2.0, handlelength=2.6, fontsize=7.5)
    record = export_figure_bundle(fig, output_dir / "figures" / STEM,
                                 preview_dpi=preview_dpi, publication_dpi=publication_dpi)
    record["source_data"] = str((output_dir / "source_data" / f"{STEM}.csv").relative_to(PROJECT_ROOT))
    record["analysis_metadata"] = str((output_dir / "source_data" / f"{STEM}.json").relative_to(PROJECT_ROOT))
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--preview-dpi", type=int, default=300)
    parser.add_argument("--publication-dpi", type=int, default=600)
    args = parser.parse_args()
    setup_publication_style()
    output = args.output_dir.resolve()
    notes = output / "figure_notes"
    notes.mkdir(parents=True, exist_ok=True)
    (notes / f"{STEM}_contract.md").write_text(
        "# Full-IM historical enrichment figure\n\n"
        "Conclusion: quantify historical-range concentration across three frozen model seeds and upper-tail area fractions on a shared full-IM task domain.\n"
        "Archetype: single quantitative line chart. X: top 5/10/20% area; Y: historical-range enrichment; seed-specific lines and markers; 95% percentile spatial-block bootstrap error bars; E=1 reference.\n"
        "Python/matplotlib only. 183 mm width, editable SVG/PDF, 300 dpi PNG, 600 dpi TIFF. No headline or numerical footer.\n"
        "Source statistic: whole-domain ratio; common 1.5 km equal-area grid and supported non-built domain; seeds 17/29/43; 100 km square blocks and 5,000 resamples; 50/150 km sensitivity retained as source data. One frozen map per seed; grid cells are not independent replicates.\n"
        "Historical evidence is a forest-grassland-subtype diagnostic; excluded from training, positive labels, clean score and model selection.\n", encoding="utf-8")
    result = draw(output, args.preview_dpi, args.publication_dpi)
    (notes / f"{STEM}_manifest.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
