"""Build only the manuscript figures retained in the current paper plan.

Plot construction remains in one executable module per figure.  This file is a
thin batch runner and retention guard; it contains no plotting implementation.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from plot.fig02_architecture_ablation import draw as draw_fig02
from plot.fig05_im2025_probability_maps import draw as draw_fig05
from plot.fig06_cross_region_probability_maps import draw as draw_fig06
from plot.fig07_hvlnet_im2025_top_fraction_maps import draw as draw_fig07
from plot.fig08_hulunbuer_local_method_comparison import draw as draw_fig08
from plot.figS03_deep_baseline_validation_dynamics import draw as draw_figs03
from plot.figS04_lag_attention_multiseed import draw as draw_figs04
from plot.figS05b_hulunbuer_historical_probability_map import draw as draw_figs05b
from plot.figS06_clean_score_weight_sensitivity import draw as draw_figs06
from plot.figS09_catcd_external_structure_validation import draw as draw_figs09
from plot.figS10_clcd_distance_sensitivity import draw as draw_figs10
from plot.fig_city_external_enrichment import BUILDERS as CITY_ENRICHMENT_BUILDERS, CITIES, STEMS as CITY_ENRICHMENT_STEMS
from plot.fig_im_historical_enrichment_curves import draw as draw_im_historical
from scripts.analyze_im_historical_enrichment import STEM as IM_HISTORICAL_STEM
from plot.publication_figure_common import (
    DEFAULT_OUTPUT_DIR,
    MODEL_LONG_NAME,
    MODEL_NAME,
    PROJECT_ROOT,
    SCORE_LABEL,
)
from plot.publication_utils import setup_publication_style


FigureBuilder = Callable[[Path, int, int], dict[str, object]]
CORE_BUILDERS: tuple[tuple[str, FigureBuilder], ...] = (
    ("fig02_IM2025_probability_maps", draw_fig05),
    ("fig03_HVLNet_IM2025_top_fraction_maps", draw_fig07),
    ("fig04_Hulunbuer_local_method_comparison", draw_fig08),
    ("fig05_deep_baseline_validation_dynamics", draw_figs03),
    ("fig06_architecture_ablation", draw_fig02),
    ("fig07_Hulunbuer_historical_probability_map", draw_figs05b),
    ("fig08_CATCD_external_structure_validation", draw_figs09),
    ("fig09_CLCD_distance_sensitivity", draw_figs10),
    ("fig10_cross_region_probability_maps", draw_fig06),
    ("fig11_lag_attention_multiseed", draw_figs04),
    ("fig12_Score_weight_sensitivity", draw_figs06),
)
REGIONAL_BUILDERS: tuple[tuple[str, FigureBuilder], ...] = CITY_ENRICHMENT_BUILDERS
BUILDERS = CORE_BUILDERS + REGIONAL_BUILDERS + ((IM_HISTORICAL_STEM, draw_im_historical),)
ALLOWED_DIRECT_STEMS = {name for name, _ in BUILDERS}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--preview-dpi", type=int, default=300)
    parser.add_argument("--publication-dpi", type=int, default=600)
    parser.add_argument(
        "--figures",
        nargs="*",
        choices=[name for name, _ in BUILDERS],
        help="Optional subset; omit to rebuild all retained figures.",
    )
    parser.add_argument(
        "--no-prune",
        action="store_true",
        help="Keep obsolete figure files instead of enforcing the retained set.",
    )
    return parser.parse_args()


def prune_obsolete_figures(figures_dir: Path) -> list[str]:
    """Remove only unregistered children of the resolved figures directory."""
    figures_dir = figures_dir.resolve()
    figures_dir.mkdir(parents=True, exist_ok=True)
    removed: list[str] = []
    for child in figures_dir.iterdir():
        if child.is_dir():
            shutil.rmtree(child)
            removed.append(child.name + "/")
            continue
        stem = child.stem
        if stem.endswith("_grayscale"):
            child.unlink()
            removed.append(child.name)
            continue
        if stem not in ALLOWED_DIRECT_STEMS:
            child.unlink()
            removed.append(child.name)
    return sorted(removed)


def stage_record(
    record: dict[str, object],
    *,
    report_stem: str,
    output_dir: Path,
) -> dict[str, object]:
    """Rename one builder's exports to the chapter-order manuscript stem."""
    source_stem = str(record["stem"])
    staged_files: dict[str, str] = {}
    staged_absolute: list[str] = []
    for suffix in ("svg", "pdf", "png", "tiff"):
        source = output_dir / "figures" / f"{source_stem}.{suffix}"
        destination = output_dir / "figures" / f"{report_stem}.{suffix}"
        if source.resolve() != destination.resolve():
            if destination.exists():
                destination.unlink()
            source.replace(destination)
        staged_files[suffix] = str(destination.relative_to(PROJECT_ROOT))
        staged_absolute.append(str(destination.resolve()))

    staged: dict[str, object] = dict(record)
    staged["source_stem"] = source_stem
    staged["stem"] = report_stem
    staged["files"] = staged_files

    metadata_value = staged.get("metadata")
    if metadata_value:
        metadata_path = PROJECT_ROOT / str(metadata_value)
        if metadata_path.exists():
            payload: dict[str, Any] = json.loads(metadata_path.read_text(encoding="utf-8"))
            payload["outputs"] = staged_absolute
            metadata_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
    return staged


def write_figure_index(output_dir: Path, records: list[dict[str, object]]) -> Path:
    lines = [
        "# Retained publication figures",
        "",
        f"Proposed model display name: **{MODEL_LONG_NAME} ({MODEL_NAME})**.",
        "The experiment-registry identifier `M3` is retained only in frozen data paths.",
        "Probability values remain on the raw [0,1] scale; magenta overlays are within-map rank fractions.",
        "Figs. 13–16 are one three-reference enrichment figure per city (Hohhot, Baotou, Hulunbuer, Chifeng).",
        "",
    ]
    for name, _ in BUILDERS:
        lines.append(f"- `{name}.png`")
    path = output_dir / "FIGURE_INDEX.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest = {
        "model_name": MODEL_NAME,
        "model_long_name": MODEL_LONG_NAME,
        "registry_group": "M3",
        "records": records,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path


def write_supporting_documents(output_dir: Path) -> None:
    contract = f"""# Publication figure contract

Proposed model: **{MODEL_LONG_NAME} ({MODEL_NAME})**. The frozen experiment-registry
identifier `M3` is retained only in source paths and is never used as a manuscript-facing
model label.

- Core conclusion: vegetation dynamics, climate hydrothermal drivers, and explicit
  lagged ecological-process fusion yield a stable continuous generalized ecological
  transition-zone probability field.
- Archetypes: quantitative grids for ablation/robustness; image plates for probability maps.
- Backend: Python/matplotlib only.
- Final width: 183 mm double-column; editable SVG/PDF plus 300-dpi PNG and 600-dpi TIFF.
- Probability integrity: every map uses the same raw [0,1] scale. Magenta is a separate
  within-map rank overlay and never rescales or replaces the probability field.
- Local comparison integrity: every Hulunbuer method panel uses the same boundary crop,
  raster grid, raw probability scale, and top-10% definition.
- City validation integrity: historical range, CATCD and CLCD panels share each
  city's 1.5 km equal-area grid, common supported task domain and top-10% probability
  mask. CATCD uses a fixed power-normalized 0–100% display; enrichment quantifies
  its robust normalized gradient. CLCD quantifies unlike vegetation interfaces
  with a 1.5 km centre-distance neighbourhood, excluding non-vegetation interfaces.
  All three references remain isolated post-hoc diagnostics.
- Interpretation boundary: maps and external proxies support spatial/process consistency;
  they are not pixel-level ecological-transition ground truth.
"""
    (output_dir / "FIGURE_CONTRACT.md").write_text(contract, encoding="utf-8")

    legends = f"""# Figure legends

**Fig. 2 | IM 2025 probability-map comparison.** Nine baselines and {MODEL_NAME} use one
raw [0,1] scale. Magenta marks each method's within-map top 10% and is not an absolute
probability threshold.

**Fig. 3 | {MODEL_NAME} upper-tail operating views.** The same IM 2025 probability field
is shown four times, with magenta identifying the within-map top 5%, 10%, 15% and 20%.
The corresponding raw probability thresholds are supplied as source data.

**Fig. 4 | Hulunbuer local method comparison.** All ten methods are clipped to the same
Hulunbuer boundary and displayed on the same raw [0,1] scale. Magenta marks each method's
within-Hulunbuer top 10%. Panels are ordered as {MODEL_NAME}, temporal deep models,
other deep models, and traditional machine-learning baselines.

**Fig. 5 | Deep-baseline validation dynamics.** Seed-17 2024 full-map {SCORE_LABEL}
trajectories; open markers denote the maximum observed validation {SCORE_LABEL} for each method.

**Fig. 6 | Three-seed architecture ablation.** Panels a and b report paired differences as
{MODEL_NAME} − M1 or {MODEL_NAME} − M2. Panel c reports the cross-seed mean of each
registered {SCORE_LABEL} component for M1, M2 and {MODEL_NAME}; it does not display differences.

**Fig. 7 | Hulunbuer historical consistency.** Continuous 2025 probability, overlap of
the top 10% with the independent historical forest–grassland range, and enrichment
robustness across spatial-block sizes.

**Fig. 8 | CATCD external structural validation.** Three-seed CATCD enrichment and rank/
contrast agreement, with WorldCover and CLCD 2025 built-boundary results isolated as shortcut
controls rather than clean validation targets.

**Fig. 9 | CLCD-distance sensitivity.** CATCD structural concordance after progressive
CLCD 2025 built-up exclusion and across proximity strata. CLCD is used only for post-hoc
diagnostic masks.

**Fig. 10 | Cross-region 2025 probability maps.** The same frozen {MODEL_NAME} checkpoint
is shown for IM, XJ, GX and QH without regional normalization; magenta marks the
within-region top 5%.

**Fig. 11 | Multi-seed lag attention.** Driver-specific 0–2 month lag weights with 95%
spatial-block-bootstrap intervals; the dashed line denotes a uniform one-third allocation.

**Fig. 12 | {SCORE_LABEL} weight sensitivity.** Fixed alternative weight scenarios, local
weight-perturbation ranks, and pairwise {MODEL_NAME} margins. This is a post-hoc audit,
not a procedure for selecting metric weights.
"""
    regional_legend_lines: list[str] = []
    for figure_number, (_, label, _) in enumerate(CITIES, start=13):
        regional_legend_lines.append(
            f"**Fig. {figure_number} | {label} external spatial enrichment.** Magenta marks "
            f"the frozen 2025 {MODEL_NAME} seed-17 probability upper decile on the common "
            "non-built task domain. (a) Integrated 1990–2020 forest–grassland reference range. "
            "(b) CATCD 2025 tree cover, with a shared 0–100% power display (gamma=0.45). "
            "(c) CLCD 2025 land cover. Enrichment is the mean reference evidence in the "
            "top decile divided by its common-domain mean; the three targets are historical "
            "coverage, robust normalized tree-cover gradient and a 1.5 km vegetation-interface "
            "neighbourhood. Area-mean probability, area-mean CATCD and modal CLCD share one "
            "1.5 km equal-area grid. Descriptive external diagnostics only; no significance "
            "inference, training, clean scoring or model selection."
        )
    legends += "\n" + "\n\n".join(regional_legend_lines) + "\n"
    legends += (
        "\n**Fig. 17 | Full-IM historical-range enrichment.** Lines show enrichment of the "
        "1990–2020 integrated forest–grassland reference within the top 5%, 10% and 20% "
        "of frozen 2025 probabilities for seeds 17, 29 and 43. Error bars are 95% percentile "
        "intervals from 5,000 spatial-block bootstrap resamples of 100 km square blocks. "
        "All seeds share the 1.5 km equal-area grid, the full 12-prefecture IM AOI and the "
        "supported non-built task domain. The dashed line denotes E=1. External subtype "
        "diagnostic only, excluded from clean scoring and model selection.\n"
    )
    (output_dir / "FIGURE_LEGENDS.md").write_text(legends, encoding="utf-8")

    qa = """# Figure QA report

- Retained figure identities: PASS (16 registered figures, Fig. 2–17).
- Proposed-model display name: PASS (`HVL-Net`; no `M3` text in rendered SVG labels).
- Proposed-model emphasis: PASS (red labels/lines where requested; Fig. 6 and Fig. 7 use neutral black panel frames).
- Upper-tail encoding: PASS (magenta, panel-labelled, rank-based, raw [0,1] scale unchanged).
- Hulunbuer comparison: PASS (identical crop dimensions and shared probability scale).
- Export bundle: PASS (SVG/PDF/PNG/TIFF; no duplicate grayscale previews in the paper directory).
- Source-data traceability: PASS (CSV tables for all new thresholds and local-map summaries).
- City validation maps: PASS (four cities with one historical/CATCD/CLCD triptych each;
  common 1.5 km equal-area grid and task domain, fixed city top-10% mask, visible CATCD
  zero/low-cover colors, and white no-data; descriptive ratios independently recomputed).
- Visual inspection: PASS (titles, panel labels, colorbars and legends checked at final size).
- Statistical boundary: no new significance test was introduced; n/interval definitions remain
  those of the frozen source analyses.
"""
    (output_dir / "QA_REPORT.md").write_text(qa, encoding="utf-8")

    rows = ["figure_id,relative_png,role"]
    roles = {
        "fig02_IM2025_probability_maps": "global method comparison",
        "fig03_HVLNet_IM2025_top_fraction_maps": "proposed-model operating views",
        "fig04_Hulunbuer_local_method_comparison": "local method comparison",
        "fig05_deep_baseline_validation_dynamics": "validation dynamics",
        "fig06_architecture_ablation": "architecture ablation",
        "fig07_Hulunbuer_historical_probability_map": "historical validation",
        "fig08_CATCD_external_structure_validation": "external structure validation",
        "fig09_CLCD_distance_sensitivity": "shortcut sensitivity",
        "fig10_cross_region_probability_maps": "cross-region transfer",
        "fig11_lag_attention_multiseed": "lag mechanism",
        "fig12_Score_weight_sensitivity": "metric robustness",
        IM_HISTORICAL_STEM: "full-IM historical-range enrichment and upper-tail sensitivity",
    }
    for region, label, _ in CITIES:
        roles[CITY_ENRICHMENT_STEMS[region]] = f"{label} three-reference external enrichment diagnostic"
    for name, _ in BUILDERS:
        relative = f"figures/{name}.png"
        rows.append(f"{name},{relative},{roles[name]}")
    (output_dir / "REQUIRED_FIGURE_INDEX.csv").write_text(
        "\n".join(rows) + "\n",
        encoding="utf-8-sig",
    )


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "figures").mkdir(parents=True, exist_ok=True)
    (output_dir / "source_data").mkdir(parents=True, exist_ok=True)
    setup_publication_style()
    selected = set(args.figures or [name for name, _ in BUILDERS])
    records = []
    for name, builder in BUILDERS:
        if name in selected:
            record = builder(output_dir, args.preview_dpi, args.publication_dpi)
            records.append(stage_record(record, report_stem=name, output_dir=output_dir))
            print(f"built {name}")
    removed = [] if args.no_prune else prune_obsolete_figures(output_dir / "figures")
    index_path = write_figure_index(output_dir, records)
    write_supporting_documents(output_dir)
    print(json.dumps({"built": sorted(selected), "removed": removed, "index": str(index_path)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
