"""Draw Fig. S3: seed-17 validation dynamics for deep baselines and HVL-Net."""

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

from plot.publication_figure_common import (
    COMPARISON_ROOT,
    MODEL_COLOR,
    MODEL_GROUP,
    MODEL_NAME,
    PROCESS_ROOT,
    SCORE_LABEL,
    parse_figure_args,
    validation_curve_for_run,
)
from plot.publication_utils import export_figure_bundle, setup_publication_style, write_source_data


MODELS = (
    ("U-Net", COMPARISON_ROOT / "deep" / "unet_full"),
    ("SegFormer-B2", COMPARISON_ROOT / "deep" / "segformer_b2_full"),
    ("U-TAE", COMPARISON_ROOT / "deep" / "utae_full"),
    ("TSViT", COMPARISON_ROOT / "deep" / "tsvit_full"),
    ("VistaFormer", COMPARISON_ROOT / "deep" / "vistaformer_full"),
    ("UNetFormer", COMPARISON_ROOT / "deep" / "unetformer_full"),
    ("UNetMamba", COMPARISON_ROOT / "deep" / "unetmamba_full"),
    (MODEL_NAME, PROCESS_ROOT / MODEL_GROUP / "seed_17"),
)


def draw(output_dir: Path, preview_dpi: int, publication_dpi: int) -> dict[str, object]:
    rows = []
    for method, root in MODELS:
        curve = validation_curve_for_run(root)
        curve["method"] = method
        rows.append(curve)
    table = pd.concat(rows, ignore_index=True)
    write_source_data(table, output_dir / "source_data" / "figS03_baseline_validation_dynamics.csv")

    colors = {
        "U-Net": "#88CCEE",
        "SegFormer-B2": "#CC6677",
        "U-TAE": "#117733",
        "TSViT": "#AA4499",
        "VistaFormer": "#A87800",
        "UNetFormer": "#44AA99",
        "UNetMamba": "#7A7A7A",
        MODEL_NAME: MODEL_COLOR,
    }
    markers = {
        "U-Net": "o",
        "SegFormer-B2": "s",
        "U-TAE": "^",
        "TSViT": "v",
        "VistaFormer": "P",
        "UNetFormer": "X",
        "UNetMamba": "D",
        MODEL_NAME: "*",
    }
    styles = {
        "U-Net": "-",
        "SegFormer-B2": "--",
        "U-TAE": "-.",
        "TSViT": ":",
        "VistaFormer": "-",
        "UNetFormer": "--",
        "UNetMamba": ":",
        MODEL_NAME: "-",
    }
    fig = plt.figure(figsize=(7.16, 3.55), constrained_layout=True)
    grid = fig.add_gridspec(2, 1, height_ratios=(0.18, 1.0), hspace=0.02)
    legend_axis = fig.add_subplot(grid[0, 0])
    axis = fig.add_subplot(grid[1, 0])
    lines = []
    for method, _ in MODELS:
        curve = table.loc[table["method"] == method].sort_values("epoch")
        proposed = method == MODEL_NAME
        line, = axis.plot(
            curve["epoch"],
            curve["generalized_ecotone_clean_score"],
            color=colors[method],
            marker=markers[method],
            linestyle=styles[method],
            linewidth=2.2 if proposed else 1.15,
            markersize=5.2 if proposed else 3.2,
            markevery=2,
            alpha=1.0 if proposed else 0.92,
            label=method,
            zorder=4 if proposed else 2,
        )
        lines.append(line)
        best = curve.loc[curve["generalized_ecotone_clean_score"].idxmax()]
        axis.scatter(
            best["epoch"],
            best["generalized_ecotone_clean_score"],
            s=60 if proposed else 34,
            marker=markers[method],
            facecolor="white",
            edgecolor=colors[method],
            linewidth=1.4,
            zorder=5,
        )
    legend = legend_axis.legend(handles=lines, ncol=4, loc="center", columnspacing=1.4, handlelength=2.4)
    for text in legend.get_texts():
        if text.get_text() == MODEL_NAME:
            text.set_color(MODEL_COLOR)
            text.set_fontweight("bold")
    legend_axis.axis("off")
    axis.set_xlabel("Epoch")
    axis.set_ylabel(f"2024 full-map {SCORE_LABEL}")
    axis.set_title("Seed-17 validation trajectories; open symbols mark each method's maximum")
    axis.set_xlim(1, 16)
    axis.set_xticks([1, 4, 8, 12, 16])
    axis.set_ylim(0.0, max(0.43, float(table["generalized_ecotone_clean_score"].max()) * 1.08))
    axis.grid(axis="y", color="#E6E6E6", linewidth=0.55)
    return export_figure_bundle(
        fig,
        output_dir / "figures" / "figS03_deep_baseline_validation_dynamics",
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
