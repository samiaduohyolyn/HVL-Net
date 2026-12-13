"""Plot the two components highlighted in the historical-prior comparison.

Use the original evaluation records underlying the manuscript table. Morphology
records retain their original evaluation supports; this is stated in the caption
and exported source data. No metrics or model predictions are recomputed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
METHODS = ["DEF-Historical", *[f"HVL-Net seed {seed}" for seed in (17, 29, 43)]]
DISPLAY = ["DEF-Historical", *[f"HVL-Net (seed {seed})" for seed in (17, 29, 43)]]
COMPONENTS = {
    "P": "Numerical agreement",
    "H": "Multiscale morphology",
}


def load_records(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    if raw["method"].duplicated().any():
        raise ValueError("Evaluation methods must have unique records.")
    records = raw.set_index("method").loc[METHODS].copy()
    if not np.all(records["common_test_pixels"].to_numpy() == 6_097_969):
        raise ValueError("Records differ from the declared common evaluation domain.")
    scores = records[list(COMPONENTS)].to_numpy(dtype=float)
    if not (np.isfinite(scores).all() and ((0 <= scores) & (scores <= 1)).all()):
        raise ValueError("Component scores must be finite and between zero and one.")
    frozen = records.loc[METHODS[1:], "frozen_H"].to_numpy(dtype=float)
    if not np.allclose(scores[1:, 1], frozen, rtol=0, atol=1e-12):
        raise ValueError("Expected the original archived HVL-Net morphology records.")
    return records


def build_figure(records: pd.DataFrame, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7,
        "axes.labelsize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.linewidth": 0.6,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
    })
    # Quantitative comparison, 89 mm single-column width, two complementary panels.
    fig, axes = plt.subplots(2, 1, figsize=(89 / 25.4, 91 / 25.4), sharex=True)
    fig.subplots_adjust(left=0.30, right=0.975, top=0.865, bottom=0.13, hspace=0.92)
    summary = {}
    for panel, (key, name), ax in zip("ab", COMPONENTS.items(), axes):
        values = records[key].to_numpy(dtype=float)
        seeds = values[1:]
        difference = float(seeds.mean() - values[0])
        summary[name] = {
            "baseline": float(values[0]),
            "seed_mean": float(seeds.mean()),
            "seed_sample_sd": float(seeds.std(ddof=1)),
            "mean_difference": difference,
        }
        y = np.arange(len(values))[::-1]
        ax.barh(y, values, height=0.53,
                color=["#8B929B", "#BB4A50", "#BB4A50", "#BB4A50"],
                zorder=3, linewidth=0)
        ax.set_yticks(y, DISPLAY)
        ax.tick_params(axis="y", length=0, pad=5)
        ax.tick_params(axis="x", length=2.5, width=0.6, labelbottom=True)
        ax.set_ylim(-0.65, 3.65)
        ax.set_xlim(0, 1.15)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.50", "0.75", "1.00"])
        ax.grid(axis="x", color="#E8EAED", linewidth=0.55, zorder=0)
        ax.spines["bottom"].set_color("#9AA0A6")
        for row, value in zip(y, values):
            ax.text(value + 0.022, row, f"{value:.4f}", va="center", ha="left",
                    fontsize=6.7, color="#202124")
        ax.text(-0.43, 1.29, panel, transform=ax.transAxes,
                fontsize=9, fontweight="bold", va="bottom")
        ax.text(-0.31, 1.29, name, transform=ax.transAxes,
                fontsize=8, fontweight="bold", va="bottom")
        prefix = "Mean gain" if key == "P" else "Reported mean difference"
        ax.text(-0.31, 1.11, f"{prefix}: +{difference:.4f}",
                transform=ax.transAxes, fontsize=6.8, color="#565C65", va="bottom")
    axes[-1].set_xlabel("Component score (higher is better)", labelpad=5)

    stem = output / "def_historical_components"
    for suffix in ("pdf", "svg", "png", "tiff"):
        options = {"dpi": 600} if suffix in ("png", "tiff") else {}
        if suffix == "tiff":
            options["pil_kwargs"] = {"compression": "tiff_lzw"}
        fig.savefig(stem.with_suffix(f".{suffix}"), **options)
    plt.close(fig)

    source = pd.DataFrame({
        "method": METHODS,
        "numerical_agreement": records["P"].to_numpy(),
        "multiscale_morphology": records["H"].to_numpy(),
        "numerical_evaluation_pixels": records["common_test_pixels"].to_numpy(),
        "morphology_evaluation_support": [
            "common-domain final map",
            *["original frozen full-domain record, including window overlap"] * 3,
        ],
    })
    source.to_csv(output / "def_historical_components_source.csv", index=False)
    (output / "def_historical_components_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=ROOT / "artifacts/validation/direct_evidence/IM2025/direct_evidence_baselines.csv")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "artifacts/TGRS-LaTeX/figures")
    args = parser.parse_args()
    build_figure(load_records(args.input), args.output_dir)


if __name__ == "__main__":
    main()
