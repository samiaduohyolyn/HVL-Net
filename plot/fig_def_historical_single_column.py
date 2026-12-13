"""Single-column historical-prior comparison using archived component scores.

Claim: learned annual response intensities have stronger common-domain numerical
agreement across all three seeds. The secondary morphology panel displays the
original records on their declared supports. This quantitative grid uses Python,
an 89 mm width, all individual seeds, sample SD, and editable SVG/PDF text.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot.fig_def_historical_components import load_records, METHODS
from plot.publication_utils import setup_publication_style, export_figure_bundle

OUTPUT = ROOT / "artifacts/figures_single_column_20261210"
SOURCE = ROOT / "artifacts/validation/direct_evidence/IM2025/direct_evidence_baselines.csv"
STEM = "def_historical_components"


def main():
    records = load_records(SOURCE)
    setup_publication_style(7)
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 4.7), sharex=True)
    fig.subplots_adjust(left=.30, right=.97, top=.88, bottom=.12, hspace=.90)
    summary = {}
    for index, (key, heading, support, axis) in enumerate(zip(
        ("P", "H"), ("Numerical agreement", "Archived multiscale morphology"),
        ("Common domain: 6,097,969 pixels", "Original evaluation supports"), axes,
    )):
        values = records[key].to_numpy(float)
        baseline = values[0]
        mean = values[1:].mean()
        sd = values[1:].std(ddof=1)
        gain = mean - baseline
        summary[key] = {"baseline": float(baseline), "mean": float(mean),
                        "sample_sd": float(sd), "mean_difference": float(gain),
                        "ratio_to_fixed_prior": float(mean / baseline), "n_seeds": 3,
                        "evaluation_support": support}
        rows = np.array([4, 3, 2, 1])
        axis.barh(rows, values, height=.55, color=["#8B929B", *["#C62828"] * 3], zorder=3)
        axis.axvline(baseline, color="#8B929B", linestyle=":", linewidth=.8, zorder=2)
        axis.errorbar(mean, 0, xerr=sd, fmt="D", ms=4.5, color="#C62828",
                      mfc="white", mew=1, elinewidth=1, capsize=2.5, zorder=4)
        labels = ["DEF-Historical", "HVL-Net · seed 17", "HVL-Net · seed 29",
                  "HVL-Net · seed 43", "HVL-Net mean"]
        axis.set_yticks([4, 3, 2, 1, 0], labels, fontsize=6.4)
        axis.get_yticklabels()[-1].set_color("#C62828")
        axis.get_yticklabels()[-1].set_fontweight("bold")
        for row, value in zip(rows, values):
            axis.text(value + .024, row, f"{value:.4f}", va="center", fontsize=6.3)
        axis.text(mean + sd + .026, 0, f"{mean:.4f}", va="center", fontsize=6.3, color="#C62828")
        axis.set_xlim(0, 1.18)
        axis.set_ylim(-.6, 4.65)
        axis.set_xticks([0, .25, .5, .75, 1], ["0", "0.25", "0.50", "0.75", "1.00"])
        axis.tick_params(axis="y", length=0, pad=4)
        axis.tick_params(axis="x", labelbottom=True, labelsize=6.2, length=2)
        axis.spines["left"].set_visible(False)
        axis.grid(axis="x", color="#E8EAED", linewidth=.5, zorder=0)
        # The panel title spans the label margin and the plot, keeping one baseline.
        axis.text(-.43, 1.36, rf"$\mathbf{{({chr(97 + index)})}}$ {heading}",
                  transform=axis.transAxes, va="bottom", fontsize=7.4)
        axis.text(-.43, 1.20, support, transform=axis.transAxes,
                  va="bottom", fontsize=6.3, color="#555555")
        gain_label = "Mean gain" if key == "P" else "Reported mean difference"
        axis.text(-.43, 1.04, f"{gain_label}: +{gain:.4f}", transform=axis.transAxes,
                  va="bottom", fontsize=6.8, color="#C62828", fontweight="bold")
        if key == "P":
            axis.text(.97, .47, f"{mean / baseline:.2f}×\nfixed prior", transform=axis.transAxes,
                      ha="right", va="center", fontsize=8, color="#C62828", linespacing=1.4)
    axes[-1].set_xlabel("Component score (higher is better)", fontsize=7, labelpad=4)
    fig.text(.5, .026, "Diamonds and error bars: three-seed mean ± sample SD", ha="center", fontsize=6)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    qa = export_figure_bundle(fig, OUTPUT / STEM, preview_dpi=600, publication_dpi=600)
    if qa["layout_issues"]:
        raise ValueError(qa["layout_issues"])
    records.reset_index()[["method", "P", "H", "common_test_pixels", "frozen_H"]].to_csv(
        OUTPUT / f"{STEM}_source.csv", index=False)
    (OUTPUT / f"{STEM}_summary.json").write_text(
        json.dumps({"components": summary, "figure_qa": qa}, indent=2), encoding="utf-8")
    caption = r"""\begin{figure}[!t]
\centering
\includegraphics[width=\columnwidth]{figures/def_historical_components.pdf}
\caption{Component-wise comparison of HVL-Net with the fixed historical ecological evidence prior. (a) Continuous numerical agreement on 6,097,969 common valid pixels. (b) Archived multiscale morphology scores on the original evaluation supports, including the full-domain window-overlap term for HVL-Net. Bars show DEF-Historical and the three individual HVL-Net seeds; diamonds and error bars indicate the three-seed mean and sample standard deviation. Full component and EcoPACE results are reported in Table~\ref{tab:def_historical}.}
\label{fig:def_historical_components}
\end{figure}
"""
    (OUTPUT / f"{STEM}_caption.tex").write_text(caption, encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
