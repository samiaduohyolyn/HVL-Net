"""Draw Fig. S10: CLCD-distance exclusion and proximity sensitivity."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot.publication_figure_common import (
    GRID_COLOR,
    MODEL_GROUP,
    NEUTRAL_COLOR,
    SEED_COLORS,
    SEED_MARKERS,
    VALIDATION_ROOT,
    parse_figure_args,
    require_paths,
)
from plot.publication_utils import (
    add_panel_labels,
    export_figure_bundle,
    setup_publication_style,
    write_source_data,
)


def _seed_errorbar(
    axis: plt.Axes,
    x: np.ndarray,
    table: pd.DataFrame,
    *,
    center: str,
    lower: str,
    upper: str,
    seed: int,
    label: str | None = None,
) -> None:
    y = table[center].to_numpy(dtype=float)
    low = table[lower].to_numpy(dtype=float)
    high = table[upper].to_numpy(dtype=float)
    axis.errorbar(
        x,
        y,
        yerr=np.vstack((y - low, high - y)),
        color=SEED_COLORS[seed],
        ecolor=SEED_COLORS[seed],
        marker=SEED_MARKERS[seed],
        markerfacecolor="white",
        markeredgewidth=0.8,
        markersize=4.4,
        linewidth=1.05,
        elinewidth=0.75,
        capsize=2.0,
        label=label,
        zorder=3,
    )


def draw(output_dir: Path, preview_dpi: int, publication_dpi: int) -> dict[str, object]:
    root = VALIDATION_ROOT / f"{MODEL_GROUP}_multiseed_IM2025_CLCD_distance_sensitivity" / "tables"
    distance_path = root / "distance_exclusion_by_seed.csv"
    strata_path = root / "proximity_strata_by_seed.csv"
    require_paths([distance_path, strata_path])
    distance = pd.read_csv(distance_path)
    strata = pd.read_csv(strata_path)
    distance["source_path"] = str(distance_path.relative_to(PROJECT_ROOT))
    strata["source_path"] = str(strata_path.relative_to(PROJECT_ROOT))
    write_source_data(distance, output_dir / "source_data" / "figS10a_CLCD_distance_exclusion.csv")
    write_source_data(strata, output_dir / "source_data" / "figS10b_CLCD_proximity_strata.csv")

    fig, axes_grid = plt.subplots(2, 2, figsize=(7.16, 5.15), constrained_layout=True)
    axes = axes_grid.ravel()
    radii = sorted(distance["exclusion_km"].unique())
    x_distance = np.arange(len(radii), dtype=float)
    for seed in sorted(distance["seed"].unique()):
        group = distance.loc[distance["seed"] == seed].sort_values("exclusion_km")
        _seed_errorbar(
            axes[0],
            x_distance,
            group,
            center="target_enrichment",
            lower="target_enrichment_ci95_lower",
            upper="target_enrichment_ci95_upper",
            seed=int(seed),
            label=f"Seed {int(seed)}",
        )
        _seed_errorbar(
            axes[1],
            x_distance,
            group,
            center="target_contrast_top_vs_outside",
            lower="target_contrast_ci95_lower",
            upper="target_contrast_ci95_upper",
            seed=int(seed),
        )
    axes[0].axhline(1.0, color=NEUTRAL_COLOR, linestyle="--", linewidth=0.85)
    axes[0].set_ylabel("CATCD gradient enrichment")
    axes[0].set_title("CATCD concordance after built-up exclusion")
    axes[0].legend(ncol=3, loc="upper left", fontsize=6.4)
    axes[1].axhline(0.0, color=NEUTRAL_COLOR, linestyle="--", linewidth=0.85)
    axes[1].set_ylabel("Top-10% CATCD contrast")
    axes[1].set_title("Absolute structural-gradient contrast")
    for axis in axes[:2]:
        axis.set_xticks(x_distance, [f"{radius:g}" for radius in radii])
        axis.set_xlabel("CLCD 2025 built-up exclusion radius (km)")
        axis.grid(axis="y", color=GRID_COLOR, linewidth=0.5)

    ordered_strata = (
        strata[["stratum", "stratum_label", "stratum_order"]]
        .drop_duplicates()
        .sort_values("stratum_order")
    )
    labels = ordered_strata["stratum_label"].tolist()
    x_strata = np.arange(len(labels), dtype=float)
    offsets = {17: -0.18, 29: 0.0, 43: 0.18}
    for seed in sorted(strata["seed"].unique()):
        group = strata.loc[strata["seed"] == seed].sort_values("stratum_order")
        x = x_strata + offsets[int(seed)]
        _seed_errorbar(
            axes[2],
            x,
            group,
            center="target_enrichment",
            lower="target_enrichment_ci95_lower",
            upper="target_enrichment_ci95_upper",
            seed=int(seed),
        )
        _seed_errorbar(
            axes[3],
            x,
            group,
            center="top10_prevalence_enrichment",
            lower="top10_prevalence_enrichment_ci95_lower",
            upper="top10_prevalence_enrichment_ci95_upper",
            seed=int(seed),
        )
    axes[2].axhline(1.0, color=NEUTRAL_COLOR, linestyle="--", linewidth=0.85)
    axes[2].set_ylabel("Within-stratum CATCD enrichment")
    axes[2].set_title("Structural concordance by proximity")
    axes[3].axhline(1.0, color=NEUTRAL_COLOR, linestyle="--", linewidth=0.85)
    axes[3].set_ylabel("Global top-10% prevalence / overall")
    axes[3].set_title("High-probability concentration")
    for axis in axes[2:]:
        axis.set_xticks(x_strata, labels)
        axis.set_xlabel("CLCD 2025 proximity stratum")
        axis.grid(axis="y", color=GRID_COLOR, linewidth=0.5)
    add_panel_labels(axes)
    return export_figure_bundle(
        fig,
        output_dir / "figures" / "figS10_CLCD_distance_sensitivity",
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
