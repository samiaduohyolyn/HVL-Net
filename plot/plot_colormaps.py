"""Shared encodings for ecological transition-zone probability figures.

Raster values are never transformed here.  The fixed colour ramp preserves the
declared [0, 1] scale, while the optional overlay marks a map's upper tail as a
separate, explicitly rank-based visual cue.
"""

from __future__ import annotations

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgba


# Keep low probabilities visually quiet and move the proposed-model upper tail
# (roughly 0.35--0.45 in the frozen 2025 output) into a high-luminance warm
# family. Stop positions are fixed, so maps remain comparable on the declared
# numeric scale and no model receives a private colour normalization.
PROBABILITY_COLOR_STOPS = (
    (0.00, "#F7F7F7"),
    (0.10, "#E6EFF4"),
    (0.20, "#B8D8E8"),
    (0.28, "#5AB4AC"),
    (0.34, "#D9F0A3"),
    (0.40, "#FFF176"),
    (0.48, "#FFB347"),
    (0.62, "#FF5A36"),
    (0.80, "#D7191C"),
    (1.00, "#7F0000"),
)

HIGH_TAIL_COLOR = "#D100D1"
DEFAULT_HIGH_TAIL_FRACTION = 0.05


def probability_colormap(masked_color: str = "#F2F2F2") -> LinearSegmentedColormap:
    """Return the fixed low-muted/high-highlighted probability colormap."""
    cmap = LinearSegmentedColormap.from_list(
        "ecotone_probability_highlight",
        PROBABILITY_COLOR_STOPS,
        N=256,
    )
    return cmap.with_extremes(bad=masked_color)


def high_probability_overlay(
    probability: np.ndarray | np.ma.MaskedArray,
    *,
    fraction: float = DEFAULT_HIGH_TAIL_FRACTION,
    color: str = HIGH_TAIL_COLOR,
    alpha: float = 0.72,
) -> tuple[np.ndarray, float]:
    """Return an RGBA overlay and threshold for the within-map upper tail.

    This cue is deliberately separate from the absolute probability colourbar.
    It makes the highest-ranked spatial structure visible when a calibrated map
    has a compressed probability range, without changing any stored values.
    """
    if not 0.0 < fraction < 1.0:
        raise ValueError("fraction must lie strictly between 0 and 1.")
    array = np.ma.asarray(probability)
    values = np.asarray(array.filled(np.nan), dtype="float32")
    valid = np.isfinite(values) & ~np.ma.getmaskarray(array)
    if not np.any(valid):
        raise ValueError("Cannot highlight the upper tail of an empty probability map.")
    threshold = float(np.quantile(values[valid], 1.0 - fraction))
    selected = valid & (values >= threshold)
    rgba = np.zeros((*values.shape, 4), dtype="float32")
    rgba[selected] = to_rgba(color, alpha=alpha)
    return rgba, threshold
