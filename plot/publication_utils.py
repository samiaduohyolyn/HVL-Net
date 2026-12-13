"""Shared publication-figure styling, export, and source-data helpers.

All plotting code lives under :mod:`plot`.  Analysis scripts may import these
helpers, but should not carry their own matplotlib styling or export stacks.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def setup_publication_style(font_size: float = 8.0) -> None:
    """Apply the shared journal-width style with editable vector text."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "mathtext.fontset": "dejavusans",
            "font.size": font_size,
            "axes.labelsize": font_size,
            "axes.titlesize": font_size + 0.5,
            "xtick.labelsize": font_size - 1.0,
            "ytick.labelsize": font_size - 1.0,
            "legend.fontsize": font_size - 1.0,
            "axes.linewidth": 0.7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "legend.frameon": False,
            "lines.linewidth": 1.35,
            "lines.markersize": 4.5,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "axes.unicode_minus": False,
        }
    )


def write_source_data(table: pd.DataFrame, path: Path) -> Path:
    """Write one reproducible UTF-8 CSV used by a publication figure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def add_panel_labels(
    axes: Iterable[plt.Axes],
    *,
    parenthesized: bool = True,
    x: float = 0.0,
    y: float = 1.025,
) -> None:
    """Add lower-case panel labels in reading order."""
    for index, axis in enumerate(axes):
        label = chr(97 + index)
        if parenthesized:
            label = f"({label})"
        axis.text(
            x,
            y,
            label,
            transform=axis.transAxes,
            ha="left",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#222222",
        )


def audit_text_bounds(fig: plt.Figure) -> list[str]:
    """Return conservative warnings for text extending beyond the canvas."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas = fig.bbox
    issues: list[str] = []
    for artist in fig.findobj(
        match=lambda item: isinstance(item, matplotlib.text.Text)
    ):
        if not artist.get_visible() or not artist.get_text().strip():
            continue
        try:
            bbox = artist.get_window_extent(renderer=renderer)
        except Exception:
            continue
        if bbox.width == 0 or bbox.height == 0:
            continue
        tolerance = 3.0
        if (
            bbox.x0 < canvas.x0 - tolerance
            or bbox.y0 < canvas.y0 - tolerance
            or bbox.x1 > canvas.x1 + tolerance
            or bbox.y1 > canvas.y1 + tolerance
        ):
            issues.append(f"text outside canvas: {artist.get_text()!r}")
    return issues


def export_figure_bundle(
    fig: plt.Figure,
    stem: Path,
    *,
    preview_dpi: int = 300,
    publication_dpi: int = 600,
    project_root: Path = PROJECT_ROOT,
    close: bool = True,
    raster_panel: bool = False,
) -> dict[str, Any]:
    """Export the manuscript SVG/PDF/PNG/TIFF bundle and QA metadata."""
    _ = raster_panel  # Raster artists remain embedded while vector labels stay editable.
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    layout_issues = audit_text_bounds(fig)
    saved: dict[str, str] = {}
    for suffix in ("svg", "pdf", "png", "tiff"):
        path = stem.with_suffix(f".{suffix}")
        kwargs: dict[str, Any] = {"facecolor": "white"}
        if suffix == "png":
            kwargs["dpi"] = preview_dpi
        elif suffix == "tiff":
            kwargs["dpi"] = publication_dpi
            kwargs["pil_kwargs"] = {"compression": "tiff_lzw"}
        fig.savefig(path, **kwargs)
        saved[suffix] = str(path.relative_to(project_root))

    png_path = stem.with_suffix(".png")
    with Image.open(png_path) as image:
        pixel_size = list(image.size)
        dpi = list(image.info.get("dpi", (preview_dpi, preview_dpi)))
    qa = {
        "stem": stem.name,
        "figure_inches": [round(float(value), 4) for value in fig.get_size_inches()],
        "preview_pixels": pixel_size,
        "preview_dpi": dpi,
        "layout_issues": layout_issues,
        "files": saved,
    }
    if close:
        plt.close(fig)
    return qa


def sha256_file(path: Path) -> str:
    """Return a stable SHA-256 digest for a generated artifact."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
