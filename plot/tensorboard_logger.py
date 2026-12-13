"""Optional TensorBoard logging helpers for boundary debugging."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import Tensor

from plot.training_visualization import make_debug_figure

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:  # pragma: no cover - optional dependency path
    SummaryWriter = None  # type: ignore[assignment]


def _scalar_value(value: Any) -> float | None:
    """Convert simple metric values to Python floats for TensorBoard."""
    if isinstance(value, Tensor):
        if value.numel() != 1:
            return None
        value = value.detach().cpu().item()
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class BoundaryTensorBoardLogger:
    """Thin optional TensorBoard wrapper for ecological boundary debugging."""

    def __init__(self, log_dir: str | Path) -> None:
        self.log_dir = Path(log_dir)
        self.writer = None
        self.enabled = False
        if SummaryWriter is None:
            print("TensorBoard is not installed; continuing without TensorBoard logging.")
            return
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(str(self.log_dir))
        self.enabled = True

    def log_scalars(self, step: int, metrics: dict[str, Any], prefix: str = "train") -> None:
        """Log scalar metrics under one namespace."""
        if not self.enabled or self.writer is None:
            return
        for name, value in metrics.items():
            scalar = _scalar_value(value)
            if scalar is not None:
                self.writer.add_scalar(f"{prefix}/{name}", scalar, int(step))
        self.writer.flush()

    def log_debug_images(
        self,
        step: int,
        boundary_logits: Tensor,
        landcover: Tensor,
        veg_features: Tensor | None = None,
        z_all: Tensor | None = None,
        x_climate: Tensor | None = None,
        climate_stats: dict[str, dict[str, float]] | None = None,
        prefix: str = "train",
        physics_gate: Tensor | None = None,
        landcover_gate: Tensor | None = None,
    ) -> None:
        """Log debug maps and key histograms for a batch."""
        if not self.enabled or self.writer is None:
            return
        figure = make_debug_figure(
            boundary_prob=torch.sigmoid(boundary_logits.detach()),
            landcover=landcover,
            veg_features=veg_features,
            z_all=z_all,
            x_climate=x_climate,
            climate_stats=climate_stats,
            physics_gate=physics_gate,
            landcover_gate=landcover_gate,
            title=f"{prefix} step {step}",
        )
        self.writer.add_figure(f"{prefix}/debug_maps", figure, int(step))
        plt.close(figure)
        self.writer.add_histogram(f"{prefix}/boundary_prob", torch.sigmoid(boundary_logits.detach()), int(step))
        self.writer.add_histogram(f"{prefix}/boundary_logits", boundary_logits.detach(), int(step))
        if physics_gate is not None:
            self.writer.add_histogram(f"{prefix}/physics_gate", physics_gate.detach(), int(step))
        if landcover_gate is not None:
            self.writer.add_histogram(f"{prefix}/landcover_gate", landcover_gate.detach(), int(step))
        self.writer.flush()

    def log_boundary_image(
        self,
        step: int,
        boundary_prob: Tensor,
        prefix: str = "validate",
    ) -> None:
        """Log a merged boundary-probability map as an image."""
        if not self.enabled or self.writer is None:
            return
        probability = boundary_prob.detach().float().cpu()
        if probability.dim() == 2:
            probability = probability.unsqueeze(0)
        elif probability.dim() == 3 and probability.shape[0] != 1:
            probability = probability[:1]
        elif probability.dim() == 4:
            probability = probability[0]
        probability = torch.nan_to_num(probability, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        self.writer.add_image(f"{prefix}/boundary_prob", probability, int(step))
        self.writer.flush()

    def close(self) -> None:
        """Close the TensorBoard writer if it is active."""
        if self.writer is not None:
            self.writer.close()
