"""Climate temporal encoder for ecological forcing dynamics.

The climate encoder is intentionally lightweight. Temporal convolutions capture
local climate rhythms, while a tiny temporal transformer captures longer-range
forcing dependencies that may drive vegetation transitions with lag.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..common import (
    TemporalPositionalEmbedding,
    TemporalTransformerBlock,
    UncertaintyWeightedTemporalPooling,
)


CLIMATE_FEATURE_ORDER = ("ppt", "tmax", "tmin", "vpd", "soil", "pet")


class TemporalClimateConvStem(nn.Module):
    """Temporal Conv1d stem over per-pixel climate sequences."""

    def __init__(
        self,
        in_channels: int = 6,
        d_model: int = 96,
        hidden_channels: int | None = None,
        kernel_size: int = 3,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        hidden_channels = hidden_channels or d_model
        padding = kernel_size // 2
        hidden_groups = math.gcd(8, hidden_channels)
        model_groups = math.gcd(8, d_model)

        self.net = nn.Sequential(
            nn.Conv1d(in_channels, hidden_channels, kernel_size, padding=padding, bias=False),
            nn.GroupNorm(hidden_groups, hidden_channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_channels, d_model, kernel_size, padding=padding, bias=False),
            nn.GroupNorm(model_groups, d_model),
            nn.GELU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Convert [N, T, C] to [N, T, D]."""
        x = x.transpose(1, 2)  # [N, C, T]
        x = self.net(x)
        return x.transpose(1, 2)  # [N, T, D]


class ClimateEncoder(nn.Module):
    """Temporal Conv + tiny Transformer climate encoder.

    Input:
        X_climate with shape [B, T, 6, H, W].

    Output:
        Z_climate with shape [B, H, W, D].
    """

    def __init__(
        self,
        in_channels: int = 6,
        d_model: int = 96,
        embed_dim: int = 128,
        depth: int = 2,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.05,
        max_temporal_steps: int = 240,
        max_pixels_per_chunk: int = 16384,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        self.max_pixels_per_chunk = max_pixels_per_chunk

        self.input_norm = nn.LayerNorm(in_channels)
        self.temporal_conv = TemporalClimateConvStem(
            in_channels=in_channels,
            d_model=d_model,
            dropout=dropout,
        )
        self.position = TemporalPositionalEmbedding(
            d_model=d_model,
            max_steps=max_temporal_steps,
            dropout=dropout,
        )
        self.blocks = nn.ModuleList(
            [
                TemporalTransformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    uncertainty_bias_scale=1.0,
                )
                for _ in range(depth)
            ]
        )
        self.temporal_pool = UncertaintyWeightedTemporalPooling(d_model)
        self.output_projection = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, embed_dim),
            nn.GELU(),
            nn.LayerNorm(embed_dim),
        )

    def _encode_pixel_sequences(
        self,
        pixel_sequences: Tensor,
        token_confidence: Tensor | None = None,
    ) -> Tensor:
        """Encode [N, T, 6] climate sequences to [N, D]."""
        tokens = self.temporal_conv(self.input_norm(pixel_sequences))
        tokens = self.position(tokens)
        for block in self.blocks:
            tokens = block(tokens, token_confidence=token_confidence)
        pooled = self.temporal_pool(tokens, token_confidence=token_confidence)
        return self.output_projection(pooled)

    def _validity_on_climate_grid(
        self,
        valid_mask: Tensor,
        x: Tensor,
    ) -> Tensor:
        """Return per-channel climate validity aligned to ``x`` in [0, 1]."""
        batch_size, time_steps, channels, height, width = x.shape
        validity = torch.nan_to_num(
            valid_mask.to(device=x.device, dtype=x.dtype),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).clamp(0.0, 1.0)
        if validity.dim() == 5:
            if tuple(validity.shape[:3]) != (batch_size, time_steps, channels):
                raise ValueError(
                    "Temporal climate valid_mask must share [B,T,C] with x; "
                    f"got {tuple(validity.shape[:3])} and "
                    f"{(batch_size, time_steps, channels)}."
                )
        elif validity.dim() == 4:
            if tuple(validity.shape[:2]) != (batch_size, time_steps):
                raise ValueError(
                    "Four-dimensional climate valid_mask must have shape [B,T,H,W]."
                )
            validity = validity.unsqueeze(2).expand(
                batch_size,
                time_steps,
                channels,
                *validity.shape[-2:],
            )
        elif validity.dim() == 3:
            if validity.shape[0] != batch_size:
                raise ValueError("Static climate valid_mask batch size must match x.")
            validity = validity[:, None, None].expand(
                batch_size,
                time_steps,
                channels,
                *validity.shape[-2:],
            )
        else:
            raise ValueError(
                "valid_mask must have shape [B,T,C,H,W], [B,T,H,W], or [B,H,W]."
            )
        if tuple(validity.shape[-2:]) != (height, width):
            validity = F.interpolate(
                validity.reshape(
                    batch_size * time_steps * channels,
                    1,
                    *validity.shape[-2:],
                ),
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            ).reshape(batch_size, time_steps, channels, height, width)
        return validity.clamp(0.0, 1.0)

    def _chunked_encode(
        self,
        pixel_sequences: Tensor,
        token_confidence: Tensor | None,
    ) -> Tensor:
        """Encode pixel sequences while keeping confidence chunks aligned."""
        chunk_size = self.max_pixels_per_chunk
        if (
            chunk_size is None
            or chunk_size <= 0
            or pixel_sequences.shape[0] <= chunk_size
        ):
            return self._encode_pixel_sequences(pixel_sequences, token_confidence)
        outputs: list[Tensor] = []
        for start in range(0, pixel_sequences.shape[0], int(chunk_size)):
            stop = min(start + int(chunk_size), pixel_sequences.shape[0])
            confidence_chunk = (
                None if token_confidence is None else token_confidence[start:stop]
            )
            outputs.append(
                self._encode_pixel_sequences(
                    pixel_sequences[start:stop],
                    confidence_chunk,
                )
            )
        return torch.cat(outputs, dim=0)

    def forward(self, x: Tensor, valid_mask: Tensor | None = None) -> Tensor:
        """Encode monthly climate forcing.

        Args:
            x: Tensor with shape [B, T, 6, H, W].
            valid_mask: Optional raw-data support with shape [B,T,6,H,W],
                [B,T,H,W], or [B,H,W]. Invalid channels are removed from the
                input and monthly support fractions weight temporal attention
                and pooling.

        Returns:
            Pixel-wise climate embeddings with shape [B, H, W, D].
        """
        if x.dim() != 5:
            raise ValueError(f"Expected [B, T, C, H, W], got shape {tuple(x.shape)}")

        batch_size, time_steps, channels, height, width = x.shape
        if channels != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} channels, got {channels}.")

        token_confidence: Tensor | None = None
        if valid_mask is not None:
            channel_validity = self._validity_on_climate_grid(valid_mask, x)
            x = x * channel_validity
            monthly_validity = channel_validity.mean(dim=2)
            token_confidence = monthly_validity.permute(0, 2, 3, 1).reshape(
                batch_size * height * width,
                time_steps,
            )

        # [B, T, C, H, W] -> [B * H * W, T, C]
        pixel_sequences = x.permute(0, 3, 4, 1, 2).reshape(
            batch_size * height * width,
            time_steps,
            channels,
        )
        encoded = self._chunked_encode(
            pixel_sequences,
            token_confidence,
        )
        return encoded.view(batch_size, height, width, self.embed_dim)


def _dummy_forward_test() -> None:
    """Run a small unit-test style forward pass."""
    torch.manual_seed(11)
    model = ClimateEncoder(d_model=32, embed_dim=48, depth=1, num_heads=4)
    x = torch.randn(2, 12, 6, 8, 7)
    y = model(x)
    assert y.shape == (2, 8, 7, 48), y.shape
    assert torch.isfinite(y).all()
    print("ClimateEncoder dummy forward passed:", tuple(y.shape))


if __name__ == "__main__":
    _dummy_forward_test()
