"""Landcover encoder for static ecological surface structure."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from ..common import ConvNormAct2d, ResidualConvBlock2d


class LandcoverEncoder(nn.Module):
    """Category embedding + shallow CNN for ESA WorldCover-style rasters.

    The encoder learns semantic relationships between landcover classes and
    local ecological spatial structures. It is deliberately shallow: landcover
    should provide surface context, not a shortcut that dominates temporal
    vegetation and climate dynamics.

    Input:
        X_land with shape [B, H, W], integer category ids.

    Output:
        Z_land with shape [B, H, W, D].
    """

    def __init__(
        self,
        num_classes: int = 13,
        embedding_dim: int = 32,
        hidden_dim: int = 64,
        embed_dim: int = 128,
        depth: int = 2,
        ignore_index: int = 12,
        unknown_index: int = 0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if not 0 <= ignore_index < num_classes:
            raise ValueError("ignore_index must be inside [0, num_classes).")
        if not 0 <= unknown_index < num_classes:
            raise ValueError("unknown_index must be inside [0, num_classes).")

        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.unknown_index = unknown_index
        self.embed_dim = embed_dim

        self.embedding = nn.Embedding(
            num_embeddings=num_classes,
            embedding_dim=embedding_dim,
            padding_idx=ignore_index,
        )
        self.stem = ConvNormAct2d(
            in_channels=embedding_dim,
            out_channels=hidden_dim,
            kernel_size=3,
            dropout=dropout,
        )
        self.blocks = nn.Sequential(
            *[
                ResidualConvBlock2d(
                    channels=hidden_dim,
                    dropout=dropout,
                )
                for _ in range(depth)
            ]
        )
        self.projection = nn.Sequential(
            nn.Conv2d(hidden_dim, embed_dim, kernel_size=1, bias=False),
            nn.GroupNorm(math.gcd(8, embed_dim), embed_dim),
            nn.GELU(),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=1),
        )

    def _sanitize_labels(self, x: Tensor) -> Tensor:
        """Map invalid labels to unknown and preserve ignore_index."""
        labels = x.long()
        ignore_mask = labels == self.ignore_index
        valid_range = (labels >= 0) & (labels < self.num_classes)
        labels = torch.where(
            valid_range,
            labels,
            torch.full_like(labels, self.unknown_index),
        )
        labels = torch.where(
            ignore_mask,
            torch.full_like(labels, self.ignore_index),
            labels,
        )
        return labels

    def forward(self, x: Tensor) -> Tensor:
        """Encode landcover categories.

        Args:
            x: Tensor with shape [B, H, W].

        Returns:
            Pixel-wise landcover embeddings with shape [B, H, W, D].
        """
        if x.dim() != 3:
            raise ValueError(f"Expected [B, H, W], got shape {tuple(x.shape)}")

        labels = self._sanitize_labels(x)
        features = self.embedding(labels)  # [B, H, W, E]
        features = features.permute(0, 3, 1, 2).contiguous()  # [B, E, H, W]
        features = self.stem(features)
        features = self.blocks(features)
        features = self.projection(features)
        return features.permute(0, 2, 3, 1).contiguous()


def _dummy_forward_test() -> None:
    """Run a small unit-test style forward pass."""
    torch.manual_seed(19)
    model = LandcoverEncoder(embed_dim=48, hidden_dim=32, depth=1)
    x = torch.randint(0, 13, (2, 8, 7))
    x[:, 0, 0] = 12
    x[:, 0, 1] = 255
    y = model(x)
    assert y.shape == (2, 8, 7, 48), y.shape
    assert torch.isfinite(y).all()
    print("LandcoverEncoder dummy forward passed:", tuple(y.shape))


if __name__ == "__main__":
    _dummy_forward_test()
