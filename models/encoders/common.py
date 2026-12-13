"""Reusable temporal encoder components.

The modules in this file model time at the pixel level. A token is one pixel
at one time step, not an image patch. This keeps the encoders aligned with the
ecological problem: learn temporal state dynamics without introducing a global
spatial transformer.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch import Tensor, nn


def chunked_apply(
    sequence: Tensor,
    fn: Callable[[Tensor], Tensor],
    chunk_size: int | None,
) -> Tensor:
    """Apply ``fn`` over the first dimension in memory-friendly chunks.

    Args:
        sequence: Tensor with shape [N, ...].
        fn: Function that maps a chunk [n, ...] to [n, ...].
        chunk_size: Maximum number of pixel sequences per chunk. ``None`` or a
            non-positive value processes all pixels at once.

    Returns:
        Concatenated output over the first dimension.
    """
    if chunk_size is None or chunk_size <= 0 or sequence.shape[0] <= chunk_size:
        return fn(sequence)

    outputs: list[Tensor] = []
    for start in range(0, sequence.shape[0], chunk_size):
        outputs.append(fn(sequence[start : start + chunk_size]))
    return torch.cat(outputs, dim=0)


class TemporalPositionalEmbedding(nn.Module):
    """Learned monthly positional embedding for pixel-wise temporal tokens."""

    def __init__(self, d_model: int, max_steps: int = 240, dropout: float = 0.0) -> None:
        super().__init__()
        self.max_steps = max_steps
        self.position = nn.Parameter(torch.zeros(1, max_steps, d_model))
        self.dropout = nn.Dropout(dropout)
        nn.init.trunc_normal_(self.position, std=0.02)

    def forward(self, x: Tensor) -> Tensor:
        """Add learned positions.

        Args:
            x: Temporal token tensor with shape [N, T, D].

        Returns:
            Tensor with shape [N, T, D].
        """
        time_steps = x.shape[1]
        if time_steps > self.max_steps:
            raise ValueError(
                f"Input has {time_steps} time steps, but max_steps={self.max_steps}."
            )
        return self.dropout(x + self.position[:, :time_steps])


class UncertaintyAwareTemporalSelfAttention(nn.Module):
    """Multi-head self-attention with optional token confidence bias.

    Low-confidence tokens remain in the sequence but contribute less as
    keys/values. This preserves uncertainty instead of deleting reconstructed
    ecological states from the temporal context.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.0,
        uncertainty_bias_scale: float = 1.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = self.head_dim**-0.5
        self.uncertainty_bias_scale = uncertainty_bias_scale
        self.eps = eps

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)
        self.out_dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: Tensor,
        token_confidence: Tensor | None = None,
        key_padding_mask: Tensor | None = None,
    ) -> Tensor:
        """Run temporal self-attention.

        Args:
            x: Temporal token tensor with shape [N, T, D].
            token_confidence: Optional confidence in [0, 1] with shape [N, T].
            key_padding_mask: Optional boolean mask with shape [N, T], where
                True means the key token should be suppressed.

        Returns:
            Tensor with shape [N, T, D].
        """
        batch_pixels, time_steps, _ = x.shape
        qkv = self.qkv(x)
        qkv = qkv.view(
            batch_pixels,
            time_steps,
            3,
            self.num_heads,
            self.head_dim,
        )
        qkv = qkv.permute(2, 0, 3, 1, 4)
        query, key, value = qkv[0], qkv[1], qkv[2]  # [N, heads, T, head_dim]

        logits = torch.matmul(query, key.transpose(-2, -1)) * self.scale

        if token_confidence is not None:
            confidence = torch.nan_to_num(
                token_confidence.float(),
                nan=0.0,
                posinf=1.0,
                neginf=0.0,
            ).clamp(0.0, 1.0)
            key_bias = torch.log(confidence.clamp_min(self.eps))
            logits = logits + self.uncertainty_bias_scale * key_bias[:, None, None, :]
            value = value * confidence[:, None, :, None]

            low_confidence_mask = confidence <= 0.0
            logits = logits.masked_fill(low_confidence_mask[:, None, None, :], -1.0e4)

        if key_padding_mask is not None:
            logits = logits.masked_fill(key_padding_mask[:, None, None, :], -1.0e4)

        attention = torch.softmax(logits, dim=-1)
        attention = self.attn_dropout(attention)
        out = torch.matmul(attention, value)
        out = out.transpose(1, 2).contiguous().view(batch_pixels, time_steps, self.d_model)
        return self.out_dropout(self.out_proj(out))


class TemporalTransformerBlock(nn.Module):
    """Pre-norm temporal transformer block for ecological sequences."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        uncertainty_bias_scale: float = 1.0,
    ) -> None:
        super().__init__()
        hidden_dim = int(d_model * mlp_ratio)
        self.norm1 = nn.LayerNorm(d_model)
        self.attention = UncertaintyAwareTemporalSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            uncertainty_bias_scale=uncertainty_bias_scale,
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: Tensor,
        token_confidence: Tensor | None = None,
        key_padding_mask: Tensor | None = None,
    ) -> Tensor:
        """Transform pixel-wise temporal tokens.

        Args:
            x: Tensor with shape [N, T, D].
            token_confidence: Optional confidence with shape [N, T].
            key_padding_mask: Optional key mask with shape [N, T].

        Returns:
            Tensor with shape [N, T, D].
        """
        x = x + self.attention(
            self.norm1(x),
            token_confidence=token_confidence,
            key_padding_mask=key_padding_mask,
        )
        x = x + self.mlp(self.norm2(x))
        return x


class UncertaintyWeightedTemporalPooling(nn.Module):
    """Temporal pooling that keeps low-confidence states from dominating."""

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.score = nn.Linear(d_model, 1)
        self.eps = eps

    def forward(self, x: Tensor, token_confidence: Tensor | None = None) -> Tensor:
        """Pool [N, T, D] tokens to [N, D].

        If all confidence values for a pixel are zero, the pooled output is a
        zero vector. This explicitly represents an unobserved ecological state.
        """
        logits = self.score(self.norm(x)).squeeze(-1)  # [N, T]

        if token_confidence is None:
            weights = torch.softmax(logits, dim=1)
            return torch.sum(x * weights.unsqueeze(-1), dim=1)

        confidence = torch.nan_to_num(
            token_confidence.float(),
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        ).clamp(0.0, 1.0)
        has_valid = confidence.sum(dim=1, keepdim=True) > 0.0
        logits = logits + torch.log(confidence.clamp_min(self.eps))
        logits = logits.masked_fill(confidence <= 0.0, -1.0e4)
        weights = torch.softmax(logits, dim=1)
        weights = weights * has_valid.float()
        return torch.sum(x * weights.unsqueeze(-1), dim=1)


class ConvNormAct2d(nn.Module):
    """Small Conv2d + GroupNorm + GELU block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        groups: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        norm_groups = math.gcd(groups, out_channels)
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, bias=False),
            nn.GroupNorm(norm_groups, out_channels),
            nn.GELU(),
            nn.Dropout2d(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class ResidualConvBlock2d(nn.Module):
    """Lightweight local spatial block for landcover semantics."""

    def __init__(self, channels: int, groups: int = 8, dropout: float = 0.0) -> None:
        super().__init__()
        self.block = nn.Sequential(
            ConvNormAct2d(channels, channels, kernel_size=3, groups=groups, dropout=dropout),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(math.gcd(groups, channels), channels),
        )
        self.act = nn.GELU()

    def forward(self, x: Tensor) -> Tensor:
        return self.act(x + self.block(x))
