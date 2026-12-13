"""Vegetation Temporal Ecological Transformer.

The vegetation encoder treats each pixel-month as one ecological state token.
Ecological variables, continuous QA variables, and categorical QA variables are
tokenized according to their semantics before temporal modeling.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from ..common import (
    ConvNormAct2d,
    ResidualConvBlock2d,
    TemporalPositionalEmbedding,
    TemporalTransformerBlock,
    UncertaintyWeightedTemporalPooling,
    chunked_apply,
)


VEGETATION_FEATURE_ORDER = (
    "NDVI_filled",
    "EVI_filled",
    "NDVI_p25",
    "NDVI_p75",
    "NDVI_stddev",
    "EVI_p25",
    "EVI_p75",
    "EVI_stddev",
    "VALID_OBS_COUNT",
    "FILL_METHOD",
    "TEMPORAL_GAP_LENGTH",
    "MASK_REASON",
)

ECOLOGICAL_CONTINUOUS_CHANNELS = slice(0, 8)
VALID_OBS_COUNT_CHANNEL = 8
FILL_METHOD_CHANNEL = 9
TEMPORAL_GAP_LENGTH_CHANNEL = 10
MASK_REASON_CHANNEL = 11

FILL_METHOD_LABELS = (
    "original",
    "linear_interpolation",
    "climate_reconstruction",
    "invalid_or_unknown",
)
MASK_REASON_LABELS = (
    "valid_observation",
    "cloud",
    "cloud_shadow",
    "snow_ice",
    "water",
    "no_observation",
    "outside_or_unknown",
)


def remap_fill_method(fill_method: Tensor) -> Tensor:
    """Map exported FILL_METHOD values to embedding ids.

    Mapping:
        0 -> 0 original observation
        1 -> 1 linear interpolation
        2 -> 2 climate similarity reconstruction
        unknown / 255 / non-finite -> 3 invalid
    """
    values = torch.nan_to_num(
        fill_method.float(),
        nan=255.0,
        posinf=255.0,
        neginf=255.0,
    )
    values = torch.round(values).long()
    known = (values >= 0) & (values <= 2)
    return torch.where(known, values, torch.full_like(values, 3))


def remap_mask_reason(mask_reason: Tensor) -> Tensor:
    """Map exported MASK_REASON values to embedding ids.

    Mapping:
        0..5 -> 0..5 for valid/cloud/shadow/snow/water/no-observation
        unknown / 255 / non-finite -> 6 invalid or outside AOI
    """
    values = torch.nan_to_num(
        mask_reason.float(),
        nan=255.0,
        posinf=255.0,
        neginf=255.0,
    )
    values = torch.round(values).long()
    known = (values >= 0) & (values <= 5)
    return torch.where(known, values, torch.full_like(values, 6))


def _category_distribution(
    category_ids: Tensor,
    labels: tuple[str, ...],
) -> dict[str, dict[str, float | int]]:
    """Return counts and ratios for integer category ids."""
    counts = torch.bincount(
        category_ids.reshape(-1).detach().cpu(),
        minlength=len(labels),
    )
    total = max(int(counts[: len(labels)].sum().item()), 1)
    return {
        label: {
            "count": int(counts[index].item()),
            "ratio": float(counts[index].item() / total),
        }
        for index, label in enumerate(labels)
    }


@dataclass(frozen=True)
class VegetationUncertaintyConfig:
    """Rules that convert vegetation QA channels into token confidence."""

    valid_obs_scale: float = 8.0
    gap_length_scale: float = 4.0
    gap_decay_scale: float = 4.0
    linear_fill_confidence: float = 0.75
    climate_fill_confidence: float = 0.45
    cloud_reason_confidence: float = 0.80
    shadow_reason_confidence: float = 0.80
    snow_reason_confidence: float = 0.15
    min_confidence: float = 0.0


class EcologicalTokenization(nn.Module):
    """Semantic vegetation tokenization for pixel-month ecological states.

    The 12 exported vegetation channels are split into:
    - eight continuous ecological variables,
    - two scaled continuous QA variables,
    - FILL_METHOD categorical QA,
    - MASK_REASON categorical QA.
    """

    def __init__(
        self,
        d_model: int,
        ecological_dim: int = 96,
        qa_cont_dim: int = 24,
        fill_method_dim: int = 16,
        mask_reason_dim: int = 24,
        valid_obs_scale: float = 8.0,
        gap_length_scale: float = 4.0,
    ) -> None:
        super().__init__()
        if valid_obs_scale <= 0 or gap_length_scale <= 0:
            raise ValueError("QA scaling factors must be positive.")

        self.valid_obs_scale = valid_obs_scale
        self.gap_length_scale = gap_length_scale

        self.ecological_norm = nn.LayerNorm(8)
        self.ecological_projection = nn.Linear(8, ecological_dim)
        self.qa_cont_projection = nn.Linear(2, qa_cont_dim)
        self.fill_method_embedding = nn.Embedding(4, fill_method_dim)
        self.mask_reason_embedding = nn.Embedding(7, mask_reason_dim)

        concat_dim = ecological_dim + qa_cont_dim + fill_method_dim + mask_reason_dim
        self.token_projection = nn.Sequential(
            nn.Linear(concat_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

    def _scaled_continuous_qa(self, x: Tensor) -> Tensor:
        """Return safely scaled [N, T, 2] continuous QA variables."""
        valid_obs_count = torch.nan_to_num(
            x[..., VALID_OBS_COUNT_CHANNEL].float(),
            nan=0.0,
            posinf=self.valid_obs_scale,
            neginf=0.0,
        )
        gap_length = torch.nan_to_num(
            x[..., TEMPORAL_GAP_LENGTH_CHANNEL].float(),
            nan=self.gap_length_scale,
            posinf=self.gap_length_scale,
            neginf=0.0,
        )

        valid_obs_count = (valid_obs_count / self.valid_obs_scale).clamp(0.0, 1.0)
        gap_length = (gap_length.clamp_min(0.0) / self.gap_length_scale).clamp(0.0, 1.0)
        return torch.stack([valid_obs_count, gap_length], dim=-1)

    def forward(self, x: Tensor) -> Tensor:
        """Tokenize vegetation sequences.

        Args:
            x: Pixel sequences with shape [N, T, 12].

        Returns:
            Ecological temporal tokens with shape [N, T, d_model].
        """
        ecological_values = torch.nan_to_num(
            x[..., ECOLOGICAL_CONTINUOUS_CHANNELS].float(),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        ecological_embedding = self.ecological_projection(
            self.ecological_norm(ecological_values)
        )
        qa_cont_embedding = self.qa_cont_projection(self._scaled_continuous_qa(x))
        fill_method_embedding = self.fill_method_embedding(
            remap_fill_method(x[..., FILL_METHOD_CHANNEL])
        )
        mask_reason_embedding = self.mask_reason_embedding(
            remap_mask_reason(x[..., MASK_REASON_CHANNEL])
        )

        token_parts = torch.cat(
            [
                ecological_embedding,
                qa_cont_embedding,
                fill_method_embedding,
                mask_reason_embedding,
            ],
            dim=-1,
        )
        return self.token_projection(token_parts)


class VegetationTokenConfidence(nn.Module):
    """Compute temporal token confidence from QA semantics.

    Original observations use VALID_OBS_COUNT confidence. Reconstructed tokens
    use their fill method and gap length confidence, not VALID_OBS_COUNT, because
    a filled token can be informative even when its target month has zero valid
    original observations.
    """

    def __init__(self, config: VegetationUncertaintyConfig | None = None) -> None:
        super().__init__()
        self.config = config or VegetationUncertaintyConfig()

    def forward(self, x: Tensor) -> Tensor:
        """Return confidence for [N, T, 12] input sequences as [N, T]."""
        valid_obs_count = torch.nan_to_num(
            x[..., VALID_OBS_COUNT_CHANNEL].float(),
            nan=0.0,
            posinf=self.config.valid_obs_scale,
            neginf=0.0,
        )
        gap_length = torch.nan_to_num(
            x[..., TEMPORAL_GAP_LENGTH_CHANNEL].float(),
            nan=255.0,
            posinf=255.0,
            neginf=0.0,
        ).clamp_min(0.0)
        fill_method = remap_fill_method(x[..., FILL_METHOD_CHANNEL])
        mask_reason = remap_mask_reason(x[..., MASK_REASON_CHANNEL])

        obs_confidence = (valid_obs_count / self.config.valid_obs_scale).clamp(0.0, 1.0)
        gap_confidence = torch.exp(-gap_length / self.config.gap_decay_scale)
        gap_confidence = torch.where(
            gap_length >= 255,
            torch.zeros_like(gap_confidence),
            gap_confidence,
        )

        confidence = torch.zeros_like(obs_confidence)
        confidence = torch.where(fill_method == 0, obs_confidence, confidence)
        confidence = torch.where(
            fill_method == 1,
            self.config.linear_fill_confidence * gap_confidence,
            confidence,
        )
        confidence = torch.where(
            fill_method == 2,
            self.config.climate_fill_confidence * gap_confidence,
            confidence,
        )

        reason_confidence = torch.zeros_like(confidence)
        reason_confidence = torch.where(
            mask_reason == 0,
            torch.ones_like(reason_confidence),
            reason_confidence,
        )
        reason_confidence = torch.where(
            mask_reason == 1,
            torch.full_like(reason_confidence, self.config.cloud_reason_confidence),
            reason_confidence,
        )
        reason_confidence = torch.where(
            mask_reason == 2,
            torch.full_like(reason_confidence, self.config.shadow_reason_confidence),
            reason_confidence,
        )
        reason_confidence = torch.where(
            mask_reason == 3,
            torch.full_like(reason_confidence, self.config.snow_reason_confidence),
            reason_confidence,
        )

        confidence = confidence * reason_confidence
        return confidence.clamp(self.config.min_confidence, 1.0)


class SpatialRefinementBlock(nn.Module):
    """Local spatial refinement after pixel-wise temporal pooling.

    Input and output use channel-last shape [B, H, W, D]. The block refines
    fragmented pixel embeddings using local ecological context only; it does not
    introduce global spatial attention.
    """

    def __init__(self, channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.refine = nn.Sequential(
            ConvNormAct2d(channels, channels, kernel_size=3, dropout=dropout),
            ResidualConvBlock2d(channels, dropout=dropout),
            ResidualConvBlock2d(channels, dropout=dropout),
            nn.Conv2d(channels, channels, kernel_size=1),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Refine [B, H, W, D] embeddings and preserve the same shape."""
        if x.dim() != 4:
            raise ValueError(f"Expected [B, H, W, D], got shape {tuple(x.shape)}")
        features = x.permute(0, 3, 1, 2).contiguous()
        features = self.refine(features)
        return features.permute(0, 2, 3, 1).contiguous()


class VegetationEncoder(nn.Module):
    """Semantic vegetation encoder for ecological temporal representation.

    Pipeline:
        [B, T, 12, H, W]
        -> semantic ecological tokenization [B * H * W, T, d_model]
        -> uncertainty-aware temporal transformer
        -> uncertainty-weighted temporal pooling
        -> optional local spatial refinement
        -> ecological embedding [B, H, W, embed_dim]
    """

    def __init__(
        self,
        in_channels: int = 12,
        d_model: int = 128,
        embed_dim: int = 128,
        depth: int = 4,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        max_temporal_steps: int = 240,
        max_pixels_per_chunk: int = 8192,
        ecological_dim: int = 96,
        qa_cont_dim: int = 24,
        fill_method_dim: int = 16,
        mask_reason_dim: int = 24,
        use_spatial_refinement: bool = True,
        uncertainty_config: VegetationUncertaintyConfig | None = None,
    ) -> None:
        super().__init__()
        if in_channels != 12:
            raise ValueError("VegetationEncoder expects exactly 12 channels.")

        uncertainty_config = uncertainty_config or VegetationUncertaintyConfig()
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        self.max_pixels_per_chunk = max_pixels_per_chunk
        self.use_spatial_refinement = use_spatial_refinement

        self.tokenization = EcologicalTokenization(
            d_model=d_model,
            ecological_dim=ecological_dim,
            qa_cont_dim=qa_cont_dim,
            fill_method_dim=fill_method_dim,
            mask_reason_dim=mask_reason_dim,
            valid_obs_scale=uncertainty_config.valid_obs_scale,
            gap_length_scale=uncertainty_config.gap_length_scale,
        )
        self.confidence = VegetationTokenConfidence(uncertainty_config)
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
                    uncertainty_bias_scale=1.25,
                )
                for _ in range(depth)
            ]
        )
        self.temporal_pool = UncertaintyWeightedTemporalPooling(d_model)
        self.spatial_refinement = (
            SpatialRefinementBlock(d_model, dropout=dropout)
            if use_spatial_refinement
            else nn.Identity()
        )
        self.output_projection = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, embed_dim),
            nn.GELU(),
            nn.LayerNorm(embed_dim),
        )

    def _encode_pixel_sequences(self, pixel_sequences: Tensor) -> Tensor:
        """Encode [N, T, 12] pixel sequences into pooled [N, d_model]."""
        confidence = self.confidence(pixel_sequences)
        tokens = self.tokenization(pixel_sequences)
        tokens = self.position(tokens)

        for block in self.blocks:
            tokens = block(tokens, token_confidence=confidence)

        return self.temporal_pool(tokens, token_confidence=confidence)

    def input_diagnostics(
        self,
        x: Tensor,
        ndvi_nodata_value: float = -9999.0,
    ) -> dict[str, object]:
        """Summarize vegetation input QA and confidence before encoding.

        Args:
            x: Vegetation tensor with shape [B, T, 12, H, W].
            ndvi_nodata_value: Sentinel value to test in ``NDVI_filled``.

        Returns:
            Dictionary containing FILL_METHOD proportions, MASK_REASON
            proportions, confidence min/mean/max, and NDVI_filled nodata count.
        """
        if x.dim() != 5:
            raise ValueError(f"Expected [B, T, C, H, W], got shape {tuple(x.shape)}")
        if x.shape[2] != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} channels, got {x.shape[2]}.")

        batch_size, time_steps, channels, height, width = x.shape
        pixel_sequences = x.permute(0, 3, 4, 1, 2).reshape(
            batch_size * height * width,
            time_steps,
            channels,
        )

        with torch.no_grad():
            confidence = self.confidence(pixel_sequences)
            fill_method = remap_fill_method(pixel_sequences[..., FILL_METHOD_CHANNEL])
            mask_reason = remap_mask_reason(pixel_sequences[..., MASK_REASON_CHANNEL])

        ndvi_filled = x[:, :, 0]
        ndvi_nodata = torch.isclose(
            ndvi_filled.float(),
            torch.as_tensor(
                ndvi_nodata_value,
                dtype=ndvi_filled.dtype if ndvi_filled.is_floating_point() else torch.float32,
                device=ndvi_filled.device,
            ).float(),
        )
        ndvi_total = int(ndvi_filled.numel())
        ndvi_nodata_count = int(ndvi_nodata.sum().item())

        return {
            "shape": tuple(x.shape),
            "fill_method": _category_distribution(fill_method, FILL_METHOD_LABELS),
            "mask_reason": _category_distribution(mask_reason, MASK_REASON_LABELS),
            "confidence": {
                "min": float(confidence.min().item()),
                "mean": float(confidence.mean().item()),
                "max": float(confidence.max().item()),
            },
            "ndvi_filled_nodata": {
                "value": float(ndvi_nodata_value),
                "count": ndvi_nodata_count,
                "ratio": float(ndvi_nodata_count / max(ndvi_total, 1)),
                "present": bool(ndvi_nodata_count > 0),
            },
        }

    def forward(self, x: Tensor) -> Tensor:
        """Encode vegetation time series.

        Args:
            x: Vegetation tensor with shape [B, T, 12, H, W].

        Returns:
            Pixel-wise vegetation embeddings with shape [B, H, W, embed_dim].
        """
        if x.dim() != 5:
            raise ValueError(f"Expected [B, T, C, H, W], got shape {tuple(x.shape)}")

        batch_size, time_steps, channels, height, width = x.shape
        if channels != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} channels, got {channels}.")

        # [B, T, C, H, W] -> [B * H * W, T, C]
        pixel_sequences = x.permute(0, 3, 4, 1, 2).reshape(
            batch_size * height * width,
            time_steps,
            channels,
        )
        pooled = chunked_apply(
            pixel_sequences,
            self._encode_pixel_sequences,
            self.max_pixels_per_chunk,
        )
        pooled_grid = pooled.view(batch_size, height, width, -1)
        refined_grid = self.spatial_refinement(pooled_grid)
        return self.output_projection(refined_grid)


def _count_trainable_parameters(module: nn.Module) -> int:
    """Return the number of trainable parameters."""
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)


def _dummy_forward_test() -> None:
    """Run a unit-test style vegetation encoder forward pass."""
    torch.manual_seed(7)
    embed_dim = 48
    model = VegetationEncoder(d_model=32, embed_dim=embed_dim, depth=2, num_heads=4)
    x = torch.randn(2, 12, 12, 8, 7)

    # Most tokens represent original valid observations.
    x[:, :, VALID_OBS_COUNT_CHANNEL] = 4.0
    x[:, :, FILL_METHOD_CHANNEL] = 0.0
    x[:, :, TEMPORAL_GAP_LENGTH_CHANNEL] = 0.0
    x[:, :, MASK_REASON_CHANNEL] = 0.0

    # One month is reconstructed from cloud gaps and must keep non-zero confidence.
    x[:, 3, VALID_OBS_COUNT_CHANNEL] = 0.0
    x[:, 3, FILL_METHOD_CHANNEL] = 1.0
    x[:, 3, TEMPORAL_GAP_LENGTH_CHANNEL] = 1.0
    x[:, 3, MASK_REASON_CHANNEL] = 1.0

    filled_confidence = model.confidence(x[:, :, :, 0, 0])
    assert torch.all(filled_confidence[:, 3] > 0.0)

    y = model(x)
    assert y.shape == (2, 8, 7, embed_dim), y.shape
    assert torch.isfinite(y).all()
    print(
        "VegetationEncoder dummy forward passed:",
        tuple(y.shape),
        f"trainable_params={_count_trainable_parameters(model):,}",
    )


if __name__ == "__main__":
    _dummy_forward_test()
