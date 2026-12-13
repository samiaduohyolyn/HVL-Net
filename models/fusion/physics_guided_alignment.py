"""Physics-guided vegetation-climate cross-scale alignment.

The module keeps vegetation embeddings as the ecological state carrier and
uses climate embeddings plus climate physical indicators to refine that state.
Landcover fusion and boundary decoding intentionally remain outside this file.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from models.encoders.vegetation.encoder import VegetationTokenConfidence, remap_fill_method


CLIMATE_FEATURE_ORDER = ("ppt", "tmax", "tmin", "vpd", "soil", "pet")


def _resize_channel_last(x: Tensor, size: tuple[int, int]) -> Tensor:
    """Bilinearly resize a [B, H, W, D] tensor and keep channel-last layout."""
    if tuple(x.shape[1:3]) == tuple(size):
        return x
    resized = F.interpolate(
        x.permute(0, 3, 1, 2),
        size=size,
        mode="bilinear",
        align_corners=False,
    )
    return resized.permute(0, 2, 3, 1).contiguous()


class ClimatePhysicalDescriptor(nn.Module):
    """Project lag-aware vegetation-climate physics into descriptor embeddings.

    If monthly TerraClimate inputs are provided, the descriptor contains
    pooled climate lag indicators and cumulative water-memory indicators at
    the native climate grid before resizing to the vegetation grid. If monthly
    inputs are unavailable, an MLP builds a learned physical proxy from the
    aligned climate embedding.
    """

    driver_names = ("ppt", "water_balance", "soil", "neg_vpd")
    driver_count = len(driver_names)
    # Per driver and lag: forcing anomaly magnitude, NDVI response, EVI
    # response, NDVI/EVI direction agreement, effective temporal support.
    driver_feature_dim = 5
    lag_indicator_dim = driver_count * driver_feature_dim
    cumulative_indicator_dim = 5
    indicator_dim = lag_indicator_dim + cumulative_indicator_dim

    def __init__(
        self,
        embed_dim: int,
        hidden_dim: int | None = None,
        lag_months: tuple[int, ...] = (0, 1, 2),
        use_lagged_physics: bool = True,
        use_hydrothermal_balance_descriptor: bool = True,
        use_water_stress_descriptor: bool = True,
        use_cumulative_water_memory_descriptor: bool = True,
        lag_pooling: str = "attention",
        lag_response_prior_strength: float = 0.25,
        lag_attention_temperature: float = 0.75,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if embed_dim <= 0:
            raise ValueError("embed_dim must be positive.")
        if not lag_months:
            raise ValueError("lag_months must contain at least one lag.")
        if any(not isinstance(lag, int) or lag < 0 for lag in lag_months):
            raise ValueError("lag_months must contain non-negative integer lags.")
        if len(set(lag_months)) != len(lag_months):
            raise ValueError("lag_months must not contain duplicate lags.")
        if lag_pooling not in {"mean", "attention"}:
            raise ValueError("lag_pooling must be one of {'mean', 'attention'}.")
        if float(lag_response_prior_strength) < 0.0:
            raise ValueError("lag_response_prior_strength must be non-negative.")
        if float(lag_attention_temperature) <= 0.0:
            raise ValueError("lag_attention_temperature must be positive.")

        hidden_dim = hidden_dim or max(embed_dim, 32)
        self.embed_dim = int(embed_dim)
        self.lag_months = tuple(lag_months)
        self.use_lagged_physics = bool(use_lagged_physics)
        self.use_hydrothermal_balance_descriptor = bool(use_hydrothermal_balance_descriptor)
        self.use_water_stress_descriptor = bool(use_water_stress_descriptor)
        self.use_cumulative_water_memory_descriptor = bool(use_cumulative_water_memory_descriptor)
        self.lag_pooling = lag_pooling
        self.lag_response_prior_strength = float(lag_response_prior_strength)
        self.lag_attention_temperature = float(lag_attention_temperature)
        self.eps = float(eps)
        self.vegetation_confidence = VegetationTokenConfidence()
        driver_mask = torch.ones(self.driver_count, dtype=torch.float32)
        if not self.use_hydrothermal_balance_descriptor:
            driver_mask[1] = 0.0
        if not self.use_water_stress_descriptor:
            driver_mask[2:] = 0.0
        self.active_driver_count = max(int(driver_mask.count_nonzero().item()), 1)
        lag_mask = driver_mask[:, None].expand(
            self.driver_count,
            self.driver_feature_dim,
        ).reshape(-1)
        cumulative_mask = torch.full(
            (self.cumulative_indicator_dim,),
            float(self.use_cumulative_water_memory_descriptor),
            dtype=torch.float32,
        )
        self.register_buffer("lag_indicator_mask", lag_mask, persistent=True)
        self.register_buffer("driver_mask", driver_mask, persistent=True)
        self.register_buffer("cumulative_indicator_mask", cumulative_mask, persistent=True)
        self.lag_score_mlp = nn.Sequential(
            nn.LayerNorm(self.driver_feature_dim),
            nn.Linear(self.driver_feature_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        # Start from the signed ecological prior; the learned scorer takes over
        # only when training provides consistent evidence.
        nn.init.zeros_(self.lag_score_mlp[-1].weight)
        nn.init.zeros_(self.lag_score_mlp[-1].bias)
        # A driver-specific linear term makes lag selection genuinely
        # driver-wise; a constant driver bias would cancel inside softmax over
        # the lag axis and would therefore be unidentifiable.
        self.driver_score_weight = nn.Parameter(
            torch.zeros(self.driver_count, self.driver_feature_dim)
        )
        self.indicator_projection = nn.Sequential(
            nn.LayerNorm(self.indicator_dim),
            nn.Linear(self.indicator_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )
        self.learned_proxy = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )

    @staticmethod
    def _stat_number(
        climate_stats: Mapping[str, Mapping[str, Any]],
        variable: str,
        name: str,
    ) -> float:
        """Read one normalization statistic from dataset metadata."""
        try:
            value = climate_stats[variable][name]
        except KeyError as exc:
            raise ValueError(f"Missing climate_stats[{variable!r}][{name!r}].") from exc
        if isinstance(value, Tensor):
            value = value.detach().cpu().item()
        return float(value)

    def _denormalize(
        self,
        x_climate: Tensor,
        climate_stats: Mapping[str, Mapping[str, Any]] | None,
    ) -> Tensor:
        """Restore dataset-standardized climate variables when stats exist."""
        climate = torch.nan_to_num(x_climate, nan=0.0, posinf=0.0, neginf=0.0)
        if climate_stats is None:
            return climate

        means = [
            self._stat_number(climate_stats, variable, "mean")
            for variable in CLIMATE_FEATURE_ORDER
        ]
        stds = [
            max(self._stat_number(climate_stats, variable, "std"), self.eps)
            for variable in CLIMATE_FEATURE_ORDER
        ]
        mean = climate.new_tensor(means).view(1, 1, len(CLIMATE_FEATURE_ORDER), 1, 1)
        std = climate.new_tensor(stds).view(1, 1, len(CLIMATE_FEATURE_ORDER), 1, 1)
        return climate * std + mean

    def _normalize_water_stress(self, water_stress: Tensor) -> Tensor:
        """Standardize water-stress maps per sample/lag over spatial pixels."""
        flattened = water_stress.flatten(start_dim=-2)
        mean = flattened.mean(dim=-1).unsqueeze(-1).unsqueeze(-1)
        std = flattened.std(dim=-1, unbiased=False).unsqueeze(-1).unsqueeze(-1)
        std = std.clamp_min(self.eps)
        normalized = (water_stress - mean) / std
        return torch.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0)

    def _validate_climate_sequence(self, x_climate: Tensor) -> None:
        """Validate native monthly TerraClimate tensor contract."""
        if x_climate.dim() != 5:
            raise ValueError(f"Expected x_climate [B, T, 6, H, W], got {tuple(x_climate.shape)}.")
        if x_climate.shape[2] != len(CLIMATE_FEATURE_ORDER):
            raise ValueError(f"Expected x_climate with 6 climate channels, got {x_climate.shape[2]}.")

    def _validate_vegetation_sequence(self, x_vegetation: Tensor, x_climate: Tensor) -> None:
        """Validate co-registered monthly inputs used for process pairing."""
        if x_vegetation.dim() != 5:
            raise ValueError(
                f"Expected x_vegetation [B, T, C, H, W], got {tuple(x_vegetation.shape)}."
            )
        if x_vegetation.shape[2] < 2:
            raise ValueError("x_vegetation must contain NDVI_filled and EVI_filled channels.")
        if x_vegetation.shape[:2] != x_climate.shape[:2]:
            raise ValueError(
                "x_vegetation and x_climate must share batch and ordered monthly time dimensions; "
                f"got {tuple(x_vegetation.shape[:2])} and {tuple(x_climate.shape[:2])}."
            )
        if tuple(x_vegetation.shape[-2:]) != tuple(x_climate.shape[-2:]):
            raise ValueError(
                "Process climate must cover the exact vegetation grid; broad native climate "
                "context cannot be resized and treated as pixelwise aligned. Got "
                f"vegetation={tuple(x_vegetation.shape[-2:])}, "
                f"climate={tuple(x_climate.shape[-2:])}."
            )

    @staticmethod
    def _standardize_over_time(values: Tensor, weights: Tensor, eps: float) -> Tensor:
        """Weighted temporal standardization for [B,T,H,W,(C)] tensors."""
        while weights.dim() < values.dim():
            weights = weights.unsqueeze(-1)
        denominator = weights.sum(dim=1, keepdim=True).clamp_min(1.0)
        mean = (values * weights).sum(dim=1, keepdim=True) / denominator
        centered = values - mean
        variance = (centered.square() * weights).sum(dim=1, keepdim=True) / denominator
        return centered / variance.clamp_min(float(eps) ** 2).sqrt()

    def _weighted_harmonic_anomaly(self, values: Tensor, weights: Tensor) -> Tensor:
        """Remove a weighted annual harmonic from [B,T,C,H,W] sequences.

        This operation has the same contract for 72-month training inputs and
        12-month evaluation inputs. It prevents the common annual cycle from
        being rewarded as a vegetation response lag without estimating any
        statistics from labels or from the validation/test target.
        """
        if values.dim() != 5 or weights.dim() != 4:
            raise ValueError("Expected values [B,T,C,H,W] and weights [B,T,H,W].")
        if values.shape[:2] != weights.shape[:2] or values.shape[-2:] != weights.shape[-2:]:
            raise ValueError("Harmonic values and weights must share batch/time/spatial axes.")
        values = torch.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        weights = torch.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 1.0)
        batch, steps, channels, height, width = values.shape
        if steps < 6:
            values_last = values.permute(0, 1, 3, 4, 2)
            centered = self._standardize_over_time(values_last, weights, self.eps)
            return centered.permute(0, 1, 4, 2, 3).contiguous()

        phase = 2.0 * math.pi * torch.arange(
            steps,
            device=values.device,
            dtype=values.dtype,
        ) / 12.0
        design = torch.stack((torch.ones_like(phase), torch.sin(phase), torch.cos(phase)), dim=-1)
        response = values.permute(0, 2, 3, 4, 1).contiguous()
        expanded_weights = weights.permute(0, 2, 3, 1).unsqueeze(1).expand(
            batch,
            channels,
            height,
            width,
            steps,
        )
        gram = torch.einsum("bchwt,tk,tl->bchwkl", expanded_weights, design, design)
        rhs = torch.einsum("bchwt,bchwt,tk->bchwk", expanded_weights, response, design)
        ridge = torch.eye(3, device=values.device, dtype=values.dtype).view(1, 1, 1, 1, 3, 3)
        # The harmonic fit is deterministic input preprocessing, not a learned
        # layer.  Stop gradients through the tiny weighted linear solve: its
        # backward is unnecessarily ill-conditioned in low-support pixels,
        # while gradients still pass through ``response - fitted``.
        with torch.no_grad():
            coefficients = torch.linalg.solve(
                (gram + 1.0e-4 * ridge).float(),
                rhs.float().unsqueeze(-1),
            ).squeeze(-1).to(dtype=values.dtype)
        fitted = torch.einsum("bchwk,tk->bchwt", coefficients, design)
        anomalies = torch.where(expanded_weights > 0.0, response - fitted, torch.zeros_like(response))
        return anomalies.permute(0, 4, 1, 2, 3).contiguous()

    def _vegetation_response_on_climate_grid(
        self,
        x_vegetation: Tensor,
        climate_size: tuple[int, int],
    ) -> tuple[Tensor, Tensor]:
        """Return separate NDVI/EVI responses and process-only QA confidence."""
        batch, steps, channels, height, width = x_vegetation.shape
        response = torch.nan_to_num(
            x_vegetation[:, :, :2],
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        if channels >= 12:
            confidence = self.vegetation_confidence(
                x_vegetation.permute(0, 1, 3, 4, 2).contiguous()
            )
            # Climate-reconstructed vegetation is useful to the state encoder,
            # but using it in V-C correlation would be circular because climate
            # already generated that value.
            confidence = torch.where(
                remap_fill_method(x_vegetation[:, :, 9]) == 2,
                torch.zeros_like(confidence),
                confidence,
            )
        else:
            confidence = torch.isfinite(x_vegetation[:, :, :2]).all(dim=2).float()
        response = F.interpolate(
            response.reshape(batch * steps, 2, height, width),
            size=climate_size,
            mode="bilinear",
            align_corners=False,
        ).reshape(batch, steps, 2, *climate_size)
        confidence = F.interpolate(
            confidence.reshape(batch * steps, 1, height, width).float(),
            size=climate_size,
            mode="bilinear",
            align_corners=False,
        ).reshape(batch, steps, *climate_size)
        return response, confidence.clamp(0.0, 1.0)

    def _climate_validity_on_native_grid(
        self,
        climate_valid_mask: Tensor | None,
        x_climate: Tensor,
    ) -> Tensor:
        """Return monthly raw-climate support [B,T,Hc,Wc] in [0,1]."""
        batch, steps, _channels, height, width = x_climate.shape
        if climate_valid_mask is None:
            return x_climate.new_ones((batch, steps, height, width))
        validity = torch.nan_to_num(
            climate_valid_mask.to(device=x_climate.device, dtype=x_climate.dtype),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).clamp(0.0, 1.0)
        if validity.dim() == 5:
            if tuple(validity.shape[:2]) != (batch, steps):
                raise ValueError(
                    "Temporal climate_valid_mask must share x_climate batch/time dimensions; "
                    f"got {tuple(validity.shape[:2])} and {(batch, steps)}."
                )
            validity = validity.mean(dim=2)
        elif validity.dim() == 4:
            if validity.shape[0] != batch:
                raise ValueError("climate_valid_mask batch size must match x_climate.")
            validity = validity.mean(dim=1, keepdim=True).expand(batch, steps, *validity.shape[-2:])
        elif validity.dim() == 3:
            if validity.shape[0] != batch:
                raise ValueError("climate_valid_mask batch size must match x_climate.")
            validity = validity.unsqueeze(1).expand(batch, steps, *validity.shape[-2:])
        else:
            raise ValueError(
                "climate_valid_mask must have shape [B,T,C,H,W], [B,C,H,W], or [B,H,W]."
            )
        if tuple(validity.shape[-2:]) != (height, width):
            validity = F.interpolate(
                validity.reshape(batch * steps, 1, *validity.shape[-2:]),
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            ).reshape(batch, steps, height, width)
        return validity.clamp(0.0, 1.0)

    def _process_sequences(
        self,
        x_climate: Tensor,
        x_vegetation: Tensor,
        climate_validity: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Build dimensionless, seasonally adjusted co-registered sequences."""
        self._validate_climate_sequence(x_climate)
        self._validate_vegetation_sequence(x_vegetation, x_climate)
        climate_size = tuple(int(value) for value in x_climate.shape[-2:])
        vegetation, vegetation_confidence = self._vegetation_response_on_climate_grid(
            x_vegetation,
            climate_size,
        )
        drivers = torch.stack(
            (
                x_climate[:, :, 0],
                x_climate[:, :, 0] - x_climate[:, :, 5],
                x_climate[:, :, 4],
                -x_climate[:, :, 3],
            ),
            dim=2,
        )
        vegetation_anomaly = self._weighted_harmonic_anomaly(
            vegetation,
            vegetation_confidence,
        )
        driver_anomaly = self._weighted_harmonic_anomaly(drivers, climate_validity)
        vegetation_anomaly = self._standardize_over_time(
            vegetation_anomaly.permute(0, 1, 3, 4, 2),
            vegetation_confidence,
            self.eps,
        ).permute(0, 1, 4, 2, 3).contiguous()
        driver_anomaly = self._standardize_over_time(
            driver_anomaly.permute(0, 1, 3, 4, 2),
            climate_validity,
            self.eps,
        ).permute(0, 1, 4, 2, 3).contiguous()
        vegetation_support = vegetation_confidence.mean(dim=1).clamp(0.0, 1.0)
        climate_support = climate_validity.mean(dim=1).clamp(0.0, 1.0)
        base_reliability = torch.sqrt((vegetation_support * climate_support).clamp_min(0.0))
        return (
            vegetation_anomaly,
            driver_anomaly,
            vegetation_confidence,
            climate_validity,
            base_reliability,
        )

    def _paired_driver_features(
        self,
        vegetation_anomaly: Tensor,
        driver_anomaly: Tensor,
        observation_weights: Tensor,
    ) -> Tensor:
        """Return [B,H,W,driver,feature] signed response evidence."""
        vegetation_last = vegetation_anomaly.permute(0, 1, 3, 4, 2)
        driver_last = driver_anomaly.permute(0, 1, 3, 4, 2)
        vegetation_z = self._standardize_over_time(
            vegetation_last,
            observation_weights,
            self.eps,
        )
        driver_z = self._standardize_over_time(
            driver_last,
            observation_weights,
            self.eps,
        )
        denominator = observation_weights.sum(dim=1).clamp_min(1.0)
        correlations = (
            vegetation_z.unsqueeze(-1)
            * driver_z.unsqueeze(-2)
            * observation_weights[..., None, None]
        ).sum(dim=1) / denominator[..., None, None]
        correlations = torch.nan_to_num(
            correlations,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).clamp(-1.0, 1.0)
        ndvi_response = correlations[..., 0, :]
        evi_response = correlations[..., 1, :]
        agreement = (1.0 - 0.5 * (ndvi_response - evi_response).abs()).clamp(0.0, 1.0)
        squared_sum = observation_weights.square().sum(dim=1).clamp_min(self.eps)
        effective_count = denominator.square() / squared_sum
        support = (effective_count / max(float(observation_weights.shape[1]), 1.0)).clamp(0.0, 1.0)
        magnitude = (
            driver_anomaly.abs() * observation_weights.unsqueeze(2)
        ).sum(dim=1) / denominator.unsqueeze(1)
        magnitude = magnitude.permute(0, 2, 3, 1).contiguous()
        features = torch.stack(
            (
                magnitude,
                ndvi_response,
                evi_response,
                agreement,
                support.unsqueeze(-1).expand_as(agreement),
            ),
            dim=-1,
        )
        return torch.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

    def _lag_features_from_anomalies(
        self,
        vegetation_anomaly: Tensor,
        driver_anomaly: Tensor,
        vegetation_confidence: Tensor,
        climate_validity: Tensor,
        lag_months: tuple[int, ...],
    ) -> Tensor:
        time_steps = int(driver_anomaly.shape[1])
        lag_features: list[Tensor] = []
        for lag in lag_months:
            if lag >= time_steps:
                raise ValueError(f"Lag {lag} requires more than {time_steps} monthly steps.")
            driver_sequence = driver_anomaly[:, : time_steps - lag]
            vegetation_sequence = vegetation_anomaly[:, lag:]
            paired_weights = vegetation_confidence[:, lag:] * climate_validity[:, : time_steps - lag]
            lag_features.append(
                self._paired_driver_features(
                    vegetation_sequence,
                    driver_sequence,
                    paired_weights,
                )
            )
        return torch.stack(lag_features, dim=1)

    def _compute_lagged_indicators(
        self,
        x_climate: Tensor,
        x_vegetation: Tensor,
        lag_months: tuple[int, ...],
        climate_validity: Tensor | None = None,
        return_reliability: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Compute driver-specific lag evidence [B,L,H,W,4,5]."""
        self._validate_climate_sequence(x_climate)
        self._validate_vegetation_sequence(x_vegetation, x_climate)
        if climate_validity is None:
            climate_validity = x_climate.new_ones(
                (x_climate.shape[0], x_climate.shape[1], *x_climate.shape[-2:])
            )
        (
            vegetation_anomaly,
            driver_anomaly,
            vegetation_confidence,
            climate_validity,
            base_reliability,
        ) = self._process_sequences(x_climate, x_vegetation, climate_validity)
        stacked = self._lag_features_from_anomalies(
            vegetation_anomaly,
            driver_anomaly,
            vegetation_confidence,
            climate_validity,
            lag_months,
        )
        if not return_reliability:
            return stacked
        return stacked, base_reliability.clamp(0.0, 1.0)

    def _pool_lag_indicators(self, lag_indicators: Tensor) -> tuple[Tensor, Tensor | None]:
        """Pool each ecological driver over lag independently."""
        if (
            lag_indicators.dim() != 6
            or lag_indicators.shape[-2:] != (self.driver_count, self.driver_feature_dim)
        ):
            raise ValueError("Expected lag_indicators [B,L,H,W,4,5].")
        mask = self.driver_mask.to(lag_indicators).view(1, 1, 1, 1, self.driver_count, 1)
        lag_indicators = lag_indicators * mask
        if self.lag_pooling == "mean":
            pooled = lag_indicators.mean(dim=1)
            return pooled.flatten(start_dim=-2), None

        learned_scores = self.lag_score_mlp(lag_indicators).squeeze(-1)
        learned_scores = learned_scores + (
            lag_indicators
            * self.driver_score_weight.view(
                1,
                1,
                1,
                1,
                self.driver_count,
                self.driver_feature_dim,
            )
        ).sum(dim=-1)
        signed_consensus = 0.5 * (lag_indicators[..., 1] + lag_indicators[..., 2])
        response_prior = signed_consensus * lag_indicators[..., 3] * lag_indicators[..., 4]
        response_centered = response_prior - response_prior.mean(dim=1, keepdim=True)
        response_scale = response_centered.square().mean(dim=1, keepdim=True).add(self.eps).sqrt()
        response_prior = response_centered / response_scale
        scores = learned_scores + self.lag_response_prior_strength * response_prior
        scores = scores / self.lag_attention_temperature
        weights = torch.softmax(scores.float(), dim=1).to(dtype=lag_indicators.dtype)
        pooled = torch.sum(weights.unsqueeze(-1) * lag_indicators, dim=1)
        return pooled.flatten(start_dim=-2), weights

    def _cumulative_water_memory_indicators(
        self,
        vegetation_anomaly: Tensor,
        driver_anomaly: Tensor,
        vegetation_confidence: Tensor,
        climate_validity: Tensor,
    ) -> Tensor:
        """Return dimensionless 3-month water-balance memory evidence."""
        batch, steps, _drivers, height, width = driver_anomaly.shape
        if steps < 3:
            return driver_anomaly.new_zeros((batch, height, width, self.cumulative_indicator_dim))
        water_balance = driver_anomaly[:, :, 1]
        cumulative = water_balance.unfold(1, 3, 1).sum(dim=-1).unsqueeze(2)
        memory_validity = climate_validity.unfold(1, 3, 1).amin(dim=-1)
        paired_weights = vegetation_confidence[:, 2:] * memory_validity
        memory_features = self._paired_driver_features(
            vegetation_anomaly[:, 2:],
            cumulative,
            paired_weights,
        )
        return memory_features[..., 0, :]

    def _physical_indicators(
        self,
        x_climate: Tensor,
        x_vegetation: Tensor,
        climate_stats: Mapping[str, Mapping[str, Any]] | None,
        climate_valid_mask: Tensor | None = None,
        return_reliability: bool = False,
    ) -> tuple[Tensor, Tensor | None] | tuple[Tensor, Tensor | None, Tensor]:
        """Compute seasonally adjusted driver-wise process maps [B,H,W,25]."""
        self._validate_climate_sequence(x_climate)
        climate = self._denormalize(x_climate, climate_stats)
        climate_validity = self._climate_validity_on_native_grid(climate_valid_mask, x_climate)
        (
            vegetation_anomaly,
            driver_anomaly,
            vegetation_confidence,
            climate_validity,
            base_reliability,
        ) = self._process_sequences(
            climate,
            x_vegetation,
            climate_validity,
        )
        active_lags = self.lag_months if self.use_lagged_physics else (0,)
        lag_indicators = self._lag_features_from_anomalies(
            vegetation_anomaly,
            driver_anomaly,
            vegetation_confidence,
            climate_validity,
            active_lags,
        )
        lag_pooled, lag_weights = self._pool_lag_indicators(lag_indicators)
        if not self.use_lagged_physics:
            lag_weights = None
        cumulative_memory = self._cumulative_water_memory_indicators(
            vegetation_anomaly,
            driver_anomaly,
            vegetation_confidence,
            climate_validity,
        )
        cumulative_memory = cumulative_memory * self.cumulative_indicator_mask.to(
            device=cumulative_memory.device,
            dtype=cumulative_memory.dtype,
        )
        indicators = torch.cat((lag_pooled, cumulative_memory), dim=-1)
        result = torch.nan_to_num(indicators, nan=0.0, posinf=0.0, neginf=0.0)
        pooled_driver_features = lag_pooled.reshape(
            *lag_pooled.shape[:-1],
            self.driver_count,
            self.driver_feature_dim,
        )
        signed_consensus = 0.5 * (
            pooled_driver_features[..., 1] + pooled_driver_features[..., 2]
        )
        driver_evidence_quality = (
            signed_consensus.clamp(0.0, 1.0)
            * pooled_driver_features[..., 3]
            * pooled_driver_features[..., 4]
            * self.driver_mask.to(pooled_driver_features)
        )
        # Ecological response is locally limiting-factor dependent: one or two
        # well-supported drivers can be informative even if all four drivers
        # are not active at that pixel. A top-2 mean is less brittle than the
        # old all-driver mean and less noise-sensitive than a hard maximum.
        top_driver_count = min(2, self.active_driver_count)
        evidence_quality = driver_evidence_quality.topk(
            k=top_driver_count,
            dim=-1,
        ).values.mean(dim=-1)
        # Keep reliability linear near zero. ``sqrt(quality)`` has an infinite
        # derivative at zero and produced non-finite climate gradients in
        # low-evidence pixels.
        process_reliability = base_reliability * evidence_quality.clamp(0.0, 1.0)
        if return_reliability:
            return result, lag_weights, process_reliability
        return result, lag_weights

    def forward(
        self,
        z_climate_aligned: Tensor,
        x_climate: Tensor | None = None,
        x_vegetation: Tensor | None = None,
        climate_stats: Mapping[str, Mapping[str, Any]] | None = None,
        climate_valid_mask: Tensor | None = None,
        return_lag_weights: bool = False,
        return_reliability: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor | None] | tuple[Tensor, Tensor | None, Tensor]:
        """Build physical descriptor embeddings on the vegetation grid.

        Args:
            z_climate_aligned: Aligned climate embeddings [B, Hv, Wv, D].
            x_climate: Optional monthly climate tensor [B, T, 6, Hc, Wc].
            x_vegetation: Monthly vegetation tensor [B,T,C,Hv,Wv] used to
                construct explicit vegetation(t)-climate(t-lag) interactions.
            climate_stats: Optional dataset normalization dictionary.
            climate_valid_mask: Raw monthly climate support used in physical
                summaries and lag-response weights.
            return_lag_weights: Return native-grid lag diagnostics when True.

        Returns:
            Physical descriptor tensor [B, Hv, Wv, D]. With
            ``return_lag_weights=True`` also returns driver-wise lag weights
            with shape [B,L,Hv,Wv,4], or ``None`` for the learned proxy/mean
            path.
        """
        if z_climate_aligned.dim() != 4:
            raise ValueError(
                "Expected z_climate_aligned [B, H, W, D], "
                f"got {tuple(z_climate_aligned.shape)}."
            )
        if z_climate_aligned.shape[-1] != self.embed_dim:
            raise ValueError(
                f"Expected climate embedding dim {self.embed_dim}, got {z_climate_aligned.shape[-1]}."
            )

        if x_climate is None:
            proxy = self.learned_proxy(z_climate_aligned)
            if return_reliability:
                reliability = proxy.new_ones((*proxy.shape[:3], 1))
                return proxy, None, reliability
            return (proxy, None) if return_lag_weights else proxy
        if x_climate.shape[0] != z_climate_aligned.shape[0]:
            raise ValueError("x_climate and z_climate_aligned batch sizes must match.")
        if x_vegetation is None:
            raise ValueError(
                "x_vegetation is required with x_climate so lagged physics uses explicit V(t)-C(t-lag) pairs."
            )

        indicator_maps, lag_weights, process_reliability = self._physical_indicators(
            x_climate,
            x_vegetation,
            climate_stats,
            climate_valid_mask=climate_valid_mask,
            return_reliability=True,
        )
        descriptor = self.indicator_projection(indicator_maps)
        descriptor = _resize_channel_last(descriptor, tuple(z_climate_aligned.shape[1:3]))
        descriptor = torch.nan_to_num(descriptor, nan=0.0, posinf=0.0, neginf=0.0)
        if return_reliability:
            reliability = F.interpolate(
                process_reliability.unsqueeze(1),
                size=tuple(z_climate_aligned.shape[1:3]),
                mode="bilinear",
                align_corners=False,
            ).permute(0, 2, 3, 1).contiguous()
            return descriptor, lag_weights, reliability.clamp(0.0, 1.0)
        return (descriptor, lag_weights) if return_lag_weights else descriptor


class PhysicsGuidedCrossAttention(nn.Module):
    """Cross attention from vegetation tokens to aligned climate tokens.

    Physics descriptors and vegetation queries jointly determine an additive
    pairwise bias.  The default sliding local neighborhood preserves geographic
    alignment and avoids patch-wide climate mixing.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 4,
        dropout: float = 0.0,
        lambda_physics: float = 1.0,
        local_window_size: int | None = 3,
        max_query_tokens_per_chunk: int | None = 1024,
    ) -> None:
        super().__init__()
        if embed_dim <= 0:
            raise ValueError("embed_dim must be positive.")
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads.")
        if local_window_size is not None and (
            local_window_size <= 0 or local_window_size % 2 == 0
        ):
            raise ValueError("local_window_size must be a positive odd integer or None.")

        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim**-0.5
        self.lambda_physics = float(lambda_physics)
        self.local_window_size = local_window_size
        self.max_query_tokens_per_chunk = max_query_tokens_per_chunk

        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)
        bias_hidden = max(embed_dim // 2, num_heads)
        self.physics_bias = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, bias_hidden),
            nn.GELU(),
            nn.Linear(bias_hidden, num_heads),
        )
        self.query_physics_bias = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, num_heads),
        )
        if self.local_window_size is None:
            self.register_parameter("relative_position_bias", None)
        else:
            self.relative_position_bias = nn.Parameter(
                torch.zeros(num_heads, self.local_window_size * self.local_window_size)
            )
        self.attention_dropout = nn.Dropout(dropout)
        self.output = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.Dropout(dropout),
        )
        nn.init.zeros_(self.output[0].weight)
        nn.init.zeros_(self.output[0].bias)

    def _split_heads(self, tokens: Tensor) -> Tensor:
        """Convert [B, N, D] tokens to [B, heads, N, d_head]."""
        batch_size, token_count, _ = tokens.shape
        return tokens.view(batch_size, token_count, self.num_heads, self.head_dim).transpose(1, 2)

    def _attention_tokens(
        self,
        query_tokens: Tensor,
        climate_tokens: Tensor,
        physics_tokens: Tensor,
        key_valid: Tensor | None = None,
    ) -> Tensor:
        """Attend one token set and return deltas with shape [B, Nq, D]."""
        if query_tokens.shape[-1] != self.embed_dim:
            raise ValueError("query token embedding dimension does not match the attention module.")
        if climate_tokens.shape[-1] != self.embed_dim or physics_tokens.shape[-1] != self.embed_dim:
            raise ValueError("climate and physics token embedding dims must match embed_dim.")
        if climate_tokens.shape[:2] != physics_tokens.shape[:2]:
            raise ValueError("physics tokens must align with climate key/value tokens.")

        query = self._split_heads(self.query(query_tokens))
        key = self._split_heads(self.key(climate_tokens))
        value = self._split_heads(self.value(climate_tokens))
        key_bias = self.physics_bias(physics_tokens).transpose(1, 2)  # [B, heads, Nk]
        query_bias = self.query_physics_bias(query_tokens).transpose(1, 2)  # [B, heads, Nq]
        if key_valid is not None:
            if key_valid.shape != climate_tokens.shape[:2]:
                raise ValueError("key_valid must have shape [B, Nk].")
            key_valid = key_valid.bool()

        query_count = query.shape[2]
        chunk_size = self.max_query_tokens_per_chunk or query_count
        chunk_size = max(int(chunk_size), 1)
        outputs: list[Tensor] = []
        key_t = key.transpose(-2, -1)
        for start in range(0, query_count, chunk_size):
            stop = min(start + chunk_size, query_count)
            logits = torch.matmul(query[:, :, start:stop], key_t) * self.scale
            pairwise_bias = torch.tanh(
                query_bias[:, :, start:stop, None] + key_bias[:, :, None, :]
            )
            logits = logits + self.lambda_physics * pairwise_bias
            if key_valid is not None:
                logits = logits.masked_fill(~key_valid[:, None, None, :], -1.0e4)
            attention = torch.softmax(logits.float(), dim=-1).to(dtype=value.dtype)
            if key_valid is not None:
                # masked_fill alone produces a uniform distribution when every
                # key is invalid.  Explicitly zero and renormalize so such a
                # query receives a zero climate delta instead.
                attention = attention * key_valid[:, None, None, :].to(attention.dtype)
                attention = attention / attention.sum(dim=-1, keepdim=True).clamp_min(1.0e-6)
            attention = self.attention_dropout(attention)
            outputs.append(torch.matmul(attention, value))

        attended = torch.cat(outputs, dim=2)
        attended = attended.transpose(1, 2).contiguous()
        attended = attended.view(query_tokens.shape[0], query_tokens.shape[1], self.embed_dim)
        output = self.output(attended)
        if key_valid is not None:
            output = output * key_valid.any(dim=1, keepdim=True).unsqueeze(-1).to(output.dtype)
        return output

    def _local_neighborhood_attention(
        self,
        z_veg: Tensor,
        z_climate_aligned: Tensor,
        physics_descriptor: Tensor,
        key_valid_map: Tensor | None,
    ) -> Tensor:
        """Attend to a sliding geographic neighborhood around every query."""
        if self.local_window_size is None:
            raise RuntimeError("Local neighborhood attention requires a window size.")
        batch_size, height, width, _ = z_veg.shape
        kernel = int(self.local_window_size)
        padding = kernel // 2
        neighbor_count = kernel * kernel
        token_count = height * width

        query = self.query(z_veg).view(
            batch_size,
            height,
            width,
            self.num_heads,
            self.head_dim,
        )
        query = query.permute(0, 3, 1, 2, 4).reshape(
            batch_size,
            self.num_heads,
            token_count,
            self.head_dim,
        )

        def _unfold_heads(projected: Tensor) -> Tensor:
            channel_first = projected.permute(0, 3, 1, 2).contiguous()
            neighborhoods = F.unfold(
                channel_first,
                kernel_size=kernel,
                padding=padding,
            )
            neighborhoods = neighborhoods.view(
                batch_size,
                self.num_heads,
                self.head_dim,
                neighbor_count,
                token_count,
            )
            return neighborhoods.permute(0, 1, 4, 3, 2).contiguous()

        key = _unfold_heads(self.key(z_climate_aligned))
        value = _unfold_heads(self.value(z_climate_aligned))
        key_bias_map = self.physics_bias(physics_descriptor).permute(0, 3, 1, 2)
        key_bias = F.unfold(
            key_bias_map,
            kernel_size=kernel,
            padding=padding,
        ).view(batch_size, self.num_heads, neighbor_count, token_count)
        key_bias = key_bias.permute(0, 1, 3, 2).contiguous()
        query_bias = self.query_physics_bias(z_veg).permute(0, 3, 1, 2)
        query_bias = query_bias.reshape(batch_size, self.num_heads, token_count)

        logits = (query.unsqueeze(-2) * key).sum(dim=-1) * self.scale
        logits = logits + self.lambda_physics * torch.tanh(
            query_bias.unsqueeze(-1) + key_bias
        )
        if self.relative_position_bias is not None:
            logits = logits + self.relative_position_bias[None, :, None, :]

        if key_valid_map is None:
            geometric_validity = torch.ones(
                (batch_size, 1, height, width),
                dtype=z_veg.dtype,
                device=z_veg.device,
            )
            valid_neighbors = F.unfold(
                geometric_validity,
                kernel_size=kernel,
                padding=padding,
            ).transpose(1, 2) > 0.5
        else:
            valid_neighbors = F.unfold(
                key_valid_map.unsqueeze(1).to(dtype=z_veg.dtype),
                kernel_size=kernel,
                padding=padding,
            )
            valid_neighbors = valid_neighbors.transpose(1, 2) > 0.5
        logits = logits.masked_fill(~valid_neighbors[:, None], -1.0e4)
        attention = torch.softmax(logits.float(), dim=-1).to(dtype=value.dtype)
        attention = attention * valid_neighbors[:, None].to(attention.dtype)
        attention = attention / attention.sum(dim=-1, keepdim=True).clamp_min(1.0e-6)
        attention = self.attention_dropout(attention)
        attended = (attention.unsqueeze(-1) * value).sum(dim=-2)
        attended = attended.permute(0, 2, 1, 3).reshape(
            batch_size,
            token_count,
            self.embed_dim,
        )
        output = self.output(attended).reshape(batch_size, height, width, self.embed_dim)
        output = output * valid_neighbors.any(dim=-1).view(
            batch_size,
            height,
            width,
            1,
        ).to(output.dtype)
        return output

    @staticmethod
    def _partition_windows(x: Tensor, window_size: int) -> tuple[Tensor, Tensor, tuple[int, int]]:
        """Partition [B, H, W, D] maps into padded non-overlapping windows."""
        batch_size, height, width, channels = x.shape
        pad_height = (window_size - height % window_size) % window_size
        pad_width = (window_size - width % window_size) % window_size
        channel_first = F.pad(
            x.permute(0, 3, 1, 2),
            (0, pad_width, 0, pad_height),
            mode="constant",
            value=0.0,
        )
        padded = channel_first.permute(0, 2, 3, 1).contiguous()
        padded_height, padded_width = padded.shape[1:3]

        valid = torch.ones(
            (batch_size, 1, height, width),
            dtype=torch.bool,
            device=x.device,
        )
        valid = F.pad(valid, (0, pad_width, 0, pad_height), value=False)
        valid = valid[:, 0]

        windows = padded.view(
            batch_size,
            padded_height // window_size,
            window_size,
            padded_width // window_size,
            window_size,
            channels,
        )
        windows = windows.permute(0, 1, 3, 2, 4, 5).contiguous()
        windows = windows.view(-1, window_size * window_size, channels)

        valid_windows = valid.view(
            batch_size,
            padded_height // window_size,
            window_size,
            padded_width // window_size,
            window_size,
        )
        valid_windows = valid_windows.permute(0, 1, 3, 2, 4).contiguous()
        valid_windows = valid_windows.view(-1, window_size * window_size)
        return windows, valid_windows, (padded_height, padded_width)

    @staticmethod
    def _merge_windows(
        windows: Tensor,
        batch_size: int,
        height: int,
        width: int,
        window_size: int,
        padded_size: tuple[int, int],
    ) -> Tensor:
        """Restore channel-last spatial maps from non-overlapping windows."""
        padded_height, padded_width = padded_size
        channels = windows.shape[-1]
        merged = windows.view(
            batch_size,
            padded_height // window_size,
            padded_width // window_size,
            window_size,
            window_size,
            channels,
        )
        merged = merged.permute(0, 1, 3, 2, 4, 5).contiguous()
        merged = merged.view(batch_size, padded_height, padded_width, channels)
        return merged[:, :height, :width].contiguous()

    def forward(
        self,
        z_veg: Tensor,
        z_climate_aligned: Tensor,
        physics_descriptor: Tensor,
        climate_valid_mask: Tensor | None = None,
    ) -> Tensor:
        """Return climate-driven vegetation deltas [B, H, W, D]."""
        if z_veg.shape != z_climate_aligned.shape or z_veg.shape != physics_descriptor.shape:
            raise ValueError(
                "z_veg, z_climate_aligned, and physics_descriptor must share [B, H, W, D]."
            )
        if z_veg.dim() != 4:
            raise ValueError(f"Expected channel-last spatial maps, got {tuple(z_veg.shape)}.")
        batch_size, height, width, channels = z_veg.shape
        if channels != self.embed_dim:
            raise ValueError(f"Expected embed_dim={self.embed_dim}, got {channels}.")

        key_valid_map: Tensor | None = None
        if climate_valid_mask is not None:
            key_valid_map = climate_valid_mask
            if key_valid_map.dim() == 4:
                key_valid_map = key_valid_map.any(dim=1)
            if key_valid_map.dim() != 3 or key_valid_map.shape[0] != batch_size:
                raise ValueError("climate_valid_mask must have shape [B,H,W] or [B,C,H,W].")
            if tuple(key_valid_map.shape[-2:]) != (height, width):
                key_valid_map = F.interpolate(
                    key_valid_map.unsqueeze(1).float(),
                    size=(height, width),
                    mode="nearest",
                )[:, 0]
            key_valid_map = key_valid_map.to(device=z_veg.device).bool()

        if self.local_window_size is None:
            query_tokens = z_veg.reshape(batch_size, height * width, channels)
            climate_tokens = z_climate_aligned.reshape(batch_size, height * width, channels)
            physics_tokens = physics_descriptor.reshape(batch_size, height * width, channels)
            delta = self._attention_tokens(
                query_tokens,
                climate_tokens,
                physics_tokens,
                key_valid=None if key_valid_map is None else key_valid_map.reshape(batch_size, -1),
            )
            return delta.reshape(batch_size, height, width, channels)

        return self._local_neighborhood_attention(
            z_veg,
            z_climate_aligned,
            physics_descriptor,
            key_valid_map,
        )


class PhysicsGuidedAlignmentUnit(nn.Module):
    """Co-registered vegetation-climate alignment with process-gated residuals."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 4,
        descriptor_hidden_dim: int | None = None,
        lag_months: tuple[int, ...] = (0, 1, 2),
        use_lagged_physics: bool = True,
        use_hydrothermal_balance_descriptor: bool = True,
        use_water_stress_descriptor: bool = True,
        use_cumulative_water_memory_descriptor: bool = True,
        lag_pooling: str = "attention",
        dropout: float = 0.0,
        lambda_physics: float = 1.0,
        local_window_size: int | None = 3,
        max_query_tokens_per_chunk: int | None = 1024,
        residual_gate_initial_bias: float = 0.0,
        # Optional descriptor-conditioned residual adapter.  The registered
        # paper design disables it so M2 -> M3 isolates lagged response only.
        descriptor_anchor_scale: float = 0.0,
        max_residual_ratio: float = 0.25,
        lag_response_prior_strength: float = 0.25,
        lag_attention_temperature: float = 0.75,
    ) -> None:
        super().__init__()
        if float(descriptor_anchor_scale) < 0.0:
            raise ValueError("descriptor_anchor_scale must be non-negative.")
        if float(max_residual_ratio) <= 0.0:
            raise ValueError("max_residual_ratio must be positive.")
        self.embed_dim = int(embed_dim)
        self.descriptor_anchor_scale = float(descriptor_anchor_scale)
        self.max_residual_ratio = float(max_residual_ratio)
        self.physical_descriptor = ClimatePhysicalDescriptor(
            embed_dim=embed_dim,
            hidden_dim=descriptor_hidden_dim,
            lag_months=lag_months,
            use_lagged_physics=use_lagged_physics,
            use_hydrothermal_balance_descriptor=use_hydrothermal_balance_descriptor,
            use_water_stress_descriptor=use_water_stress_descriptor,
            use_cumulative_water_memory_descriptor=use_cumulative_water_memory_descriptor,
            lag_pooling=lag_pooling,
            lag_response_prior_strength=lag_response_prior_strength,
            lag_attention_temperature=lag_attention_temperature,
        )
        self.cross_attention = PhysicsGuidedCrossAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            lambda_physics=lambda_physics,
            local_window_size=local_window_size,
            max_query_tokens_per_chunk=max_query_tokens_per_chunk,
        )
        gate_hidden = max(embed_dim, 32)
        self.descriptor_conditioner = nn.Sequential(
            nn.LayerNorm(3 * embed_dim),
            nn.Linear(3 * embed_dim, gate_hidden),
            nn.GELU(),
            nn.Linear(gate_hidden, embed_dim),
        )
        nn.init.zeros_(self.descriptor_conditioner[-1].weight)
        nn.init.zeros_(self.descriptor_conditioner[-1].bias)
        self.residual_gate = nn.Sequential(
            nn.LayerNorm(3 * embed_dim),
            nn.Linear(3 * embed_dim, gate_hidden),
            nn.GELU(),
            nn.Linear(gate_hidden, 1),
        )
        nn.init.zeros_(self.residual_gate[-1].weight)
        # The attention output projection is already zero-initialized, which
        # makes the unit an exact residual no-op at startup.  A second near-zero
        # gate would suppress the output-projection gradient and keep the
        # process branch closed for short training schedules.
        nn.init.constant_(self.residual_gate[-1].bias, float(residual_gate_initial_bias))

    @staticmethod
    def _cap_effective_residual(
        residual: Tensor,
        state: Tensor,
        max_ratio: float,
        *,
        return_scale: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Bound each pixel's effective residual relative to the trunk state."""
        residual_rms = residual.square().mean(dim=-1, keepdim=True).add(1.0e-12).sqrt()
        state_rms = state.detach().square().mean(dim=-1, keepdim=True).add(1.0e-12).sqrt()
        allowed = float(max_ratio) * state_rms
        scale = torch.clamp(allowed / residual_rms.clamp_min(1.0e-6), max=1.0)
        capped = residual * scale
        return (capped, scale) if return_scale else capped

    def _validate_embeddings(self, z_veg: Tensor, z_climate: Tensor) -> None:
        """Validate channel-last vegetation and climate embedding contracts."""
        if z_veg.dim() != 4 or z_climate.dim() != 4:
            raise ValueError(
                "Expected z_veg [B, Hv, Wv, D] and z_climate [B, Hc, Wc, D], "
                f"got {tuple(z_veg.shape)} and {tuple(z_climate.shape)}."
            )
        if z_veg.shape[0] != z_climate.shape[0]:
            raise ValueError("z_veg and z_climate batch sizes must match.")
        if z_veg.shape[-1] != self.embed_dim or z_climate.shape[-1] != self.embed_dim:
            raise ValueError(
                f"Both embedding tensors must have D={self.embed_dim}; "
                f"got {z_veg.shape[-1]} and {z_climate.shape[-1]}."
            )

    def forward(
        self,
        z_veg: Tensor,
        z_climate: Tensor,
        x_climate: Tensor | None = None,
        x_vegetation: Tensor | None = None,
        climate_valid_mask: Tensor | None = None,
        climate_stats: Mapping[str, Mapping[str, Any]] | None = None,
        z_base: Tensor | None = None,
        return_aux: bool = False,
    ) -> Tensor | dict[str, Tensor | None]:
        """Align climate forcing with vegetation ecological state embeddings.

        Args:
            z_veg: Vegetation state embeddings [B, Hv, Wv, D].
            z_climate: Climate driving-state embeddings [B, Hc, Wc, D].
            x_climate: Optional monthly climate tensor [B, T, 6, Hc, Wc].
            x_vegetation: Monthly vegetation tensor [B,T,C,Hv,Wv] for
                vegetation(t)-climate(t-lag) response pairing.
            climate_valid_mask: Raw-data support aligned to the vegetation
                grid, shaped [B,T,C,Hv,Wv], [B,C,Hv,Wv], or [B,Hv,Wv].
            climate_stats: Optional per-variable normalization statistics.
            z_base: Concat-fusion baseline state.  When supplied, the process
                branch is a zero-initialized residual around this baseline.
            return_aux: Return gate, physics descriptor, and lag diagnostics
                when True.

        Returns:
            Refined vegetation-climate embeddings [B, Hv, Wv, D], or a dict
            containing ``z_vc``, ``gate``, ``physics_descriptor``, and
            driver-specific ``lag_weights`` diagnostics.
        """
        self._validate_embeddings(z_veg, z_climate)
        if z_base is None:
            z_base = z_veg
        if z_base.shape != z_veg.shape:
            raise ValueError("z_base must match z_veg shape.")
        vegetation_size = tuple(z_veg.shape[1:3])
        z_climate_aligned = _resize_channel_last(z_climate, vegetation_size)
        attention_valid: Tensor | None = None
        if climate_valid_mask is not None:
            attention_valid = climate_valid_mask
            if attention_valid.dim() == 5:
                attention_valid = attention_valid > 0.0
                attention_valid = attention_valid.any(dim=(1, 2))
            elif attention_valid.dim() == 4:
                attention_valid = attention_valid > 0.0
                attention_valid = attention_valid.any(dim=1)
            elif attention_valid.dim() == 3:
                attention_valid = attention_valid > 0.0
            else:
                raise ValueError(
                    "climate_valid_mask must have shape [B,T,C,H,W], [B,C,H,W], or [B,H,W]."
                )
            if tuple(attention_valid.shape[-2:]) != vegetation_size:
                attention_valid = F.interpolate(
                    attention_valid.unsqueeze(1).float(),
                    size=vegetation_size,
                    mode="nearest",
                )[:, 0].bool()
        physics_descriptor, lag_weights, process_reliability = self.physical_descriptor(
            z_climate_aligned=z_climate_aligned,
            x_climate=x_climate,
            x_vegetation=x_vegetation,
            climate_stats=climate_stats,
            climate_valid_mask=climate_valid_mask,
            return_lag_weights=True,
            return_reliability=True,
        )
        attention_delta = self.cross_attention(
            z_veg,
            z_climate_aligned,
            physics_descriptor,
            climate_valid_mask=attention_valid,
        )
        # Condition the concat baseline on process evidence in a shared learned
        # space. This replaces the invalid subtraction of unrelated latent
        # vectors used by the previous descriptor anchor.
        conditioner_features = torch.cat(
            (z_base, physics_descriptor, z_base * physics_descriptor),
            dim=-1,
        )
        descriptor_delta = self.descriptor_anchor_scale * torch.tanh(
            self.descriptor_conditioner(conditioner_features)
        )
        delta = attention_delta + descriptor_delta
        gate_features = torch.cat((z_veg, z_climate_aligned, physics_descriptor), dim=-1)
        raw_gate = torch.sigmoid(self.residual_gate(gate_features))
        gate = raw_gate * process_reliability
        gated_delta = gate * delta
        effective_delta, residual_cap_scale = self._cap_effective_residual(
            gated_delta,
            z_base,
            self.max_residual_ratio,
            return_scale=True,
        )
        z_vc = z_base + effective_delta
        if return_aux:
            return {
                "z_vc": z_vc,
                "gate": gate,
                "raw_gate": raw_gate,
                "delta": delta,
                "attention_delta": attention_delta,
                "descriptor_delta": descriptor_delta,
                "gated_delta": gated_delta,
                "effective_delta": effective_delta,
                "residual_cap_scale": residual_cap_scale,
                "base_state": z_base,
                "process_reliability": process_reliability,
                "physics_descriptor": physics_descriptor,
                "lag_weights": lag_weights,
            }
        return z_vc


def _count_trainable_parameters(module: nn.Module) -> int:
    """Return trainable parameter count for a smoke-test report."""
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)


def run_physics_guided_alignment_smoke_test(device: str = "cpu") -> None:
    """Check alignment tensor contracts, numerics, and gradient flow."""
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    torch.manual_seed(19)
    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        print("CUDA is unavailable; running fusion smoke test on CPU.")
        target_device = torch.device("cpu")
    batch_size, vegetation_height, vegetation_width = 2, 16, 16
    climate_height, climate_width = 4, 4
    embed_dim, time_steps = 48, 24

    module = PhysicsGuidedAlignmentUnit(
        embed_dim=embed_dim,
        num_heads=4,
        lag_months=(0, 1, 2),
        lag_pooling="attention",
        dropout=0.0,
        max_query_tokens_per_chunk=64,
    ).to(target_device)
    z_veg = torch.randn(
        batch_size,
        vegetation_height,
        vegetation_width,
        embed_dim,
        device=target_device,
        requires_grad=True,
    )
    z_climate = torch.randn(
        batch_size,
        climate_height,
        climate_width,
        embed_dim,
        device=target_device,
        requires_grad=True,
    )
    x_climate = torch.randn(
        batch_size,
        time_steps,
        len(CLIMATE_FEATURE_ORDER),
        vegetation_height,
        vegetation_width,
        device=target_device,
        requires_grad=True,
    )
    x_vegetation = torch.rand(
        batch_size,
        time_steps,
        12,
        vegetation_height,
        vegetation_width,
        device=target_device,
        requires_grad=True,
    )
    climate_stats = {
        "ppt": {"mean": 30.0, "std": 12.0},
        "tmax": {"mean": 18.0, "std": 9.0},
        "tmin": {"mean": 3.0, "std": 10.0},
        "vpd": {"mean": 1.0, "std": 0.4},
        "soil": {"mean": 45.0, "std": 15.0},
        "pet": {"mean": 70.0, "std": 20.0},
    }

    z_base = 0.5 * (
        z_veg + _resize_channel_last(z_climate, (vegetation_height, vegetation_width))
    )
    result = module(
        z_veg=z_veg,
        z_climate=z_climate,
        x_climate=x_climate,
        x_vegetation=x_vegetation,
        climate_stats=climate_stats,
        z_base=z_base,
        return_aux=True,
    )
    z_vc = result["z_vc"]
    gate = result["gate"]
    descriptor = result["physics_descriptor"]
    lag_weights = result["lag_weights"]
    if lag_weights is None:
        raise AssertionError("Lag-aware descriptor did not return attention weights.")
    if tuple(z_vc.shape) != (batch_size, vegetation_height, vegetation_width, embed_dim):
        raise AssertionError(f"Unexpected z_vc shape {tuple(z_vc.shape)}.")
    if tuple(gate.shape) != (batch_size, vegetation_height, vegetation_width, 1):
        raise AssertionError(f"Unexpected gate shape {tuple(gate.shape)}.")
    if tuple(descriptor.shape) != (batch_size, vegetation_height, vegetation_width, embed_dim):
        raise AssertionError(f"Unexpected physics descriptor shape {tuple(descriptor.shape)}.")
    if tuple(lag_weights.shape) != (
        batch_size,
        3,
        vegetation_height,
        vegetation_width,
        ClimatePhysicalDescriptor.driver_count,
    ):
        raise AssertionError(f"Unexpected lag weights shape {tuple(lag_weights.shape)}.")
    lag_weight_sums = lag_weights.sum(dim=1)
    if not torch.allclose(lag_weight_sums, torch.ones_like(lag_weight_sums), atol=1e-5):
        raise AssertionError("Lag attention weights do not sum to one over lag dimension.")
    for name, tensor in result.items():
        if tensor is None:
            continue
        if not torch.isfinite(tensor).all():
            raise AssertionError(f"{name} contains NaN or inf.")

    loss = z_vc.square().mean() + gate.mean() + descriptor.square().mean()
    loss.backward()
    input_grads = {"z_veg": z_veg.grad, "z_climate": z_climate.grad, "x_climate": x_climate.grad}
    failed_gradients = {
        name: "missing" if gradient is None else "non-finite"
        for name, gradient in input_grads.items()
        if gradient is None or not torch.isfinite(gradient).all()
    }
    if failed_gradients:
        raise AssertionError(
            "Input gradient flow failed for physics-guided alignment: "
            f"{failed_gradients}."
        )
    if not any(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in module.parameters()
        if parameter.requires_grad
    ):
        raise AssertionError("Module parameters did not receive finite gradients.")

    with torch.no_grad():
        fallback = module(
            z_veg=z_veg.detach(),
            z_climate=z_climate.detach(),
            x_climate=None,
            return_aux=True,
        )
    if fallback["lag_weights"] is not None:
        raise AssertionError("Learned physical proxy fallback should return lag_weights=None.")
    if tuple(fallback["z_vc"].shape) != (batch_size, vegetation_height, vegetation_width, embed_dim):
        raise AssertionError(f"Unexpected fallback z_vc shape {tuple(fallback['z_vc'].shape)}.")
    for name, tensor in fallback.items():
        if tensor is not None and not torch.isfinite(tensor).all():
            raise AssertionError(f"Fallback {name} contains NaN or inf.")

    print(
        "PhysicsGuidedAlignmentUnit smoke test passed:",
        f"z_vc={tuple(z_vc.shape)}",
        f"gate={tuple(gate.shape)}",
        f"lag_weights={tuple(lag_weights.shape)}",
        f"trainable_params={_count_trainable_parameters(module):,}",
    )


if __name__ == "__main__":
    run_physics_guided_alignment_smoke_test()
