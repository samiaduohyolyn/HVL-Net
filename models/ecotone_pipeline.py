"""Modular multimodal network for generalized ecological transition probability."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from models.decoder.boundary_head import GradientAwareBoundaryHead
from models.encoders.climate.encoder import ClimateEncoder
from models.encoders.landcover.encoder import LandcoverEncoder
from models.encoders.vegetation.encoder import VegetationEncoder
from models.fusion.landcover_prior_fusion import LandcoverPriorFusion
from models.fusion.physics_guided_alignment import PhysicsGuidedAlignmentUnit


def resize_channel_last_tensor(x: Tensor, size: tuple[int, int]) -> Tensor:
    """Resize a channel-last feature map to a target spatial size."""
    if tuple(x.shape[1:3]) == tuple(size):
        return x
    x_nchw = x.permute(0, 3, 1, 2).contiguous()
    resized = F.interpolate(x_nchw, size=tuple(size), mode="bilinear", align_corners=False)
    return resized.permute(0, 2, 3, 1).contiguous()


class NaiveFeatureFusion(nn.Module):
    """Concatenate channel-last ecological embeddings and project to one state."""

    def __init__(self, embed_dim: int, input_count: int, hidden_dim: int | None = None) -> None:
        super().__init__()
        if int(input_count) <= 0:
            raise ValueError("input_count must be positive.")
        self.embed_dim = int(embed_dim)
        self.input_count = int(input_count)
        hidden_dim = int(hidden_dim or max(embed_dim, 32))
        if self.input_count == 1:
            self.project = nn.LayerNorm(self.embed_dim)
        else:
            self.project = nn.Sequential(
                nn.LayerNorm(self.embed_dim * self.input_count),
                nn.Linear(self.embed_dim * self.input_count, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, self.embed_dim),
                nn.LayerNorm(self.embed_dim),
            )

    def forward(self, *features: Tensor) -> Tensor:
        if len(features) != self.input_count:
            raise ValueError(f"Expected {self.input_count} feature maps, got {len(features)}.")
        if not features:
            raise ValueError("NaiveFeatureFusion requires at least one feature map.")
        target_size = tuple(features[0].shape[1:3])
        aligned = []
        for feature in features:
            if feature.dim() != 4 or feature.shape[-1] != self.embed_dim:
                raise ValueError(
                    f"Expected channel-last feature [B,H,W,{self.embed_dim}], got {tuple(feature.shape)}."
                )
            aligned.append(resize_channel_last_tensor(feature, target_size))
        if len(aligned) == 1:
            return self.project(aligned[0])
        return self.project(torch.cat(aligned, dim=-1))


class EcologicalBoundaryPipeline(nn.Module):
    """Vegetation/climate/optional-LC model returning a continuous logit map."""

    def __init__(
        self,
        embed_dim: int = 48,
        d_model: int = 32,
        vegetation_depth: int = 2,
        climate_depth: int = 1,
        num_heads: int = 4,
        use_climate: bool = True,
        use_landcover: bool = True,
        fusion_mode: str = "full",
        use_physics_alignment: bool = True,
        use_lagged_physics: bool = True,
        use_hydrothermal_balance_descriptor: bool = True,
        use_water_stress_descriptor: bool = True,
        use_cumulative_water_memory_descriptor: bool = True,
        use_landcover_prior_fusion: bool = True,
        process_gate_initial_bias: float = 0.0,
        # Disabled by default and in every registered paper experiment.  A
        # nonzero value is reserved for explicit diagnostic use.
        process_descriptor_anchor_scale: float = 0.0,
        process_max_residual_ratio: float = 0.25,
        lag_response_prior_strength: float = 0.25,
        lag_attention_temperature: float = 0.75,
        landcover_context_kernel_size: int = 5,
        landcover_max_gate: float = 0.20,
        landcover_max_residual_ratio: float = 0.10,
        landcover_uncertainty_floor: float = 0.0,
        landcover_uncertainty_power: float = 2.0,
        landcover_detach_dynamic_context: bool = True,
    ) -> None:
        super().__init__()
        fusion_mode = str(fusion_mode).strip().lower()
        if fusion_mode not in {"full", "concat", "none", "landcover_only"}:
            raise ValueError(
                "fusion_mode must be one of {'full', 'concat', 'none', 'landcover_only'}."
            )
        if fusion_mode == "landcover_only" and not bool(use_landcover):
            raise ValueError("landcover_only fusion requires use_landcover=True.")
        if fusion_mode == "landcover_only" and bool(use_climate):
            raise ValueError("landcover_only fusion requires use_climate=False.")
        self.embed_dim = int(embed_dim)
        self.use_climate = bool(use_climate)
        self.use_landcover = bool(use_landcover)
        self.fusion_mode = fusion_mode
        self.use_physics_alignment = bool(use_physics_alignment)
        self.use_lagged_physics = bool(use_lagged_physics)
        self.use_hydrothermal_balance_descriptor = bool(use_hydrothermal_balance_descriptor)
        self.use_water_stress_descriptor = bool(use_water_stress_descriptor)
        self.use_cumulative_water_memory_descriptor = bool(use_cumulative_water_memory_descriptor)
        self.use_landcover_prior_fusion = bool(use_landcover_prior_fusion)
        self.vegetation_encoder = (
            nn.Identity()
            if self.fusion_mode == "landcover_only"
            else VegetationEncoder(
                d_model=d_model,
                embed_dim=embed_dim,
                depth=vegetation_depth,
                num_heads=num_heads,
                max_pixels_per_chunk=256,
            )
        )
        self.climate_encoder = (
            ClimateEncoder(
                d_model=d_model,
                embed_dim=embed_dim,
                depth=climate_depth,
                num_heads=num_heads,
                max_pixels_per_chunk=256,
            )
            if self.use_climate
            else nn.Identity()
        )
        self.landcover_encoder = (
            LandcoverEncoder(embed_dim=embed_dim, hidden_dim=d_model, depth=1)
            if self.use_landcover
            else nn.Identity()
        )
        self.physics_alignment = (
            PhysicsGuidedAlignmentUnit(
                embed_dim=embed_dim,
                num_heads=num_heads,
                use_lagged_physics=self.use_lagged_physics,
                use_hydrothermal_balance_descriptor=self.use_hydrothermal_balance_descriptor,
                use_water_stress_descriptor=self.use_water_stress_descriptor,
                use_cumulative_water_memory_descriptor=self.use_cumulative_water_memory_descriptor,
                local_window_size=3,
                max_query_tokens_per_chunk=256,
                residual_gate_initial_bias=float(process_gate_initial_bias),
                descriptor_anchor_scale=float(process_descriptor_anchor_scale),
                max_residual_ratio=float(process_max_residual_ratio),
                lag_response_prior_strength=float(lag_response_prior_strength),
                lag_attention_temperature=float(lag_attention_temperature),
            )
            if self.fusion_mode == "full" and self.use_climate and self.use_physics_alignment
            else nn.Identity()
        )
        concat_input_count = 1 + int(self.use_climate) + int(self.use_landcover)
        self.veg_climate_fusion = (
            NaiveFeatureFusion(embed_dim=embed_dim, input_count=2, hidden_dim=d_model)
            if self.fusion_mode == "full" and self.use_climate
            else nn.Identity()
        )
        self.concat_fusion = (
            NaiveFeatureFusion(
                embed_dim=embed_dim,
                input_count=concat_input_count,
                hidden_dim=d_model,
            )
            if self.fusion_mode == "concat"
            else nn.Identity()
        )
        self.landcover_fusion = (
            LandcoverPriorFusion(
                embed_dim=embed_dim,
                num_heads=num_heads,
                max_query_tokens_per_chunk=256,
                context_kernel_size=int(landcover_context_kernel_size),
                max_gate=float(landcover_max_gate),
                max_residual_ratio=float(landcover_max_residual_ratio),
                uncertainty_floor=float(landcover_uncertainty_floor),
                uncertainty_power=float(landcover_uncertainty_power),
                detach_dynamic_context=bool(landcover_detach_dynamic_context),
            )
            if self.fusion_mode == "full" and self.use_landcover and self.use_landcover_prior_fusion
            else nn.Identity()
        )
        self.boundary_head = GradientAwareBoundaryHead(embed_dim=embed_dim, hidden_dim=d_model)

    def forward(
        self,
        veg: Tensor,
        climate: Tensor,
        landcover: Tensor,
        climate_stats: dict[str, dict[str, float]] | None = None,
        climate_valid_mask: Tensor | None = None,
        process_climate: Tensor | None = None,
        process_climate_valid_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Estimate a continuous transition probability from co-registered inputs.

        ``climate`` is the compute-bounded local encoder grid sampled over the
        vegetation extent. ``process_climate`` retains the exact vegetation
        grid for pixelwise response calculations. Broad native climate context
        must not be passed as either tensor.
        """
        if process_climate is None:
            process_climate = climate
        if process_climate_valid_mask is None:
            process_climate_valid_mask = climate_valid_mask
        z_land = self.landcover_encoder(landcover) if self.use_landcover else None
        if self.fusion_mode == "landcover_only":
            if not isinstance(z_land, Tensor):
                raise RuntimeError("landcover_only fusion requires an encoded land-cover tensor.")
            z_veg = torch.zeros_like(z_land)
            z_climate = torch.zeros_like(z_land)
            z_vc = z_land
            z_all = z_land
            return {
                "z_veg": z_veg,
                "z_climate": z_climate,
                "z_land": z_land,
                "z_vc": z_vc,
                "z_all": z_all,
                "boundary_logits": self.boundary_head(z_all),
            }

        z_veg = self.vegetation_encoder(veg)
        z_climate = (
            self.climate_encoder(climate, valid_mask=climate_valid_mask)
            if self.use_climate
            else torch.zeros_like(z_veg)
        )
        if z_land is None:
            z_land = torch.zeros_like(z_veg)
        process_aux: dict[str, Tensor] = {}

        if self.fusion_mode == "concat":
            concat_features = [z_veg]
            if self.use_climate:
                concat_features.append(z_climate)
            if self.use_landcover:
                concat_features.append(z_land)
            z_all = self.concat_fusion(*concat_features)
            if self.use_climate and not self.use_landcover:
                z_vc = z_all
            elif self.use_climate:
                z_climate_aligned = resize_channel_last_tensor(z_climate, tuple(z_veg.shape[1:3]))
                z_vc = 0.5 * (z_veg + z_climate_aligned)
            else:
                z_vc = z_veg
        elif self.fusion_mode == "none":
            z_vc = z_veg
            z_all = z_veg
        else:
            if self.use_climate:
                z_base = self.veg_climate_fusion(z_veg, z_climate)
                if self.use_physics_alignment:
                    alignment = self.physics_alignment(
                        z_veg=z_veg,
                        z_climate=z_climate,
                        x_climate=process_climate,
                        x_vegetation=veg,
                        climate_valid_mask=process_climate_valid_mask,
                        climate_stats=climate_stats,
                        z_base=z_base,
                        return_aux=True,
                    )
                    z_vc = alignment["z_vc"]
                    for output_name, alignment_name in (
                        ("process_gate", "gate"),
                        ("process_raw_gate", "raw_gate"),
                        ("process_delta", "delta"),
                        ("process_attention_delta", "attention_delta"),
                        ("process_descriptor_delta", "descriptor_delta"),
                        ("process_gated_delta", "gated_delta"),
                        ("process_effective_delta", "effective_delta"),
                        ("process_residual_cap_scale", "residual_cap_scale"),
                        ("process_base_state", "base_state"),
                        ("process_reliability", "process_reliability"),
                        ("process_descriptor", "physics_descriptor"),
                        ("process_lag_weights", "lag_weights"),
                    ):
                        value = alignment.get(alignment_name)
                        if isinstance(value, Tensor):
                            process_aux[output_name] = value
                else:
                    z_vc = z_base
            else:
                z_vc = z_veg
            if self.use_landcover and self.use_landcover_prior_fusion:
                landcover_alignment = self.landcover_fusion(
                    z_vc=z_vc,
                    z_land=z_land,
                    dynamic_reliability=process_aux.get("process_reliability"),
                    return_aux=True,
                )
                if not isinstance(landcover_alignment, dict):
                    raise TypeError("LandcoverPriorFusion return_aux=True must return a dictionary.")
                z_all = landcover_alignment["z_all"]
                for output_name, alignment_name in (
                    ("landcover_gate", "gate_land"),
                    ("landcover_delta", "delta_land"),
                    ("landcover_normalized_delta", "normalized_delta_land"),
                    ("landcover_effective_delta", "effective_delta_land"),
                ):
                    value = landcover_alignment.get(alignment_name)
                    if isinstance(value, Tensor):
                        process_aux[output_name] = value
            else:
                z_all = z_vc
        boundary_logits = self.boundary_head(z_all)
        return {
            "z_veg": z_veg,
            "z_climate": z_climate,
            "z_land": z_land,
            "z_vc": z_vc,
            "z_all": z_all,
            "boundary_logits": boundary_logits,
            **process_aux,
        }


__all__ = ["EcologicalBoundaryPipeline", "NaiveFeatureFusion", "resize_channel_last_tensor"]
