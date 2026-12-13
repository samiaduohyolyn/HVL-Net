"""Weak boundary supervision and total loss composition."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from diagnostics.landcover import (
    auxiliary_landcover_transition_diagnostic_loss,
    landcover_to_diagnostic_boundary,
    weak_landcover_boundary_loss,
)
from diagnostics.landcover.boundaries import DEFAULT_WEAK_IGNORE_IDS

from .consistency_losses import (
    ecological_gradient_target,
    embedding_gradient_consistency_loss,
    physics_gradient_consistency_loss,
    physics_gradient_target,
    vegetation_gradient_consistency_loss,
)
from .ecotone_belt_losses import (
    ecotone_soft_bce_loss,
    reliability_balanced_ecotone_soft_bce_loss,
    reliability_weighted_ecotone_soft_bce_loss,
)
from .regularization_losses import (
    boundary_smoothness_loss,
    boundary_sparsity_loss,
    multiscale_probability_consistency_loss,
    probability_mass_band_loss,
    weak_prediction_consistency_loss,
)


def _validate_boundary_logits(boundary_logits: Tensor) -> None:
    """Validate logits shaped for a single boundary intensity channel."""
    if boundary_logits.dim() != 4 or boundary_logits.shape[1] != 1:
        raise ValueError(
            "Expected boundary_logits with shape [B, 1, H, W], "
            f"got {tuple(boundary_logits.shape)}."
        )


# Historical public alias.  The implementation now lives under the explicit
# diagnostic package so the paper's main loss module contains no LC target
# construction code.
landcover_to_weak_boundary = landcover_to_diagnostic_boundary


class EcologicalBoundaryLoss(nn.Module):
    """Compose weak and consistency losses for unlabeled ecological boundaries."""

    def __init__(
        self,
        ecotone_belt_weight: float = 1.0,
        aux_landcover_weight: float = 0.0,
        weak_landcover_weight: float = 0.0,
        vegetation_gradient_weight: float = 0.1,
        embedding_gradient_weight: float = 0.0,
        physics_gradient_weight: float = 0.1,
        smoothness_weight: float = 0.03,
        sparsity_weight: float = 0.0,
        probability_mass_weight: float = 0.05,
        probability_mass_margin: float = 0.02,
        probability_mass_under_margin: float = 0.04,
        probability_mass_under_weight: float = 0.35,
        multiscale_consistency_weight: float = 0.05,
        multiscale_consistency_scales: Sequence[int] = (1, 2, 4),
        weak_consistency_weight: float = 0.1,
        weak_consistency_month_dropout: float = 0.15,
        weak_boundary_dilation: int = 0,
        focal_gamma: float = 2.0,
        weak_pos_weight: float | Tensor | None = None,
        ecotone_loss_type: str = "reliability_weighted",
        consistency_loss_type: str = "mse",
        physics_broad_gradient_weight: float = 0.5,
        physics_heterogeneity_weight: float = 1.0,
        physics_local_kernel_size: int = 5,
        ignore_index: int = 12,
        unknown_index: int = 0,
        weak_boundary_ignore_ids: Sequence[int] | None = None,
        weak_boundary_majority_kernel: int = 3,
        weak_boundary_min_patch_pixels: int = 9,
        weak_boundary_connectivity: int = 4,
        weak_boundary_ignore_buffer: int = 1,
        weak_boundary_veg_gradient_quantile: float | None = 0.6,
    ) -> None:
        super().__init__()
        self.ecotone_belt_weight = float(ecotone_belt_weight)
        self.aux_landcover_weight = float(aux_landcover_weight)
        self.weak_landcover_weight = float(weak_landcover_weight)
        self.vegetation_gradient_weight = float(vegetation_gradient_weight)
        self.embedding_gradient_weight = float(embedding_gradient_weight)
        self.physics_gradient_weight = float(physics_gradient_weight)
        self.smoothness_weight = float(smoothness_weight)
        self.sparsity_weight = float(sparsity_weight)
        self.probability_mass_weight = float(probability_mass_weight)
        self.probability_mass_margin = float(probability_mass_margin)
        self.probability_mass_under_margin = float(probability_mass_under_margin)
        self.probability_mass_under_weight = float(probability_mass_under_weight)
        self.multiscale_consistency_weight = float(multiscale_consistency_weight)
        self.multiscale_consistency_scales = tuple(
            int(scale) for scale in multiscale_consistency_scales
        )
        self.weak_consistency_weight = float(weak_consistency_weight)
        self.weak_consistency_month_dropout = float(weak_consistency_month_dropout)
        if self.probability_mass_margin < 0.0:
            raise ValueError("probability_mass_margin must be non-negative.")
        if self.probability_mass_under_margin < 0.0:
            raise ValueError("probability_mass_under_margin must be non-negative.")
        if self.probability_mass_under_weight < 0.0:
            raise ValueError("probability_mass_under_weight must be non-negative.")
        if (
            not self.multiscale_consistency_scales
            or any(scale <= 0 for scale in self.multiscale_consistency_scales)
        ):
            raise ValueError("multiscale_consistency_scales must contain positive integers.")
        if not 0.0 <= self.weak_consistency_month_dropout < 1.0:
            raise ValueError("weak_consistency_month_dropout must be in [0, 1).")
        self.weak_boundary_dilation = int(weak_boundary_dilation)
        if self.weak_boundary_dilation < 0:
            raise ValueError("weak_boundary_dilation must be non-negative.")
        self.focal_gamma = float(focal_gamma)
        self.weak_pos_weight = weak_pos_weight
        self.ecotone_loss_type = str(ecotone_loss_type).strip().lower()
        if self.ecotone_loss_type not in {
            "soft_bce",
            "reliability_weighted",
            "reliability_balanced",
        }:
            raise ValueError(
                "ecotone_loss_type must be 'soft_bce', 'reliability_weighted', "
                "or 'reliability_balanced'."
            )
        self.consistency_loss_type = consistency_loss_type
        self.physics_broad_gradient_weight = float(physics_broad_gradient_weight)
        self.physics_heterogeneity_weight = float(physics_heterogeneity_weight)
        self.physics_local_kernel_size = int(physics_local_kernel_size)
        if self.physics_local_kernel_size <= 0 or self.physics_local_kernel_size % 2 == 0:
            raise ValueError("physics_local_kernel_size must be a positive odd integer.")
        self.ignore_index = int(ignore_index)
        self.unknown_index = int(unknown_index)
        self.weak_boundary_ignore_ids = (
            tuple(int(value) for value in weak_boundary_ignore_ids)
            if weak_boundary_ignore_ids is not None
            else DEFAULT_WEAK_IGNORE_IDS
        )
        self.weak_boundary_majority_kernel = int(weak_boundary_majority_kernel)
        if self.weak_boundary_majority_kernel <= 0 or self.weak_boundary_majority_kernel % 2 == 0:
            raise ValueError("weak_boundary_majority_kernel must be a positive odd integer.")
        self.weak_boundary_min_patch_pixels = int(weak_boundary_min_patch_pixels)
        if self.weak_boundary_min_patch_pixels < 1:
            raise ValueError("weak_boundary_min_patch_pixels must be positive.")
        self.weak_boundary_connectivity = int(weak_boundary_connectivity)
        if self.weak_boundary_connectivity not in (4, 8):
            raise ValueError("weak_boundary_connectivity must be 4 or 8.")
        self.weak_boundary_ignore_buffer = int(weak_boundary_ignore_buffer)
        if self.weak_boundary_ignore_buffer < 0:
            raise ValueError("weak_boundary_ignore_buffer must be non-negative.")
        self.weak_boundary_veg_gradient_quantile = (
            None
            if weak_boundary_veg_gradient_quantile is None or float(weak_boundary_veg_gradient_quantile) < 0.0
            else float(weak_boundary_veg_gradient_quantile)
        )
        if self.weak_boundary_veg_gradient_quantile is not None and not 0.0 <= self.weak_boundary_veg_gradient_quantile <= 1.0:
            raise ValueError("weak_boundary_veg_gradient_quantile must be in [0, 1] or negative to disable.")

    def forward(
        self,
        boundary_logits: Tensor,
        landcover: Tensor | None = None,
        z_all: Tensor | None = None,
        veg_features: Tensor | None = None,
        x_climate: Tensor | None = None,
        x_climate_target: Tensor | None = None,
        climate_stats: Mapping[str, Mapping[str, Any]] | None = None,
        valid_mask: Tensor | None = None,
        ecotone_label: Tensor | None = None,
        ecotone_mask: Tensor | None = None,
        ecotone_reliability: Tensor | None = None,
        landcover_transition_diagnostic: Tensor | None = None,
        teacher_probability: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Return total unlabeled-boundary loss and scalar diagnostics."""
        _validate_boundary_logits(boundary_logits)
        total = boundary_logits.sum() * 0.0
        zero_diagnostic = total.detach()
        diagnostics: dict[str, Tensor] = {
            "ecotone_belt_loss": zero_diagnostic,
            "aux_landcover_loss": zero_diagnostic,
            "weak_landcover_loss": zero_diagnostic,
            "vegetation_gradient_loss": zero_diagnostic,
            "embedding_gradient_loss": zero_diagnostic,
            "physics_gradient_loss": zero_diagnostic,
            "smoothness_loss": zero_diagnostic,
            "sparsity_loss": zero_diagnostic,
            "probability_mass_loss": zero_diagnostic,
            "multiscale_consistency_loss": zero_diagnostic,
            "weak_consistency_loss": zero_diagnostic,
            "ecotone_label_mean": zero_diagnostic,
            "ecotone_mask_valid_ratio": zero_diagnostic,
            "ecotone_reliability_mean": zero_diagnostic,
            "landcover_transition_diagnostic_ratio": zero_diagnostic,
        }

        ecotone_valid_mask = None
        if ecotone_label is not None:
            if ecotone_mask is None:
                ecotone_mask = torch.ones_like(ecotone_label, dtype=torch.bool)
            ecotone_label = ecotone_label.to(device=boundary_logits.device, dtype=boundary_logits.dtype)
            ecotone_mask = ecotone_mask.to(device=boundary_logits.device)
            ecotone_valid_mask = ecotone_mask.bool()
            if valid_mask is not None:
                process_valid = valid_mask.to(device=boundary_logits.device)
                if process_valid.dim() == 3:
                    process_valid = process_valid.unsqueeze(1)
                if process_valid.shape[1] != 1:
                    process_valid = process_valid.any(dim=1, keepdim=True)
                if tuple(process_valid.shape[-2:]) != tuple(boundary_logits.shape[-2:]):
                    process_valid = F.interpolate(
                        process_valid.float(),
                        size=boundary_logits.shape[-2:],
                        mode="nearest",
                    )
                ecotone_valid_mask = ecotone_valid_mask & process_valid.bool()
            if ecotone_reliability is None:
                ecotone_reliability = torch.ones_like(ecotone_label)
            else:
                ecotone_reliability = torch.nan_to_num(
                    ecotone_reliability.to(
                        device=boundary_logits.device,
                        dtype=boundary_logits.dtype,
                    ),
                    nan=0.0,
                    posinf=1.0,
                    neginf=0.0,
                ).clamp(0.0, 1.0)
            diagnostics["ecotone_mask_valid_ratio"] = ecotone_valid_mask.float().detach().mean()
            reliability_weight = ecotone_reliability * ecotone_valid_mask.to(ecotone_reliability.dtype)
            reliability_denom = ecotone_valid_mask.float().sum().clamp_min(1.0)
            diagnostics["ecotone_label_mean"] = (
                (ecotone_label * ecotone_valid_mask.to(ecotone_label.dtype)).sum()
                / reliability_denom
            ).detach()
            diagnostics["ecotone_reliability_mean"] = (
                reliability_weight.sum() / reliability_denom
            ).detach()
            if self.ecotone_belt_weight != 0.0:
                if self.ecotone_loss_type == "soft_bce":
                    ecotone_loss = ecotone_soft_bce_loss(
                        boundary_logits=boundary_logits,
                        ecotone_label=ecotone_label,
                        ecotone_mask=ecotone_valid_mask,
                    )
                elif self.ecotone_loss_type == "reliability_weighted":
                    ecotone_loss = reliability_weighted_ecotone_soft_bce_loss(
                        boundary_logits=boundary_logits,
                        ecotone_label=ecotone_label,
                        ecotone_mask=ecotone_valid_mask,
                        reliability=ecotone_reliability,
                    )
                else:
                    ecotone_loss = reliability_balanced_ecotone_soft_bce_loss(
                        boundary_logits=boundary_logits,
                        ecotone_label=ecotone_label,
                        ecotone_mask=ecotone_valid_mask,
                        reliability=ecotone_reliability,
                    )
                weighted = ecotone_loss * self.ecotone_belt_weight
                total = total + weighted
                diagnostics["ecotone_belt_loss"] = ecotone_loss.detach()
                diagnostics["ecotone_belt_component"] = weighted.detach()

        if landcover_transition_diagnostic is not None:
            landcover_transition_diagnostic = landcover_transition_diagnostic.to(
                device=boundary_logits.device,
                dtype=boundary_logits.dtype,
            )
            diagnostics["landcover_transition_diagnostic_ratio"] = (
                landcover_transition_diagnostic > 0.5
            ).float().detach().mean()
            if self.aux_landcover_weight != 0.0:
                aux_loss = auxiliary_landcover_transition_diagnostic_loss(
                    boundary_logits=boundary_logits,
                    landcover_transition_diagnostic=landcover_transition_diagnostic,
                    valid_mask=ecotone_valid_mask if ecotone_valid_mask is not None else valid_mask,
                )
                weighted = aux_loss * self.aux_landcover_weight
                total = total + weighted
                diagnostics["aux_landcover_loss"] = aux_loss.detach()
                diagnostics["aux_landcover_component"] = weighted.detach()

        if landcover is not None and self.weak_landcover_weight != 0.0:
            weak_loss, weak_diagnostics = weak_landcover_boundary_loss(
                boundary_logits=boundary_logits,
                landcover=landcover,
                weight=1.0,
                pos_weight=self.weak_pos_weight,
                focal_gamma=self.focal_gamma,
                ignore_index=self.ignore_index,
                unknown_index=self.unknown_index,
                weak_boundary_dilation=self.weak_boundary_dilation,
                weak_boundary_ignore_ids=self.weak_boundary_ignore_ids,
                weak_boundary_majority_kernel=self.weak_boundary_majority_kernel,
                weak_boundary_min_patch_pixels=self.weak_boundary_min_patch_pixels,
                weak_boundary_connectivity=self.weak_boundary_connectivity,
                weak_boundary_ignore_buffer=self.weak_boundary_ignore_buffer,
                veg_features=veg_features,
                weak_boundary_veg_gradient_quantile=self.weak_boundary_veg_gradient_quantile,
            )
            weighted = weak_loss * self.weak_landcover_weight
            total = total + weighted
            diagnostics.update(weak_diagnostics)
            diagnostics["weak_landcover_component"] = weighted.detach()

        if veg_features is not None and self.vegetation_gradient_weight != 0.0:
            vegetation_loss = vegetation_gradient_consistency_loss(
                boundary_logits=boundary_logits,
                veg_features=veg_features,
                valid_mask=valid_mask,
                loss_type=self.consistency_loss_type,
            )
            weighted = vegetation_loss * self.vegetation_gradient_weight
            total = total + weighted
            diagnostics["vegetation_gradient_loss"] = vegetation_loss.detach()
            diagnostics["vegetation_gradient_component"] = weighted.detach()

        if z_all is not None and self.embedding_gradient_weight != 0.0:
            embedding_loss = embedding_gradient_consistency_loss(
                boundary_logits=boundary_logits,
                z_all=z_all,
                valid_mask=valid_mask,
                loss_type=self.consistency_loss_type,
            )
            weighted = embedding_loss * self.embedding_gradient_weight
            total = total + weighted
            diagnostics["embedding_gradient_loss"] = embedding_loss.detach()
            diagnostics["embedding_gradient_component"] = weighted.detach()

        physics_climate = x_climate_target if x_climate_target is not None else x_climate
        if physics_climate is not None and self.physics_gradient_weight != 0.0:
            physics_target = physics_gradient_target(
                x_climate=physics_climate,
                climate_stats=climate_stats,
                broad_gradient_weight=self.physics_broad_gradient_weight,
                heterogeneity_weight=self.physics_heterogeneity_weight,
                local_kernel_size=self.physics_local_kernel_size,
            )
            if tuple(physics_target.shape[-2:]) != tuple(boundary_logits.shape[-2:]):
                physics_target_for_stats = F.interpolate(
                    physics_target,
                    size=boundary_logits.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
            else:
                physics_target_for_stats = physics_target
            physics_signal = physics_target_for_stats.flatten(start_dim=1).amax(dim=1) > 1.0e-6
            diagnostics["physics_target_mean"] = physics_target_for_stats.mean().detach()
            diagnostics["physics_target_max"] = physics_target_for_stats.max().detach()
            diagnostics["physics_target_nonzero_ratio"] = (
                physics_target_for_stats > 1.0e-6
            ).float().mean().detach()
            diagnostics["physics_target_signal_ratio"] = physics_signal.float().mean().detach()
            physics_loss = physics_gradient_consistency_loss(
                boundary_logits=boundary_logits,
                x_climate=physics_climate,
                climate_stats=climate_stats,
                valid_mask=valid_mask,
                loss_type=self.consistency_loss_type,
                broad_gradient_weight=self.physics_broad_gradient_weight,
                heterogeneity_weight=self.physics_heterogeneity_weight,
                local_kernel_size=self.physics_local_kernel_size,
                precomputed_target=physics_target,
            )
            weighted = physics_loss * self.physics_gradient_weight
            total = total + weighted
            diagnostics["physics_gradient_loss"] = physics_loss.detach()
            diagnostics["physics_gradient_component"] = weighted.detach()

        boundary_prob = torch.sigmoid(boundary_logits)
        if (
            self.probability_mass_weight != 0.0
            and ecotone_label is not None
            and ecotone_valid_mask is not None
        ):
            mass_loss = probability_mass_band_loss(
                boundary_prob,
                ecotone_label,
                valid_mask=ecotone_valid_mask,
                reliability=ecotone_reliability,
                over_margin=self.probability_mass_margin,
                under_margin=self.probability_mass_under_margin,
                under_weight=self.probability_mass_under_weight,
            )
            weighted = mass_loss * self.probability_mass_weight
            total = total + weighted
            diagnostics["probability_mass_loss"] = mass_loss.detach()
            diagnostics["probability_mass_component"] = weighted.detach()
        if (
            self.multiscale_consistency_weight != 0.0
            and ecotone_label is not None
            and ecotone_valid_mask is not None
        ):
            multiscale_loss = multiscale_probability_consistency_loss(
                boundary_prob,
                ecotone_label,
                valid_mask=ecotone_valid_mask,
                reliability=ecotone_reliability,
                scales=self.multiscale_consistency_scales,
            )
            weighted = multiscale_loss * self.multiscale_consistency_weight
            total = total + weighted
            diagnostics["multiscale_consistency_loss"] = multiscale_loss.detach()
            diagnostics["multiscale_consistency_component"] = weighted.detach()
        if teacher_probability is not None and self.weak_consistency_weight != 0.0:
            consistency_loss = weak_prediction_consistency_loss(
                boundary_prob,
                teacher_probability,
                valid_mask=ecotone_valid_mask if ecotone_valid_mask is not None else valid_mask,
                reliability=ecotone_reliability,
            )
            weighted = consistency_loss * self.weak_consistency_weight
            total = total + weighted
            diagnostics["weak_consistency_loss"] = consistency_loss.detach()
            diagnostics["weak_consistency_component"] = weighted.detach()
        if self.smoothness_weight != 0.0:
            smoothness_loss = boundary_smoothness_loss(
                boundary_prob,
                reliability_weight=ecotone_reliability,
                valid_mask=ecotone_valid_mask if ecotone_valid_mask is not None else valid_mask,
            )
            weighted = smoothness_loss * self.smoothness_weight
            total = total + weighted
            diagnostics["smoothness_loss"] = smoothness_loss.detach()
            diagnostics["smoothness_component"] = weighted.detach()
        if self.sparsity_weight != 0.0:
            sparsity_loss = boundary_sparsity_loss(boundary_prob, valid_mask=valid_mask)
            weighted = sparsity_loss * self.sparsity_weight
            total = total + weighted
            diagnostics["sparsity_loss"] = sparsity_loss.detach()
            diagnostics["sparsity_component"] = weighted.detach()

        diagnostics["total_loss"] = total.detach()
        return total, diagnostics


def _finite_scalar(value: Tensor | float, name: str) -> None:
    """Raise if a sanity-test scalar is non-finite."""
    scalar = float(value.detach().cpu().item()) if isinstance(value, Tensor) else float(value)
    if not math.isfinite(scalar):
        raise AssertionError(f"{name} is non-finite: {scalar}")


def run_loss_metrics_sanity_test(device: str = "cpu") -> None:
    """Exercise unlabeled losses and metrics on dummy multimodal tensors."""
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    torch.manual_seed(43)
    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        print("CUDA is unavailable; running loss/metrics smoke test on CPU.")
        target_device = torch.device("cpu")

    batch_size, height, width, embed_dim, time_steps = 2, 16, 16, 48, 12
    boundary_logits = torch.randn(
        batch_size,
        1,
        height,
        width,
        device=target_device,
        requires_grad=True,
    )
    landcover = torch.randint(0, 13, (batch_size, height, width), device=target_device)
    z_all = torch.randn(batch_size, height, width, embed_dim, device=target_device)
    veg_features = torch.randn(batch_size, time_steps, 12, height, width, device=target_device)
    x_climate = torch.randn(batch_size, time_steps, 6, height // 4, width // 4, device=target_device)

    weak_boundary, weak_valid = landcover_to_weak_boundary(landcover)
    ecological_target = ecological_gradient_target(z_all=z_all)
    vegetation_target = ecological_gradient_target(veg_features=veg_features)
    physics_target = physics_gradient_target(x_climate=x_climate)
    if tuple(weak_boundary.shape) != (batch_size, 1, height, width):
        raise AssertionError(f"Unexpected weak boundary shape {tuple(weak_boundary.shape)}.")
    if tuple(ecological_target.shape) != (batch_size, 1, height, width):
        raise AssertionError(f"Unexpected ecological target shape {tuple(ecological_target.shape)}.")
    if tuple(vegetation_target.shape) != (batch_size, 1, height, width):
        raise AssertionError(f"Unexpected vegetation target shape {tuple(vegetation_target.shape)}.")
    if tuple(physics_target.shape) != (batch_size, 1, height // 4, width // 4):
        raise AssertionError(f"Unexpected native physics target shape {tuple(physics_target.shape)}.")

    resized_physics_target = F.interpolate(
        physics_target,
        size=boundary_logits.shape[-2:],
        mode="bilinear",
        align_corners=False,
    )
    if tuple(resized_physics_target.shape) != tuple(boundary_logits.shape):
        raise AssertionError("Physics target resize did not reach boundary-logit shape.")

    weak_loss, weak_diagnostics = weak_landcover_boundary_loss(boundary_logits, landcover)
    vegetation_loss = vegetation_gradient_consistency_loss(boundary_logits, veg_features=veg_features)
    embedding_loss = embedding_gradient_consistency_loss(boundary_logits, z_all=z_all)
    physics_loss = physics_gradient_consistency_loss(boundary_logits, x_climate=x_climate)
    smoothness = boundary_smoothness_loss(
        torch.sigmoid(boundary_logits),
        reliability_weight=torch.ones_like(ecological_target),
    )
    sparsity = boundary_sparsity_loss(torch.sigmoid(boundary_logits))
    for name, loss in (
        ("weak_loss", weak_loss),
        ("vegetation_loss", vegetation_loss),
        ("embedding_loss", embedding_loss),
        ("physics_loss", physics_loss),
        ("smoothness", smoothness),
        ("sparsity", sparsity),
    ):
        _finite_scalar(loss, name)

    total_loss, diagnostics = EcologicalBoundaryLoss()(
        boundary_logits=boundary_logits,
        landcover=landcover,
        z_all=z_all,
        veg_features=veg_features,
        x_climate=x_climate,
        valid_mask=weak_valid,
    )
    total_loss.backward()
    if boundary_logits.grad is None or not torch.isfinite(boundary_logits.grad).all():
        raise AssertionError("Total boundary loss did not return finite boundary-logit gradients.")
    for name, value in {**weak_diagnostics, **diagnostics}.items():
        _finite_scalar(value, name)

    from metrics.boundary_metrics import (
        boundary_fscore_with_tolerance,
        boundary_precision_recall_f1_iou,
    )
    from metrics.ecological_metrics import (
        boundary_contrast,
        pearson_corr_map,
        spearman_corr_map,
        topk_overlap,
    )

    boundary_prob = torch.sigmoid(boundary_logits.detach())
    weak_metrics = boundary_precision_recall_f1_iou(
        boundary_prob,
        weak_boundary,
        valid_mask=weak_valid,
    )
    tolerant_metrics = boundary_fscore_with_tolerance(
        boundary_prob,
        weak_boundary,
        valid_mask=weak_valid,
    )
    ecological_metrics = {
        "pearson": pearson_corr_map(boundary_prob, ecological_target, valid_mask=weak_valid),
        "spearman": spearman_corr_map(boundary_prob, ecological_target, valid_mask=weak_valid),
        "topk": topk_overlap(boundary_prob, ecological_target, valid_mask=weak_valid),
        "contrast": boundary_contrast(
            boundary_prob,
            ecological_target,
            valid_mask=weak_valid,
        ),
    }
    for name, value in {**weak_metrics, **tolerant_metrics, **ecological_metrics}.items():
        _finite_scalar(value, name)

    print(
        "Loss/metrics sanity test passed:",
        f"total_loss={float(total_loss.detach().cpu()):.6f}",
        f"weak_boundary={tuple(weak_boundary.shape)}",
        f"ecological_target={tuple(ecological_target.shape)}",
        f"physics_target={tuple(physics_target.shape)}->{tuple(resized_physics_target.shape)}",
    )
