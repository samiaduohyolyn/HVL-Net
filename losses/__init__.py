"""Weakly supervised ecological boundary losses."""

from .boundary_losses import EcologicalBoundaryLoss
from .ecotone_belt_losses import (
    ecotone_focal_loss,
    ecotone_soft_bce_loss,
    reliability_weighted_ecotone_soft_bce_loss,
)
from .consistency_losses import (
    ecological_gradient_consistency_loss,
    ecological_gradient_target,
    embedding_gradient_consistency_loss,
    physics_gradient_consistency_loss,
    physics_gradient_target,
    spatial_gradient_magnitude,
    vegetation_gradient_consistency_loss,
)
from .regularization_losses import (
    boundary_smoothness_loss,
    boundary_sparsity_loss,
    multiscale_probability_consistency_loss,
)

__all__ = [
    "EcologicalBoundaryLoss",
    "ecotone_soft_bce_loss",
    "reliability_weighted_ecotone_soft_bce_loss",
    "ecotone_focal_loss",
    "spatial_gradient_magnitude",
    "ecological_gradient_target",
    "ecological_gradient_consistency_loss",
    "vegetation_gradient_consistency_loss",
    "embedding_gradient_consistency_loss",
    "physics_gradient_target",
    "physics_gradient_consistency_loss",
    "boundary_smoothness_loss",
    "boundary_sparsity_loss",
    "multiscale_probability_consistency_loss",
]
