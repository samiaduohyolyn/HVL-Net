"""Land-cover diagnostics kept outside the generalized-ecotone core pipeline.

Nothing in this package may contribute to the canonical L4 weak label, clean model
selection, or the paper's primary result tables.  The package exists only for
shortcut/circularity checks and the explicit L0 diagnostic baseline.
"""

from .boundaries import landcover_to_diagnostic_boundary
from .evaluation import evaluate_landcover_boundary_diagnostics
from .losses import (
    auxiliary_landcover_transition_diagnostic_loss,
    weak_landcover_boundary_loss,
)
from .prior import (
    build_landcover_diagnostic_prior_for_city,
    build_landcover_transition_diagnostic,
    build_non_built_task_domain_mask,
)

# Backward-compatible name used by historical scripts.  New code should use
# the explicit diagnostic name above.
landcover_to_weak_boundary = landcover_to_diagnostic_boundary

__all__ = [
    "auxiliary_landcover_transition_diagnostic_loss",
    "build_landcover_diagnostic_prior_for_city",
    "build_landcover_transition_diagnostic",
    "build_non_built_task_domain_mask",
    "evaluate_landcover_boundary_diagnostics",
    "landcover_to_diagnostic_boundary",
    "landcover_to_weak_boundary",
    "weak_landcover_boundary_loss",
]
