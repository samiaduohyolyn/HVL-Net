"""Compatibility re-exports for LC-only patch diagnostics.

New code should import from :mod:`diagnostics.landcover.patch_sampling`.
"""

from diagnostics.landcover.patch_sampling import (
    accept_patch_by_heterogeneity,
    landcover_patch_stats,
    summarize_landcover_batch,
)

__all__ = ["accept_patch_by_heterogeneity", "landcover_patch_stats", "summarize_landcover_batch"]
