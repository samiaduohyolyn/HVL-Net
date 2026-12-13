"""Single source of truth for the paper-facing ablation matrix.

The current TGRS-oriented design intentionally keeps only three experiment
families:

* ``M0``--``M3`` isolate the model architecture and ecological-process fusion;
* ``WS-SOFT``--``WS-FULL`` isolate the weak-supervision objective/sampling stack;
* ``ROBUST-*`` apply one representative corruption to the complete method.

Every weak-supervision and robustness group is anchored to the LC-free M3
architecture and the canonical L4 process prior.  Removed historical groups
are rejected instead of being silently redirected to a new experiment.
"""

from __future__ import annotations

import argparse
from typing import Any


MAIN_MODEL_GROUP = "M3"
MAIN_WEAK_SUPERVISION_GROUP = "WS-FULL"
REGISTERED_PROCESS_DESCRIPTOR_ANCHOR_SCALE = 0.0

ARCHITECTURE_GROUPS: dict[str, dict[str, Any]] = {
    "M0": {
        "use_climate": False,
        "use_landcover": False,
        "fusion_mode": "none",
        "use_physics_alignment": False,
        "use_lagged_physics": False,
        "use_hydrothermal_balance_descriptor": False,
        "use_water_stress_descriptor": False,
        "use_cumulative_water_memory_descriptor": False,
        "use_landcover_prior_fusion": False,
        "process_descriptor_anchor_scale": 0.0,
        "lag_response_prior_strength": 0.25,
        "aux_landcover_weight": 0.0,
    },
    "M1": {
        "use_climate": True,
        "use_landcover": False,
        "fusion_mode": "concat",
        "use_physics_alignment": False,
        "use_lagged_physics": False,
        "use_hydrothermal_balance_descriptor": False,
        "use_water_stress_descriptor": False,
        "use_cumulative_water_memory_descriptor": False,
        "use_landcover_prior_fusion": False,
        "process_descriptor_anchor_scale": 0.0,
        "lag_response_prior_strength": 0.25,
        "aux_landcover_weight": 0.0,
    },
    "M2": {
        "use_climate": True,
        "use_landcover": False,
        "fusion_mode": "full",
        "use_physics_alignment": True,
        "use_lagged_physics": False,
        "use_hydrothermal_balance_descriptor": True,
        "use_water_stress_descriptor": True,
        "use_cumulative_water_memory_descriptor": True,
        "use_landcover_prior_fusion": False,
        # Keep the residual adapter disabled so M2 -> M3 isolates only the
        # learned lagged response.
        "process_descriptor_anchor_scale": 0.0,
        "lag_response_prior_strength": 0.25,
        "aux_landcover_weight": 0.0,
    },
    "M3": {
        "use_climate": True,
        "use_landcover": False,
        "fusion_mode": "full",
        "use_physics_alignment": True,
        "use_lagged_physics": True,
        "use_hydrothermal_balance_descriptor": True,
        "use_water_stress_descriptor": True,
        "use_cumulative_water_memory_descriptor": True,
        "use_landcover_prior_fusion": False,
        "process_descriptor_anchor_scale": 0.0,
        "lag_response_prior_strength": 0.25,
        "aux_landcover_weight": 0.0,
    },
}


_AUXILIARY_OBJECTIVE_OFF: dict[str, Any] = {
    "ecotone_belt_weight": 1.0,
    "aux_landcover_weight": 0.0,
    "weak_landcover_weight": 0.0,
    "vegetation_gradient_weight": 0.0,
    "embedding_gradient_weight": 0.0,
    "physics_gradient_weight": 0.0,
    "smoothness_weight": 0.0,
    "sparsity_weight": 0.0,
    "probability_mass_weight": 0.0,
    "multiscale_consistency_weight": 0.0,
    "weak_consistency_weight": 0.0,
}

_SIMPLE_PROCESS_SAMPLING: dict[str, Any] = {
    "use_heterogeneous_patch_filter": False,
    "use_ecotone_patch_filter": True,
    "use_stratified_ecotone_sampler": True,
    "use_reliability_aware_sampling": False,
    "use_spatially_balanced_sampling": False,
}

_FULL_PROCESS_SAMPLING: dict[str, Any] = {
    "use_heterogeneous_patch_filter": False,
    "use_ecotone_patch_filter": True,
    "use_stratified_ecotone_sampler": True,
    "use_reliability_aware_sampling": True,
    "use_spatially_balanced_sampling": True,
}

WEAK_SUPERVISION_GROUPS: dict[str, dict[str, Any]] = {
    # Same M3 architecture and simple process-prior sampler.  These two rows
    # differ only in whether the soft BCE uses the L4 reliability map.
    "WS-SOFT": {
        **_AUXILIARY_OBJECTIVE_OFF,
        **_SIMPLE_PROCESS_SAMPLING,
        "ecotone_loss_type": "soft_bce",
    },
    "WS-RELIABILITY": {
        **_AUXILIARY_OBJECTIVE_OFF,
        **_SIMPLE_PROCESS_SAMPLING,
        "ecotone_loss_type": "reliability_weighted",
    },
    # The complete objective and sampling values are declared explicitly so
    # the group remains stable even if a general config default changes.
    "WS-FULL": {
        "ecotone_belt_weight": 1.0,
        "aux_landcover_weight": 0.0,
        "weak_landcover_weight": 0.0,
        "ecotone_loss_type": "reliability_weighted",
        "vegetation_gradient_weight": 0.1,
        "embedding_gradient_weight": 0.0,
        "physics_gradient_weight": 0.1,
        "smoothness_weight": 0.03,
        "sparsity_weight": 0.0,
        "probability_mass_weight": 0.05,
        "multiscale_consistency_weight": 0.05,
        "weak_consistency_weight": 0.1,
        **_FULL_PROCESS_SAMPLING,
    },
}


# Representative robustness settings retained by the compact paper design.
# Each group changes exactly one factor relative to WS-FULL/M3.
ROBUSTNESS_GROUPS: dict[str, dict[str, Any]] = {
    "ROBUST-SHIFT": {"weak_label_shift_pixels": 2},
    "ROBUST-MASK": {"weak_label_mask_dropout": 0.30},
    "ROBUST-MISSING": {"observation_month_dropout": 0.30},
}

_NO_CORRUPTION: dict[str, Any] = {
    "weak_label_shift_pixels": 0,
    "weak_label_mask_dropout": 0.0,
    "observation_month_dropout": 0.0,
}


def _apply_values(args: argparse.Namespace, values: dict[str, Any]) -> None:
    for key, value in values.items():
        setattr(args, key, value)


def _enforce_registered_model_invariants(args: argparse.Namespace) -> None:
    """Apply model settings shared by every registered paper experiment."""

    # The extra learned descriptor-conditioned residual adapter is outside the
    # registered M0--M3 design.  Keep it disabled even if an older YAML file or
    # direct caller still supplies the historical 0.25 default.
    args.process_descriptor_anchor_scale = REGISTERED_PROCESS_DESCRIPTOR_ANCHOR_SCALE


def _apply_main_model(args: argparse.Namespace) -> None:
    args.use_ecotone_prior = True
    args.ecotone_prior_variant = "L4"
    _apply_values(args, ARCHITECTURE_GROUPS[MAIN_MODEL_GROUP])
    _apply_values(args, _NO_CORRUPTION)
    _enforce_registered_model_invariants(args)


def _apply_full_weak_supervision(args: argparse.Namespace) -> None:
    _apply_main_model(args)
    _apply_values(args, WEAK_SUPERVISION_GROUPS[MAIN_WEAK_SUPERVISION_GROUP])


def paper_ablation_groups() -> tuple[str, ...]:
    """Return the complete, stable paper-facing group order."""
    return tuple(ARCHITECTURE_GROUPS) + tuple(WEAK_SUPERVISION_GROUPS) + tuple(ROBUSTNESS_GROUPS)


def apply_ablation_group(args: argparse.Namespace) -> None:
    """Apply one current paper-facing ablation group to ``args``."""
    group_value = getattr(args, "ablation_group", None)
    if group_value is None or str(group_value).strip() == "":
        return
    group = str(group_value).strip().upper().replace("_", "-")
    args.ablation_group = group

    if group in ARCHITECTURE_GROUPS:
        args.use_ecotone_prior = True
        args.ecotone_prior_variant = "L4"
        _apply_values(args, WEAK_SUPERVISION_GROUPS[MAIN_WEAK_SUPERVISION_GROUP])
        _apply_values(args, ARCHITECTURE_GROUPS[group])
        _apply_values(args, _NO_CORRUPTION)
        _enforce_registered_model_invariants(args)
        return
    if group in WEAK_SUPERVISION_GROUPS:
        _apply_main_model(args)
        _apply_values(args, WEAK_SUPERVISION_GROUPS[group])
        return
    if group in ROBUSTNESS_GROUPS:
        _apply_full_weak_supervision(args)
        _apply_values(args, ROBUSTNESS_GROUPS[group])
        return

    known_groups = paper_ablation_groups()
    raise ValueError(
        f"Unknown or retired ablation group {group!r}; expected one of {list(known_groups)}."
    )


__all__ = [
    "ARCHITECTURE_GROUPS",
    "MAIN_MODEL_GROUP",
    "MAIN_WEAK_SUPERVISION_GROUP",
    "REGISTERED_PROCESS_DESCRIPTOR_ANCHOR_SCALE",
    "ROBUSTNESS_GROUPS",
    "WEAK_SUPERVISION_GROUPS",
    "apply_ablation_group",
    "paper_ablation_groups",
]
